# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Continuous acoustic processor and bounded Qwen4 decoding in the AR stage."""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from tokenizers import Tokenizer
from tokenizers.models import BPE
from torch import nn

from .checkpoint import load_backbone

if TYPE_CHECKING:
    from .configuration_sherry_omni import SherryOmniConfig

TASKS = {
    "es": "Responde a la solicitud hablada en español, solo con la respuesta breve.",
    "en": "Answer the spoken request in English with just the short answer.",
}
PAD, END, EOS = 248076, 248046, 248044
CONTEXT, ANSWER = 768, 96


class AcousticProjector(nn.Module):
    """Checkpoint layout: one 2048-wide embedding per encoder frame."""

    def __init__(self) -> None:
        super().__init__()
        self.down = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, 1024), nn.GELU())
        self.temporal = nn.Conv1d(1024, 1024, 5, padding=2, groups=1024)
        self.up = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, 2048), nn.LayerNorm(2048))

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        x = self.down(frames.float())
        return self.up(x + self.temporal(x.T).T) * 0.0115


@contextmanager
def acoustic_prefill(embedding: nn.Module, prompt: torch.Tensor, pad: int, frames: torch.Tensor) -> Iterator[None]:
    """Replace embeddings only. The parallel n-gram lookup still sees constant IDs."""
    positions = (prompt[0] == pad).nonzero().flatten()
    if frames.ndim != 2 or not len(frames) or len(positions) != len(frames):
        raise ValueError("Mismatched audio placeholder count")
    applied = False

    def replace(module: nn.Module, args: tuple, output: torch.Tensor) -> torch.Tensor:
        nonlocal applied
        if applied and output.shape[1] == 1:
            return output
        if applied or output.shape[:2] != prompt.shape or not torch.equal(args[0], prompt):
            raise RuntimeError("Unexpected Qwen4 prefill")
        applied = True
        return output.index_copy(1, positions, frames.to(output).unsqueeze(0))

    handle = embedding.register_forward_hook(replace)
    try:
        yield
        if not applied:
            raise RuntimeError("Qwen4 bypassed acoustic prefill")
    finally:
        handle.remove()


def soft_rows(vocab: BPE, best: str, other: str | None, gap: float) -> list[list]:
    """Map byte-level pieces directly. Only mix alternatives with equal BPE length."""
    primary = vocab.tokenize(best)
    alternate = vocab.tokenize(other) if other else []
    if not primary or "".join(t.value for t in primary) != best or not math.isfinite(gap):
        raise ValueError("Unmappable Qwen4 response piece")
    if len(primary) != len(alternate) or "".join(t.value for t in alternate) != other:
        return [[t.id, t.id, 0.0] for t in primary]
    # Cap ambiguous alternatives to keep the greedy answer intelligible.
    weight = min(0.1, 1 / (1 + math.exp(min(80.0, gap))))
    return [[t.id, a.id, weight] for t, a in zip(primary, alternate, strict=True)]


class SherryOmniProcessor:
    def __init__(self, root: Path, config: SherryOmniConfig, device: torch.device) -> None:
        from safetensors.torch import load_file
        from transformers import WhisperFeatureExtractor
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
            Qwen3OmniMoeAudioEncoder,
            Qwen3OmniMoeAudioEncoderConfig,
        )

        self.device = device
        self.tokenizer = Tokenizer.from_file(str(root / "thinker/tokenizer.json"))
        if [self.tokenizer.token_to_id(t) for t in ("<|audio_pad|>", "<|im_end|>")] != [PAD, END]:
            raise ValueError("Expected Qwen4 tokenizer")
        self.vocab = BPE.from_file(str(root / "vocab.json"), str(root / "merges.txt"))
        tower_config = Qwen3OmniMoeAudioEncoderConfig(**config.acoustic_config)
        tower_config._attn_implementation = "eager"
        self.encoder = Qwen3OmniMoeAudioEncoder(tower_config)
        self.encoder.load_state_dict(load_file(root / "audio/tower.safetensors"))
        self.encoder.eval().to(device, dtype=torch.bfloat16)
        self.extractor = WhisperFeatureExtractor(feature_size=128, sampling_rate=16000)
        self.projector = AcousticProjector().float()
        self.projector.load_state_dict(load_file(root / "audio/projector.safetensors"))
        self.projector.eval().to(device)

    def _encode(self, pcm: bytes) -> torch.Tensor:
        wave = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
        features = (
            self.extractor(
                wave,
                sampling_rate=16000,
                padding="longest",
                truncation=False,
                pad_to_multiple_of=160,
                return_tensors="pt",
            )
            .input_features[0]
            .to(self.device, dtype=torch.bfloat16)
        )
        lengths = torch.tensor([features.shape[-1]], device=features.device)
        frames = self.encoder(features, feature_lens=lengths).last_hidden_state
        return self.projector(frames)

    def _ids(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def prepare(self, pcm: bytes, language: str, previous: tuple[torch.Tensor, list[int]] | None):
        if language not in TASKS or not 0 < len(pcm) <= 960000 or len(pcm) % 2:
            raise ValueError("Expected up to 30 seconds of mono PCM16 and es/en language")
        current = frames = self._encode(pcm)
        prefix = self._ids(
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n" + TASKS[language] + "\n"
        )
        suffix = self._ids("<|im_end|>\n<|im_start|>assistant\n<think></think>")
        tokens = [PAD] * len(current) + suffix
        if previous is not None:
            old, reply = previous
            history = [PAD] * len(old) + suffix + reply + self._ids("<|im_end|>\n<|im_start|>user\n")
            if len(prefix) + len(history) + len(tokens) + ANSWER <= CONTEXT:
                frames = torch.cat([old, current])
                tokens = history + tokens
        if len(prefix) + len(tokens) + ANSWER > CONTEXT:
            raise ValueError("Audio exceeds Qwen4 context")
        return torch.tensor([prefix + tokens], device=frames.device), frames, current


def backbone_classes():
    # The fork's pinned Transformers 5.22 names the Qwen4 MoE text architecture
    # Qwen4Exp. Both implementations accept the same merged state dictionary.
    from importlib.util import find_spec

    if find_spec("transformers.models.qwen4_moe") is None:
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
        from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

        return Qwen4ExpTextConfig, Qwen4ExpForCausalLM

    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

    return Qwen4MoeTextConfig, Qwen4MoeForCausalLM


class Thinker:
    """Keep the text cache out of the Talker's codec KV cache and graph captures."""

    def __init__(self, root: Path, config: SherryOmniConfig, device: torch.device) -> None:
        from accelerate import init_empty_weights

        config_cls, model_cls = backbone_classes()
        text = config_cls(**{k: v for k, v in config.thinker_config.items() if k != "model_type"})
        text._attn_implementation = "eager"
        with torch.device("cpu"), init_empty_weights():
            self.model = model_cls(text)
        load_backbone(self.model, root / "thinker", device, text.split_ngram_parts)
        self.processor = SherryOmniProcessor(root, config, device)
        self.history: tuple[torch.Tensor, list[int]] | None = None
        self.active: tuple[str, Iterator[dict]] | None = None

    @torch.inference_mode()
    def step(self, turn_id: str, pcm: bytes, language: str, followup: bool) -> dict:
        if pcm:
            self.active = None
            previous, self.history = self.history if followup else None, None
            self.active = turn_id, self._decode(*self.processor.prepare(pcm, language, previous))
        if self.active is None or self.active[0] != turn_id:
            raise ValueError("Stale SherryOmni turn")
        try:
            result = next(self.active[1])
        except Exception:
            self.active = None
            raise
        if not result.get("pending"):
            self.active = None
        return result

    def _decode(self, prompt: torch.Tensor, frames: torch.Tensor, current: torch.Tensor) -> Iterator[dict]:
        with acoustic_prefill(self.model.get_input_embeddings(), prompt, PAD, frames):
            output = self.model(input_ids=prompt, use_cache=True, logits_to_keep=1)
        ids = []
        rows = []
        tokenizer = self.processor.tokenizer
        for i in range(ANSWER):
            score = output.logits[0, -1].float()
            token = score.argmax().item()
            if token in (END, EOS):
                break
            if token >= EOS:
                raise ValueError("Unexpected special token in response")
            ids.append(token)
            a, b = score.topk(2).indices.tolist()
            other = b if token == a else a
            gap = (score[token] - score[other]).item()
            rows.extend(
                soft_rows(
                    self.processor.vocab,
                    tokenizer.id_to_token(token),
                    tokenizer.id_to_token(other) if other < EOS else None,
                    gap,
                )
            )
            if i + 1 == ANSWER:
                break
            if len(ids) % 4 == 0:
                yield {"pending": True}
            cache = {"cache": output.cache} if hasattr(output, "cache") else {"past_key_values": output.past_key_values}
            output = self.model(input_ids=prompt.new_tensor([[token]]), **cache, use_cache=True, logits_to_keep=1)
        if not ids:
            raise ValueError("Empty response")
        self.history = current, ids
        yield {"text": tokenizer.decode(ids), "rows": rows}
