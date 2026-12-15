# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resident inference for one SherryOmni connection at a time."""

import codecs
import ctypes as c
import json
import os
from pathlib import Path

import numpy as np

_Piece = c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_int)


class Decoder:
    def __init__(self, library, backends, model):
        self.api = c.CDLL(os.fsencode(library))
        self.api.sherry_open.argtypes = [c.c_char_p, c.c_char_p]
        self.api.sherry_open.restype = c.c_void_p
        self.api.sherry_reply.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_char_p, c.c_char_p, _Piece]
        for fn in (self.api.sherry_reset, self.api.sherry_close):
            fn.argtypes = [c.c_void_p]
            fn.restype = None
        self.ctx = self.api.sherry_open(os.fsencode(model), os.fsencode(backends))
        if not self.ctx:
            raise RuntimeError("Cannot load 2048-wide Qwen4 GGUF")

    def reset(self):
        self.api.sherry_reset(self.ctx)

    def close(self):
        if self.ctx:
            self.api.sherry_close(self.ctx)
            self.ctx = None

    def stream(self, vectors, language, effort, cancel, emit):
        if vectors.ndim != 2 or vectors.shape[1] != 2048 or not np.isfinite(vectors).all():
            raise ValueError("Invalid acoustic embeddings")
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        if effort == "auto":
            effort = "low" if len(vectors) > 90 else "off"
        prompt = (
            "La petición hablada puede tener errores. Contesta en español con una frase corta."
            if language == "es"
            else "Speech may contain spelling errors. Answer in one short English sentence."
        )
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        errors = []

        @_Piece
        def receive(ptr, size):
            if cancel.is_set():
                return 0
            try:
                if size:
                    text = decoder.decode(c.string_at(ptr, size))
                    if text:
                        emit(text)
                return 1
            except Exception as exc:
                errors.append(exc)
                return 0

        status = self.api.sherry_reply(
            self.ctx, vectors.ctypes.data, len(vectors), effort.encode(), prompt.encode(), receive
        )
        if errors:
            raise errors[0]
        if status < 0:
            raise RuntimeError(f"Decoder failed or exhausted reasoning budget: {status}")


class AcousticInput:
    """Frozen Qwen3-ASR tower and a pre-exported posterior-to-embedding adapter."""

    def __init__(self, root, adapter):
        import torch
        from safetensors.torch import load_file
        from transformers import WhisperFeatureExtractor
        from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
            Qwen3OmniMoeAudioEncoder,
            Qwen3OmniMoeAudioEncoderConfig,
        )

        cfg = Qwen3OmniMoeAudioEncoderConfig(**json.loads((root / "audio.json").read_text()))
        cfg._attn_implementation = "eager"
        self.tower = Qwen3OmniMoeAudioEncoder(cfg)
        self.tower.load_state_dict(load_file(root / "tower.safetensors"), strict=True)
        self.tower.eval().to("cuda", dtype=torch.bfloat16)
        self.features = WhisperFeatureExtractor(feature_size=128, sampling_rate=16000)
        self.adapter = torch.jit.load(str(adapter), map_location="cuda").eval()

    def __call__(self, pcm):
        import torch

        with torch.inference_mode():
            wave = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
            feats = (
                self.features(wave, sampling_rate=16000, padding="longest", pad_to_multiple_of=160, return_tensors="pt")
                .input_features[0]
                .to("cuda", dtype=torch.bfloat16)
            )
            lengths = torch.tensor([feats.shape[-1]], device=feats.device)
            frames = self.tower(feats, feature_lens=lengths).last_hidden_state
            return self.adapter(frames.float()).cpu().numpy()


class SpeechCancelledError(Exception):
    pass


class SherryOmni:
    def __init__(self, root: Path, adapter: Path, graph=True):
        import torch
        from qwen_tts import Qwen3TTSModel

        torch.set_num_threads(4)
        self.encode = AcousticInput(root, adapter)
        self.tts = Qwen3TTSModel.from_pretrained(
            str(root / "tts"), device_map="cuda:0", dtype=torch.float32, attn_implementation="eager"
        )
        self.graph = graph
        if graph:
            from .predictor import CodebookGraph

            talker = self.tts.model.talker
            talker.code_predictor.generate = CodebookGraph(talker.code_predictor, talker.config.hidden_size)
        self.decoder = Decoder(
            root / "sherry.so", root / "llama/llama-b13335", next(root.glob("Qwen4-35B-A3B-*-00001-of-00002.gguf"))
        )
        self.cache = None

    def reset(self):
        self.cache = None
        self.decoder.reset()

    def preview(self, pcm):
        self.cache = (pcm, self.encode(pcm))

    def respond(self, pcm, config, cancel, emit):
        language, effort = config
        vectors = self.cache[1] if self.cache and self.cache[0] == pcm else self.encode(pcm)
        self.cache = None
        if not len(vectors) or cancel.is_set():
            return
        phrase = ""

        def on_text(delta):
            nonlocal phrase
            emit("text", delta)
            phrase += delta.replace("*", "").replace("`", "")
            if len(phrase) >= 18 and phrase.rstrip().endswith((".", "!", "?", ";", ",", ":")):
                self._speak(phrase.strip(), language, cancel, emit)
                phrase = ""

        try:
            self.decoder.stream(vectors, language, effort, cancel, on_text)
            if phrase.strip() and not cancel.is_set():
                self._speak(phrase.strip(), language, cancel, emit)
        except SpeechCancelledError:
            pass
        finally:
            if cancel.is_set():
                self.reset()

    def _speak(self, text, language, cancel, emit):
        import torch

        codes = []
        sent = 0
        model = self.tts.model

        def chunk(wav, rate, final=False):
            nonlocal sent
            if rate != 24000:
                raise ValueError("Expected 24 kHz tokenizer")
            end = len(wav) if final else len(wav) - 1920
            if end > sent and not cancel.is_set():
                part = np.clip(wav[sent:end], -1, 1)
                emit("audio", (part * 32767).astype("<i2").tobytes())
                sent = end

        def capture(module, args, output):
            if cancel.is_set():
                raise SpeechCancelledError
            frame = output.hidden_states[-1]
            if frame is None or frame[0, 0].item() == model.config.talker_config.codec_eos_token_id:
                return
            codes.append(frame[0])
            # Retain one frame of lookahead and never replay already emitted samples.
            if len(codes) == 3 or len(codes) % 6 == 0:
                audio, rate = model.speech_tokenizer.decode([{"audio_codes": torch.stack(codes)}])
                chunk(audio[0], rate)

        hook = model.talker.register_forward_hook(capture)
        try:
            audio, rate = self.tts.generate_custom_voice(
                text=text,
                language="Spanish" if language == "es" else "English",
                speaker="ryan",
                non_streaming_mode=True,
                max_new_tokens=192,
                subtalker_dosample=not self.graph,
            )
            chunk(audio[0], rate, True)
        finally:
            hook.remove()
