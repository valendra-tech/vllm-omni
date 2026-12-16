# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage zero owns both the merged acoustic backbone and the codec Talker."""

from collections.abc import Iterable

import torch

from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_talker import Qwen3TTSTalkerForConditionalGeneration

from .checkpoint import snapshot
from .thinker import Thinker


class SherryOmniForConditionalGeneration(Qwen3TTSTalkerForConditionalGeneration):
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        self.config.validate_checkpoint()
        if self.vllm_config.parallel_config.world_size != 1:
            raise ValueError("SherryOmni 0.1 requires a single stage-zero GPU")
        revision = getattr(self.config, "_commit_hash", None) or self.vllm_config.model_config.revision
        root = snapshot(self.model_path, revision)
        loaded = super().load_weights(weights)
        self.thinker = Thinker(root, self.config, self.text_embedding.weight.device)
        return loaded

    def sherry_step(self, turn_id: str, pcm: bytes, language: str, followup: bool) -> dict:
        return self.thinker.step(turn_id, pcm, language, followup)
