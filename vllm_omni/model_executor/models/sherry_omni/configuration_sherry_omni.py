# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SherryOmni's public checkpoint schema. The scheduled AR stage emits codec IDs."""

from vllm_omni.model_executor.models.qwen3_tts.configuration_qwen3_tts import Qwen3TTSConfig


class SherryOmniConfig(Qwen3TTSConfig):
    model_type = "sherry_omni"

    def __init__(
        self, *, thinker_config=None, acoustic_config=None, sherry_speaker="ryan", sherry_version="0.1", **kwargs
    ):
        super().__init__(**kwargs)
        self.thinker_config = thinker_config or {}
        self.acoustic_config = acoustic_config or {}
        self.sherry_speaker = sherry_speaker
        self.sherry_version = sherry_version

    def validate_checkpoint(self) -> None:
        if (
            self.sherry_version != "0.1"
            or self.thinker_config.get("model_type") != "qwen4_moe_text"
            or self.thinker_config.get("hidden_size") != 2048
            or self.thinker_config.get("num_hidden_layers") != 40
            or self.thinker_config.get("num_experts") != 256
            or self.thinker_config.get("num_experts_per_tok") != 8
            or self.thinker_config.get("ple_layer_ids") != [2]
            or self.thinker_config.get("split_ngram_parts") != 128
            or self.acoustic_config.get("output_dim") != 2048
            or self.tts_model_type != "custom_voice"
            or self.sherry_speaker not in (self.talker_config.spk_id or {})
        ):
            raise ValueError("Expected a complete SherryOmni 0.1 checkpoint")
