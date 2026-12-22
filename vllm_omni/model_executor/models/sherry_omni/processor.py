# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Audio-only multimodal processing for Qwen4 prefill."""

import numpy as np
from transformers import BatchFeature, CohereAsrFeatureExtractor
from vllm.multimodal.inputs import MultiModalFieldConfig
from vllm.multimodal.parse import MultiModalDataParser
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
)

AUDIO_PAD = "<|audio_pad|>"


def extract_audio(waves):
    if any(np.ndim(x) != 1 or not 0 < len(x) <= 480000 or not np.isfinite(x).all() for x in waves):
        raise ValueError("Expected finite mono audio of at most 30 seconds at 16 kHz")
    features = CohereAsrFeatureExtractor()(waves, sampling_rate=16000, return_tensors="pt")
    mask = features.attention_mask
    # Three stride-2 convolutions followed by frame pairing, each rounding up.
    return BatchFeature(
        {
            "audio_features": features.input_features,
            "audio_mask": mask,
            "audio_lengths": (mask.sum(-1) + 15) // 16,
        }
    )


class SherryInfo(BaseProcessingInfo):
    def get_supported_mm_limits(self):
        return {"audio": None}

    def get_data_parser(self):
        return MultiModalDataParser(target_sr=16000, target_channels=1)


class SherryDummyInputs(BaseDummyInputsBuilder[SherryInfo]):
    def get_dummy_text(self, mm_counts):
        return AUDIO_PAD * mm_counts.get("audio", 0)

    def get_dummy_mm_data(self, seq_len, mm_counts, mm_options):
        return {
            "audio": self._get_dummy_audios(
                length=480000, num_audios=mm_counts.get("audio", 0), overrides=mm_options.get("audio")
            )
        }


class SherryProcessor(BaseMultiModalProcessor[SherryInfo]):
    def _call_hf_processor(self, hf_data, hf_kwargs):
        return extract_audio(hf_data["audio"])

    def _get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs):
        return {
            "audio_features": MultiModalFieldConfig.batched("audio"),
            "audio_mask": MultiModalFieldConfig.batched("audio"),
            "audio_lengths": MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
        }

    def _get_prompt_updates(self, mm_items, hf_processor_mm_kwargs, out_mm_kwargs):
        pad = self.info.get_tokenizer().convert_tokens_to_ids(AUDIO_PAD)
        if pad != 248076:
            raise ValueError("Unexpected Qwen4 audio pad")
        lengths = out_mm_kwargs.get_data()["audio_lengths"]
        return [PromptReplacement(modality="audio", target=[pad], replacement=lambda i: [pad] * int(lengths[i]))]
