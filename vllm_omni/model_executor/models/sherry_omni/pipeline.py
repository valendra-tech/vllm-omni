# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SherryOmni: acoustic reasoning and codec generation → streaming waveform."""

from dataclasses import replace

from vllm_omni.config.endpoint_policy import speech_only_endpoint_restrictions
from vllm_omni.model_executor.models.qwen3_tts.pipeline import QWEN3_TTS_PIPELINE

_ARCH = "SherryOmniForConditionalGeneration"
_voice, _decoder = QWEN3_TTS_PIPELINE.stages
SHERRY_OMNI_PIPELINE = replace(
    QWEN3_TTS_PIPELINE,
    model_type="sherry_omni",
    endpoint_restrictions=speech_only_endpoint_restrictions("SherryOmni"),
    model_arch=_ARCH,
    hf_architectures=(_ARCH,),
    default_deploy_config_name="sherry_omni.yaml",
    stages=(replace(_voice, model_arch=_ARCH), _decoder),
)
