# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run an acoustic turn on the registered SherryOmni model."""

from __future__ import annotations

import os
from argparse import Namespace
from contextlib import aclosing
from typing import TYPE_CHECKING
from uuid import uuid4

from vllm_omni.model_executor.models.sherry_omni import RELEASE_ID, is_sherry_snapshot

from .sherry_session import Emit, Respond

if TYPE_CHECKING:
    from vllm_omni.entrypoints.async_omni import AsyncOmni
    from vllm_omni.model_executor.models.sherry_omni.configuration_sherry_omni import SherryOmniConfig

    from .serving_speech import OmniOpenAIServingSpeech


def configure_listener(args: Namespace) -> None:
    """Choose a safe default before the server creates its listening socket."""
    model = getattr(args, "model", None)
    if model == RELEASE_ID or is_sherry_snapshot(model):
        if getattr(args, "host", None) is None:
            args.host = "127.0.0.1"
        validate_frontend(args, getattr(args, "api_server_count", None) or 1, 1)


def validate_frontend(args: Namespace, frontend_count: int, replica_count: int) -> None:
    if args.host != "127.0.0.1" or getattr(args, "api_key", None) or os.getenv("VLLM_API_KEY"):
        raise ValueError("SherryOmni voice sessions require --host 127.0.0.1 without API keys")
    if frontend_count != 1 or replica_count != 1:
        raise ValueError("SherryOmni requires one frontend and one stage-zero replica")
    if getattr(args, "idle_sleep_timeout", None) is not None:
        raise ValueError("SherryOmni acoustic turns do not support automatic idle sleep")


async def generate_answer(engine: AsyncOmni, pcm: bytes, language: str, followup: bool) -> dict:
    # Each call advances at most four tokens. A cancelled client never schedules
    # another slice and a new turn ID replaces its cache on the same GPU.
    turn_id = uuid4().hex
    while True:
        reply = await engine.collective_rpc(
            "sherry_step", stage_ids=[0], args=(turn_id, pcm, language, followup), timeout=120
        )
        while isinstance(reply, list) and len(reply) == 1:
            reply = reply[0]
        if not isinstance(reply, dict) or ("rows" not in reply and not reply.get("pending")):
            raise RuntimeError("SherryOmni expects a single stage-zero replica and a valid response")
        if not reply.get("pending"):
            return reply
        pcm = b""


def voice_prompt(rows: list, language: str, speaker: str, config: SherryOmniConfig) -> dict:
    from vllm.inputs import tokens_input

    from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import (
        PRECOMPUTED_TEXT_IDS_KEY,
        Qwen3TTSPromptEmbedsBuilder,
    )
    from vllm_omni.model_executor.models.qwen3_tts.soft_tokens import SOFT_TOKENS, validate_rows

    talker = config.talker_config
    validate_rows(rows, len(rows), talker.text_vocab_size)
    # Qwen3-TTS assistant template, retaining the exact byte-piece boundaries.
    # Never tokenize the optional display caption or a transcript.
    header = [config.im_start_token_id, config.assistant_token_id, 198]
    ids = header + [row[0] for row in rows] + [config.im_end_token_id, 198] + header
    info = {
        "task_type": ["CustomVoice"],
        "language": [{"es": "Spanish", "en": "English"}[language]],
        "speaker": [speaker],
        "non_streaming_mode": [True],
        PRECOMPUTED_TEXT_IDS_KEY: [ids],
        SOFT_TOKENS: rows,
    }
    length = Qwen3TTSPromptEmbedsBuilder.estimate_prompt_len_from_additional_information(
        additional_information=info,
        task_type="CustomVoice",
        tokenize_prompt=lambda _: ids,
        codec_language_id=talker.codec_language_id,
        spk_is_dialect=talker.spk_is_dialect,
    )
    prompt = tokens_input(prompt_token_ids=[1] * length)
    prompt["additional_information"] = info
    # Identical greedy tokens need not have identical conditioning.
    prompt["cache_salt"] = uuid4().hex
    return prompt


async def stream_voice(speech: OmniOpenAIServingSpeech, prompt: dict, emit: Emit) -> None:
    from vllm_omni.entrypoints.utils import coerce_param_message_types

    engine = speech.engine_client
    params = coerce_param_message_types([p.clone() for p in engine.default_sampling_params_list], True)
    params[0].max_tokens = min(params[0].max_tokens or 512, 512)
    request_id = "sherry-" + uuid4().hex
    generator = engine.generate(
        prompt=prompt, request_id=request_id, sampling_params_list=params, output_modalities=["audio"]
    )
    chunks = speech._generate_pcm_chunks(
        generator, request_id, include_sample_rate=True, tts_params=prompt["additional_information"]
    )
    delivered = False
    async with aclosing(generator), aclosing(chunks):
        async for pcm, rate in chunks:
            if rate != 24000 or len(pcm) % 2:
                raise ValueError("Expected 24 kHz mono PCM16")
            for start in range(0, len(pcm), 24000):
                emit("audio", pcm[start : start + 24000])
                delivered = True
    if not delivered:
        raise RuntimeError("SherryOmni received no audio from Code2Wav")


def runtime(speech: OmniOpenAIServingSpeech) -> Respond:
    config = speech.engine_client.model_config.hf_config

    async def respond(pcm: bytes, language: str, followup: bool, emit: Emit) -> None:
        reply = await generate_answer(speech.engine_client, pcm, language, followup)
        prompt = voice_prompt(reply["rows"], language, config.sherry_speaker, config)
        emit("text", reply["text"])
        await stream_voice(speech, prompt, emit)

    return respond
