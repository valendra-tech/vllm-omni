# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Build a local S320 snapshot from explicitly selected inference tensors."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .weights import acoustic_key, inspect_thinker

VOICES = ("Dave", "Alba", "Bruno", "Clara", "Mateo", "Piper")

CHAT_TEMPLATE = r"""
{%- set effort = reasoning_effort | default('off', true) -%}
{%- if effort == 'none' -%}{%- set effort = 'off' -%}{%- endif -%}
{%- if effort not in ['off', 'low', 'high', 'xhigh'] -%}
    {{- raise_exception('Unsupported Qwen4 reasoning effort') -}}
{%- endif -%}
{{- '<|im_start|>system\nReasoning effort is set to ' + effort + '.<|im_end|>\n' -}}
{%- for message in messages -%}
    {{- '<|im_start|>' + message.role + '\n' -}}
    {%- if message.role == 'assistant' -%}
        {%- set reply = message.content if message.content is string else
            message.content | selectattr('type','equalto','text') | map(attribute='text') | join -%}
        {{- reply.split('</think>')[-1].split('<think>')[0] -}}
    {%- elif message.content is string -%}
        {{- message.content -}}
    {%- else -%}
        {%- for part in message.content -%}
            {%- if part.type in ['audio', 'audio_url', 'input_audio'] -%}
                {{- '<|audio_pad|>' -}}
            {%- elif part.type == 'text' -%}
                {{- part.text -}}
            {%- else -%}
                {{- raise_exception('SherryOmni accepts text and audio only') -}}
            {%- endif -%}
        {%- endfor -%}
    {%- endif -%}
    {{- '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\n<think>' + ('</think>' if effort == 'off' else '') -}}
{%- endif -%}
"""


def write_tokenizer(root: Path):
    # Transformers reloads generation settings from disk after constructing
    # the model. The raw outer config has only speech-vocabulary control IDs.
    generation = {"bos_token_id": 248044, "eos_token_id": [248044, 248046], "pad_token_id": 248044}
    (root / "generation_config.json").write_text(json.dumps(generation, indent=2))
    # Omni otherwise searches subfolders and picks the speech vocabulary.
    config = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        "eos_token": "<|im_end|>",
        "pad_token": "<|endoftext|>",
        "model_max_length": 32768,
    }
    (root / "tokenizer_config.json").write_text(json.dumps(config, indent=2))
    (root / "chat_template.jinja").write_text(CHAT_TEMPLATE)


def speaker_rows(table, voices):
    if set(voices) != set(VOICES) or table.shape != (3072, 1024):
        raise ValueError("Expected the six S320 speakers and Omni codec embedding")
    result = table.clone()
    ids = {}
    # Reserved speaker IDs are outside the 2048 acoustic codebook.
    for i, name in enumerate(VOICES, 2301):
        vector = voices[name]
        if vector.shape != (1024,) or not torch.isfinite(vector).all():
            raise ValueError(f"Invalid {name} speaker embedding")
        result[i].copy_(vector)
        ids[name.lower()] = i
    return result, ids


def _speech(omni, profiles, root):
    config = json.loads((omni / "config.json").read_text())
    index = json.loads((omni / "model.safetensors.index.json").read_text())["weight_map"]
    embed = "thinker.model.embed_tokens.weight"
    selected = {k: v for k, v in index.items() if k.startswith(("talker.", "code2wav.")) or k == embed}
    if len(selected) != 8268:
        raise ValueError("Incomplete Omni speech inventory")
    tensors = {}
    for filename in sorted(set(selected.values())):
        if Path(filename).name != filename:
            raise ValueError("Invalid Omni shard name")
        with safe_open(omni / filename, framework="pt") as shard:
            for name, source in selected.items():
                if source == filename:
                    tensors[name] = shard.get_tensor(name)
    key = "talker.model.codec_embedding.weight"
    tensors[key], ids = speaker_rows(tensors[key], load_file(profiles))
    config["talker_config"]["speaker_id"] = ids
    tensors["speech_embedding.weight"] = tensors.pop(embed)
    save_file(tensors, root / "speech.safetensors")
    tokenizer = root / "speech_tokenizer"
    tokenizer.mkdir()
    for name in ("merges.txt", "vocab.json", "tokenizer_config.json"):
        shutil.copyfile(omni / name, tokenizer / name)
    return config


def _acoustic(cohere, alignment, projector, root):
    cfg = json.loads((cohere / "config.json").read_text())["encoder_config"]
    base = load_file(alignment)
    update = load_file(projector)
    if set(update) != {k for k in base if k.startswith("project.")} or len(update) != 5:
        raise ValueError("Incomplete S320 projector")
    state = load_file(cohere / "model.safetensors") | base | update
    selected = {key: v for name, v in state.items() if (key := acoustic_key(name)) is not None}
    if len(selected) != 2034:
        raise ValueError("Incomplete S320 encoder or adapters")
    save_file(selected, root / "acoustic.safetensors")
    frontend = json.loads((cohere / "processor_config.json").read_text())["feature_extractor"]
    processor = {"processor_class": "SherryOmniProcessor", "feature_extractor": frontend}
    (root / "processor_config.json").write_text(json.dumps(processor, indent=2))
    return cfg


def write_index(root, index):
    # Safetensors stores the header length as an unsigned little-endian u64.
    # Count payload bytes without materializing the host n-gram table.
    total = 0
    for name in set(index.values()):
        path = root / name
        with path.open("rb") as stream:
            total += path.stat().st_size - 8 - int.from_bytes(stream.read(8), "little")
    manifest = {"metadata": {"total_size": total}, "weight_map": index}
    (root / "model.safetensors.index.json").write_text(json.dumps(manifest, indent=2))


def pack(args):
    dst = args.output.absolute()
    if dst.exists():
        raise FileExistsError(dst)
    thinker = args.backbone / "thinker"
    index = inspect_thinker(thinker)
    if index != json.loads((thinker / "model.safetensors.index.json").read_text())["weight_map"]:
        raise ValueError("Inconsistent thinker shard index")
    # Staging with links is only for local testing on a separate temporary filesystem.
    if args.staging_links and dst.parent.stat().st_dev == thinker.stat().st_dev:
        raise ValueError("Use hard links for same-filesystem snapshots")
    reserve = 1 if args.staging_links else 6
    if shutil.disk_usage(dst.parent).free < (11 + reserve) * 2**30:
        raise OSError(f"Need at least {11 + reserve} GiB free before packaging")
    with tempfile.TemporaryDirectory(dir=dst.parent) as temp:
        root = Path(temp)
        for name in sorted(set(index.values())):
            src = (thinker / name).resolve()
            if args.staging_links:
                (root / name).symlink_to(src)
            else:
                os.link(src, root / name)
        shutil.copyfile(thinker / "tokenizer.json", root / "tokenizer.json")
        write_tokenizer(root)
        config = _speech(args.omni, args.profiles, root)
        text = json.loads((args.backbone / "config.json").read_text())["thinker_config"]
        text.update(model_type="qwen4_exp_text", architectures=["Qwen4ExpForCausalLM"])
        config.update(
            model_type="sherry_omni",
            architectures=["SherryOmniForConditionalGeneration"],
            thinker_config=text,
            acoustic_config=_acoustic(args.cohere, args.alignment, args.projector, root),
            sherry_speaker="dave",
            staging_links=args.staging_links,
        )
        for name in ("speech.safetensors", "acoustic.safetensors"):
            with safe_open(root / name, framework="pt") as shard:
                if index.keys() & set(shard.keys()):
                    raise ValueError("Overlapping component weights")
                index.update(dict.fromkeys(shard.keys(), name))
        (root / "config.json").write_text(json.dumps(config, indent=2))
        write_index(root, index)
        checksums = {}
        for path in sorted(root.rglob("*")):
            if path.is_file():
                with path.open("rb") as stream:
                    checksums[str(path.relative_to(root))] = hashlib.file_digest(stream, "sha256").hexdigest()
        (root / "checksums.json").write_text(json.dumps(checksums, indent=2))
        root.rename(dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("backbone", "omni", "profiles", "cohere", "alignment", "projector", "output"):
        parser.add_argument("--" + option, type=Path, required=True)
    parser.add_argument("--staging-links", action="store_true", help="Non-portable cross-device test only")
    pack(parser.parse_args())
