# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Load the merged backbone from the same revision as the voice stages."""

import json
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn


def snapshot(model: str, revision: str | None) -> Path:
    if Path(model).is_dir():
        return Path(model)
    from vllm_omni.transformers_utils.repo_utils import hf_api

    return Path(
        hf_api().snapshot_download(
            model,
            revision=revision,
            allow_patterns=[
                "audio/*.safetensors",
                "thinker/*.safetensors",
                "thinker/*.json",
                "vocab.json",
                "merges.txt",
            ],
        )
    )


@torch.no_grad()
def load_backbone(model: nn.Module, path: Path, device: torch.device, parts: int) -> None:
    """Materialize a meta model, keeping the large parallel embedding on CPU.

    Qwen4 looks up n-grams on the embedding device and transfers only selected
    rows. Copy numeric slices directly to the final table to avoid a second
    full-sized allocation during concatenation.
    """
    index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    expected = model.state_dict()
    files = defaultdict(list)
    slices = {}
    for key in expected:
        if key.endswith("ngram_embedding.weight"):
            for i in range(parts):
                slices[f"{key.removesuffix('weight')}shard_{i}.weight"] = (key, i)
    required = (set(expected) - {key for key, _ in slices.values()}) | set(slices)
    if required != set(index):
        raise ValueError(f"SherryOmni checkpoint mismatch: {(required ^ set(index)).pop()}")
    for name, filename in index.items():
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError("Invalid SherryOmni shard name")
        files[filename].append(name)

    state = {}
    for filename, names in files.items():
        with safe_open(path / filename, framework="pt", device="cpu") as shard:
            if set(shard.keys()) != set(names):
                raise ValueError(f"Shard index mismatch: {filename}")
            for name in names:
                tensor = shard.get_tensor(name)
                key, i = slices.get(name, (name, None))
                if tensor.dtype != (torch.bfloat16 if expected[key].is_floating_point() else expected[key].dtype):
                    raise ValueError(f"Unexpected SherryOmni dtype: {name}")
                if i is None:
                    state[key] = tensor.to(device)
                    continue
                if key not in state:
                    state[key] = torch.empty(expected[key].shape, dtype=tensor.dtype, device="cpu")
                rows, remainder = divmod(state[key].size(0), parts)
                target = state[key].narrow(0, i * rows, rows)
                if remainder or tensor.shape != target.shape:
                    raise ValueError(f"Invalid n-gram shard: {name}")
                target.copy_(tensor)

    model.load_state_dict(state, strict=True, assign=True)
    # Rotary frequencies are nonpersistent buffers initialized on the host.
    for module in model.modules():
        for name, buffer in module.named_buffers(recurse=False):
            if buffer.device != device:
                setattr(module, name, buffer.to(device))
    model.requires_grad_(False).eval()
