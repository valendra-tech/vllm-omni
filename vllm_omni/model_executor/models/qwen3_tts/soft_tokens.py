# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Internal sparse token distributions for CustomVoice conditioning."""

import math

import torch
from torch import nn

SOFT_TOKENS = "_qwen3_tts_soft_tokens"


def validate_rows(rows: list, length: int, vocab_size: int) -> None:
    if not isinstance(rows, list) or not 1 <= len(rows) == length <= 512:
        raise ValueError("Invalid soft token count")
    for row in rows:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError("Expected two token IDs and one probability per row")
        a, b, weight = row
        if not all(type(i) is int and 0 <= i < vocab_size for i in (a, b)):
            raise ValueError("Invalid soft token ID")
        if not isinstance(weight, float) or not math.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError("Invalid soft token probability")


def mix_embeddings(table: nn.Embedding, rows: list, length: int) -> torch.Tensor:
    validate_rows(rows, length, table.num_embeddings)
    data = torch.tensor(rows, device=table.weight.device, dtype=torch.float32)
    left, right = table(data[:, :2].long()).unbind(1)
    return torch.lerp(left, right, data[:, 2:].to(left.dtype)).unsqueeze(0)
