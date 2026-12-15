# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Export an externally trained CTC network and matching Qwen4 rows on the deployment device."""

import argparse
import importlib
from pathlib import Path

import torch


class Projection(torch.nn.Module):
    def __init__(self, model, rows):
        super().__init__()
        self.model = model
        self.register_buffer("rows", rows)

    def forward(self, frames):
        lengths = torch._shape_as_tensor(frames)[:1]
        logits = self.model(frames[None], lengths)[0]
        ids, index = logits.argmax(-1).unique_consecutive(return_inverse=True)
        sums = logits.new_zeros(ids.shape[0], logits.shape[1]).index_add_(0, index, logits)
        means = sums / index.bincount().clamp_min(1)[:, None]
        return means[ids != 0, 1:].softmax(-1) @ self.rows


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    api = importlib.import_module(args.provider)
    model = api.load_adapter(args.checkpoint)
    table = torch.from_file(str(args.table), size=args.table.stat().st_size // 2, dtype=torch.bfloat16).reshape(
        -1, 2048
    )
    layer = Projection(model, table[api.embedding_rows(model.alphabet)].float()).to("cuda").eval()
    traced = torch.jit.trace(layer, torch.randn(24, 2048, device="cuda"))
    sample = torch.randn(37, 2048, device="cuda")
    torch.testing.assert_close(traced(sample), layer(sample))
    traced.save(args.output)


if __name__ == "__main__":
    main()
