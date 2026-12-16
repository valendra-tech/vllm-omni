# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Checkpoint discovery without importing model or CUDA dependencies."""

import json
from pathlib import Path

RELEASE_ID = "valendra-tech/sherryomni-0.1"


def is_sherry_snapshot(folder: str) -> bool:
    if not isinstance(folder, (str, Path)) or not folder:
        return False
    try:
        config = json.loads((Path(folder) / "config.json").read_text())
    except (OSError, ValueError):
        return False
    return isinstance(config, dict) and config.get("model_type") == "sherry_omni"
