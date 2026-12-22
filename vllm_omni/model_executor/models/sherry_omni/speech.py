# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Per-request Qwen4 answer to Omni speech vocabulary conversion."""

from collections.abc import Callable


class SpeechPrefix:
    def __init__(self) -> None:
        self.raw = ""
        self.tokens: list[int] = []
        self.closed = False

    def commit(self, raw: str, encode: Callable[[str], list[int]], *, final: bool = False) -> list[int]:
        """Return newly stable Talker IDs from a cumulative answer, excluding reasoning."""
        if self.closed or not raw.startswith(self.raw):
            raise ValueError("Invalid or closed speech prefix")
        text = raw.lstrip()
        if text.startswith("<think>"):
            _, delimiter, text = text.partition("</think>")
            if not delimiter and final:
                raise ValueError("Unclosed reasoning block")
        if "<think>" in text or "</think>" in text or "<|" in text:
            raise ValueError("Unexpected control token in speech")
        # The last word may still be extended or merged by the speech BPE.
        words = text.split()
        if not final and text and not text[-1].isspace():
            words = words[:-1]
        stable = " ".join(words)
        ids = encode(stable) if stable else []
        if ids[: len(self.tokens)] != self.tokens:
            raise ValueError("Speech tokenizer revised already emitted tokens")
        delta = ids[len(self.tokens) :]
        self.tokens, self.raw, self.closed = ids, raw, final
        return delta
