# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded PCM endpointing and per-session output fencing."""

import asyncio
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable, Iterator

import numpy as np

LOGGER = logging.getLogger(__name__)
Emit = Callable[[str, object], None]
Respond = Callable[[bytes, str, bool, Emit], Awaitable[None]]


class VoiceGate:
    """16 kHz mono PCM16, 20 ms frames, 60 ms attack and 320 ms release."""

    def __init__(self) -> None:
        self.pending = bytearray()
        self.preroll = deque(maxlen=10)
        self.frames = []
        self.attack = self.quiet = 0

    def feed(self, pcm: bytes) -> Iterator[tuple[str, bytes]]:
        self.pending.extend(pcm)
        while len(self.pending) >= 640:
            frame = bytes(self.pending[:640])
            del self.pending[:640]
            samples = np.frombuffer(frame, "<i2").astype(np.float32)
            voiced = samples @ samples > 320 * 350**2
            if not self.frames:
                self.preroll.append(frame)
                self.attack = self.attack + 1 if voiced else 0
                if self.attack < 3:
                    continue
                self.frames = list(self.preroll)
                self.preroll.clear()
                self.attack = 0
                yield "start", b""
            else:
                self.frames.append(frame)
            self.quiet = 0 if voiced else self.quiet + 1
            if self.quiet >= 16 or len(self.frames) >= 1500:
                audio = b"".join(self.frames[: len(self.frames) - max(0, self.quiet - 4)])
                self.frames.clear()
                self.quiet = 0
                yield "commit", audio


class Session:
    def __init__(self, respond: Respond, send: Emit, language: str) -> None:
        self.language = language
        self.respond = respond
        self.send = send
        self.gate = VoiceGate()
        self.followup = False
        self.active: asyncio.Task | None = None
        self.pending: set[asyncio.Task] = set()

    def interrupt(self, *, explicit: bool = True) -> None:
        if self.active and not self.active.done():
            self.active.cancel()
            self.followup = False
        self.active = None
        if explicit:
            self.gate = VoiceGate()
            self.followup = False
        self.send("clear", None)

    def feed(self, pcm: bytes) -> None:
        if not isinstance(pcm, bytes) or not 0 < len(pcm) <= 32000:
            raise ValueError("Expected at most one second of PCM16")
        for name, audio in self.gate.feed(pcm):
            if name == "start":
                self.interrupt(explicit=False)
            else:
                self.active = asyncio.create_task(self._run(audio))
                self.pending.add(self.active)
                self.active.add_done_callback(self.pending.discard)

    async def _run(self, audio: bytes) -> None:
        owner = asyncio.current_task()
        start = time.monotonic()
        first = True

        def emit(name: str, value: object) -> None:
            nonlocal first
            if self.active is not owner:
                return
            if name == "audio" and first:
                first = False
                emit("first_pcm_ms", round(1000 * (time.monotonic() - start)))
            self.send(name, value)

        try:
            await self.respond(audio, self.language, self.followup, emit)
            if self.active is owner:
                self.followup = True
                emit("done", None)
        except Exception:
            LOGGER.exception("SherryOmni inference failed")
            if self.active is owner:
                self.followup = False
            emit("error", "Speech inference failed")

    async def close(self) -> None:
        if self.active:
            self.active.cancel()
        self.active = None
        await asyncio.gather(*self.pending, return_exceptions=True)
