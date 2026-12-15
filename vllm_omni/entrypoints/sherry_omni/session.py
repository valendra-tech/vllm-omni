# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded PCM endpointing and per-session output fencing."""

import asyncio
import logging
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np

LOGGER = logging.getLogger(__name__)


class VoiceGate:
    """16 kHz mono PCM16, 20 ms frames, 60 ms attack and 320 ms release."""

    def __init__(self):
        self.pending = bytearray()
        self.preroll = deque(maxlen=10)
        self.frames = []
        self.attack = self.quiet = 0

    def feed(self, pcm):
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
                yield "start", None
            else:
                self.frames.append(frame)
            self.quiet = 0 if voiced else self.quiet + 1
            if self.quiet >= 16 or len(self.frames) >= 1500:
                audio = b"".join(self.frames[: len(self.frames) - max(0, self.quiet - 4)])
                self.frames.clear()
                self.quiet = 0
                yield "commit", audio
            elif self.quiet == 4 or (voiced and len(self.frames) % 50 == 0):
                yield "preview", b"".join(self.frames)


class Session:
    def __init__(self, engine, send, language="es", thinking="off"):
        if language not in ("es", "en") or thinking not in ("off", "low", "high", "auto"):
            raise ValueError("Invalid language or thinking mode")
        self.config = (language, thinking)
        self.engine = engine
        self.send = send
        self.gate = VoiceGate()
        self.loop = asyncio.get_running_loop()
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.cancel = threading.Event()
        self.future = None
        self.closed = False

    def interrupt(self):
        self.cancel.set()
        if self.future:
            self.future.cancel()
        self.cancel = threading.Event()
        self.send("clear", None)

    def feed(self, pcm):
        if self.closed:
            return
        if not isinstance(pcm, bytes) or len(pcm) > 32000:
            raise ValueError("Expected at most one second of PCM16")
        for name, audio in self.gate.feed(pcm):
            if name == "start":
                self.interrupt()
            elif name == "preview":
                if hasattr(self.engine, "preview") and (not self.future or self.future.done()):
                    self.future = self.worker.submit(self._run, audio, self.cancel, True)
            else:
                self.future = self.worker.submit(self._run, audio, self.cancel, False)

    def _deliver(self, cancel, name, value):
        if not self.closed and not cancel.is_set():
            self.send(name, value)

    def _run(self, audio, cancel, preview):
        if cancel.is_set():
            return
        start = time.monotonic()
        first = True

        def emit(name, value):
            nonlocal first
            if name == "audio" and first:
                first = False
                emit("first_pcm_ms", round(1000 * (time.monotonic() - start)))
            self.loop.call_soon_threadsafe(self._deliver, cancel, name, value)

        try:
            if preview:
                self.engine.preview(audio)
            else:
                self.engine.respond(audio, self.config, cancel, emit)
                emit("done", None)
        except Exception:
            LOGGER.exception("SherryOmni inference failed")
            emit("error", "Speech inference failed")

    async def close(self):
        self.closed = True
        self.cancel.set()
        await asyncio.to_thread(self.worker.shutdown, wait=True, cancel_futures=True)
