# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Replay short single-turn recordings at wall-clock speed over one connection."""
import argparse
import asyncio
import json
import time
import wave

import numpy as np
from websockets.asyncio.client import connect


async def turn(ws, path):
    with wave.open(path, "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
            raise ValueError("Expected 16 kHz mono PCM16")
        pcm = wav.readframes(wav.getnframes()) + bytes(16000)
    last = None

    async def play():
        nonlocal last
        start = time.monotonic()
        for offset in range(0, len(pcm) - 639, 640):
            frame = pcm[offset : offset + 640]
            await asyncio.sleep(max(0, start + offset / 32000 - time.monotonic()))
            if np.mean(np.frombuffer(frame, "<i2").astype(float) ** 2) > 350**2:
                last = time.monotonic()
            await ws.send(frame)

    async def listen():
        stats = {"input": path, "text": "", "bytes": 0}
        while True:
            msg = await asyncio.wait_for(ws.recv(), 60)
            if isinstance(msg, bytes):
                if not stats["bytes"] and last is not None:
                    stats["last_voice_to_client_ms"] = round((time.monotonic() - last) * 1000)
                stats["bytes"] += len(msg)
                continue
            event = json.loads(msg)
            kind = event["type"]
            if kind == "text":
                stats["text"] += event["value"]
            elif kind == "first_pcm_ms":
                stats[kind] = event["value"]
            elif kind == "error":
                raise RuntimeError(event["value"])
            elif kind == "done":
                if not stats["bytes"]:
                    raise RuntimeError("No audio returned")
                print(json.dumps(stats, ensure_ascii=False))
                return

    await asyncio.gather(play(), listen())


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+")
    parser.add_argument("--url", default="ws://127.0.0.1:17861/sherry?language=es")
    args = parser.parse_args()
    async with connect(args.url) as ws:
        for path in args.files:
            await turn(ws, path)


if __name__ == "__main__":
    asyncio.run(main())
