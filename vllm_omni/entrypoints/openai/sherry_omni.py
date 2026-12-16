# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Loopback signaling, ordered WebRTC data channel and WebSocket tunnel mode."""

import asyncio
import json
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from .sherry_session import Respond, Session


def register_routes(app: FastAPI, respond: Respond) -> None:
    lease = asyncio.Lock()

    @app.get("/sherry", include_in_schema=False)
    async def client() -> FileResponse:
        return FileResponse(Path(__file__).with_suffix(".html"))

    @app.websocket("/v1/audio/sherry")
    async def connect(ws: WebSocket, language: str = "es", transport: str = "ws") -> None:
        origin = ws.headers.get("origin")
        if (
            ws.client is None
            or ws.client.host not in ("127.0.0.1", "::1")
            or ws.url.hostname not in ("localhost", "127.0.0.1")
            or (origin and urlsplit(origin).netloc != ws.headers.get("host"))
        ):
            await ws.close(1008)
            return
        if lease.locked() or transport not in ("ws", "rtc") or language not in ("es", "en"):
            await ws.close(1013)
            return
        async with lease:
            await ws.accept()
            pc = channel = session = writer = None
            queue = asyncio.Queue(maxsize=128)
            failed = asyncio.Event()

            def send(kind: str, value: object) -> None:
                if kind == "clear":
                    while not queue.empty():
                        queue.get_nowait()
                if queue.full():
                    failed.set()
                    return
                queue.put_nowait(value if kind == "audio" else json.dumps({"type": kind, "value": value}))

            async def write() -> None:
                try:
                    while True:
                        item = await queue.get()
                        if channel is not None:
                            if channel.bufferedAmount > 512000:
                                failed.set()
                                return
                            channel.send(item)
                        elif isinstance(item, bytes):
                            await ws.send_bytes(item)
                        else:
                            await ws.send_text(item)
                finally:
                    failed.set()

            def receive(data: object) -> None:
                if data == "cancel":
                    session.interrupt()
                elif isinstance(data, bytes) and 0 < len(data) <= 32000:
                    session.feed(data)
                else:
                    failed.set()

            async def read() -> None:
                while True:
                    message = await asyncio.wait_for(ws.receive(), timeout=300)
                    if message["type"] == "websocket.disconnect":
                        return
                    if transport == "ws":
                        receive(message.get("bytes") or message.get("text"))
                    elif message.get("text") != "ping":
                        return

            tasks = []
            try:
                session = Session(respond, send, language)
                if transport == "rtc":
                    from aiortc import RTCConfiguration, RTCPeerConnection, RTCSessionDescription

                    pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))

                    @pc.on("datachannel")
                    def on_channel(ch):
                        nonlocal channel
                        if channel or ch.label != "sherry" or not ch.ordered:
                            ch.close()
                            return
                        channel = ch
                        ch.on("message", receive)
                        ch.on("close", failed.set)

                    offer = await asyncio.wait_for(ws.receive_json(), timeout=15)
                    await pc.setRemoteDescription(RTCSessionDescription(sdp=offer["sdp"], type="offer"))
                    await pc.setLocalDescription(await pc.createAnswer())
                    await ws.send_json({"type": "answer", "sdp": pc.localDescription.sdp})
                writer = asyncio.create_task(write())
                tasks = [asyncio.create_task(read()), asyncio.create_task(failed.wait()), writer]
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
            except (TimeoutError, WebSocketDisconnect, ValueError, KeyError):
                pass
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                if session:
                    await session.close()
                if pc:
                    await pc.close()
                if ws.client_state.name == "CONNECTED":
                    await ws.close()
