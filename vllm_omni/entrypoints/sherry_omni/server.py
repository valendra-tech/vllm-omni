# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Loopback signaling, ordered WebRTC data channel and WebSocket tunnel mode."""

import argparse
import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .session import Session


def create_app(factory, client=None):
    @asynccontextmanager
    async def lifespan(app):
        app.state.engine = await asyncio.to_thread(factory)
        try:
            yield
        finally:
            app.state.engine.decoder.close()

    app = FastAPI(title="SherryOmni", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    lease = asyncio.Lock()
    if client:

        @app.get("/")
        def index():
            return FileResponse(client)

    @app.websocket("/sherry")
    async def connect(ws: WebSocket, language: str = "es", thinking: str = "off", transport: str = "ws"):
        origin = ws.headers.get("origin")
        if origin and urlsplit(origin).netloc != ws.headers.get("host"):
            await ws.close(1008)
            return
        if lease.locked() or transport not in ("ws", "rtc"):
            await ws.close(1013)
            return
        async with lease:
            await ws.accept()
            pc = channel = session = writer = None
            queue = asyncio.Queue(maxsize=128)
            failed = asyncio.Event()

            def send(kind, value):
                if kind == "clear":
                    while not queue.empty():
                        queue.get_nowait()
                if queue.full():
                    failed.set()
                    return
                queue.put_nowait(value if kind == "audio" else json.dumps({"type": kind, "value": value}))

            async def write():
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

            def receive(data):
                if data == "cancel":
                    session.interrupt()
                elif isinstance(data, bytes) and len(data) <= 32000:
                    session.feed(data)
                else:
                    failed.set()

            async def read():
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
                session = Session(app.state.engine, send, language, thinking)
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
                if pc:
                    await pc.close()
                if session:
                    await session.close()
                app.state.engine.reset()
                if ws.client_state.name == "CONNECTED":
                    await ws.close()

    return app


def main():
    from .runtime import SherryOmni

    parser = argparse.ArgumentParser(description="SherryOmni resident voice server")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--client", type=Path)
    parser.add_argument("--eager", action="store_true", help="Disable residual codebook graph capture")
    parser.add_argument("--port", type=int, default=17861)
    args = parser.parse_args()
    app = create_app(lambda: SherryOmni(args.root.resolve(), args.adapter.resolve(), graph=not args.eager), args.client)
    uvicorn.run(app, host="127.0.0.1", port=args.port, ws_max_size=65536, ws_max_queue=16)


if __name__ == "__main__":
    main()
