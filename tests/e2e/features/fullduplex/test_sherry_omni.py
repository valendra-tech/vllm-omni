# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import asyncio
import json
import socket

import numpy as np
import pytest

from vllm_omni.entrypoints.sherry_omni.session import Session, VoiceGate

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

VOICE = np.full(320, 4000, dtype="<i2").tobytes()
QUIET = bytes(640)


def test_endpoint_preserves_onset_and_rejects_click():
    gate = VoiceGate()
    assert not list(gate.feed(QUIET * 12 + VOICE + QUIET * 20))
    audio = VOICE * 20 + QUIET * 20
    events = list(gate.feed(audio[:637])) + list(gate.feed(audio[637:]))
    assert [name for name, _ in events] == ["start", "preview", "commit"]
    assert events[1][1] == events[-1][1]
    assert VOICE * 20 in events[-1][1]


def test_interruption_fences_late_worker_audio():
    async def scenario():
        events = []
        started = asyncio.Event()
        finished = asyncio.Event()

        class Fake:
            def respond(self, audio, config, cancel, emit):
                loop.call_soon_threadsafe(started.set)
                assert cancel.wait(2)
                emit("audio", b"stale")
                loop.call_soon_threadsafe(finished.set)

        loop = asyncio.get_running_loop()
        session = Session(Fake(), lambda name, data: events.append((name, data)))
        session.feed(VOICE * 20 + QUIET * 20)
        await asyncio.wait_for(started.wait(), 2)
        session.feed(VOICE * 5)
        await asyncio.wait_for(finished.wait(), 2)
        await session.close()
        assert ("audio", b"stale") not in events
        assert [e[0] for e in events].count("clear") == 2

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["ws", "rtc"])
def test_loopback_audio_and_session_reset(transport):
    websockets = pytest.importorskip("websockets.asyncio.client")
    if transport == "rtc":
        rtc = pytest.importorskip("aiortc")
    import uvicorn

    from vllm_omni.entrypoints.sherry_omni.server import create_app

    class Engine:
        resets = 0

        def reset(self):
            self.resets += 1

        def respond(self, audio, config, cancel, emit):
            assert config == ("en", "low")
            assert VOICE * 20 in audio
            emit("audio", b"reply")

    async def scenario():
        engine = Engine()
        app = create_app(lambda: engine)
        app.state.engine = engine
        server = uvicorn.Server(uvicorn.Config(app, lifespan="off", log_level="error"))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            task = asyncio.create_task(server.serve(sockets=[sock]))
            peer = None
            try:
                while not server.started:
                    if task.done():
                        task.result()
                        pytest.fail("Server failed to start")
                    await asyncio.sleep(0.01)
                url = f"ws://127.0.0.1:{port}/sherry?language=en&thinking=low&transport={transport}"
                async with websockets.connect(url, proxy=None) as ws:
                    pcm = VOICE * 20 + QUIET * 20
                    if transport == "rtc":
                        peer = rtc.RTCPeerConnection(rtc.RTCConfiguration(iceServers=[]))
                        ch = peer.createDataChannel("sherry")
                        inbox = asyncio.Queue()
                        ch.on("message", inbox.put_nowait)
                        ch.on("open", lambda: ch.send(pcm))
                        await peer.setLocalDescription(await peer.createOffer())
                        await ws.send(json.dumps({"sdp": peer.localDescription.sdp}))
                        await peer.setRemoteDescription(rtc.RTCSessionDescription(**json.loads(await ws.recv())))
                        receive = inbox.get
                    else:
                        await ws.send(pcm)
                        receive = ws.recv
                    assert json.loads(await receive())["type"] == "clear"
                    assert json.loads(await receive())["type"] == "first_pcm_ms"
                    assert await receive() == b"reply"
                    assert json.loads(await receive())["type"] == "done"
            finally:
                if peer:
                    await peer.close()
                server.should_exit = True
                await task
            assert engine.resets == 1

    asyncio.run(asyncio.wait_for(scenario(), 15))
