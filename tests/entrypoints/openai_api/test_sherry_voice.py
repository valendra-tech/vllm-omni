# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import asyncio
import json
import socket

import numpy as np
import pytest

from vllm_omni.entrypoints.openai.sherry_omni import register_routes
from vllm_omni.entrypoints.openai.sherry_session import Session, VoiceGate

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

VOICE = np.full(320, 4000, dtype="<i2").tobytes()
QUIET = bytes(640)


def test_release_defaults_to_loopback_and_rejects_unsupported_deployments(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from vllm_omni.entrypoints.openai.sherry_runtime import configure_listener, validate_frontend
    from vllm_omni.model_executor.models.sherry_omni import is_sherry_snapshot

    monkeypatch.delenv("VLLM_API_KEY", raising=False)
    args = SimpleNamespace(host=None, model="valendra-tech/sherryomni-0.1")
    configure_listener(args)
    assert args.host == "127.0.0.1"
    args.model, args.host = str(tmp_path), None
    (tmp_path / "config.json").write_text('{"model_type":"qwen3_tts"}')
    configure_listener(args)
    assert args.host is None and not is_sherry_snapshot(args.model)
    (tmp_path / "config.json").write_text('{"model_type":"sherry_omni"}')
    configure_listener(args)
    assert args.host == "127.0.0.1" and is_sherry_snapshot(args.model)
    validate_frontend(args, 1, 1)
    with pytest.raises(ValueError, match="replica"):
        validate_frontend(args, 1, 2)
    args.idle_sleep_timeout = 60
    with pytest.raises(ValueError, match="idle"):
        validate_frontend(args, 1, 1)
    args.idle_sleep_timeout, args.host = None, "0.0.0.0"
    with pytest.raises(ValueError, match="127.0.0.1"):
        validate_frontend(args, 1, 1)


def test_cancelled_turn_cannot_consume_the_next_answer():
    from vllm_omni.entrypoints.openai.sherry_runtime import generate_answer

    async def scenario():
        started = asyncio.Event()
        calls = []

        class Engine:
            async def collective_rpc(self, method, *, stage_ids, args, timeout):
                assert method == "sherry_step" and stage_ids == [0]
                turn_id, pcm, language, followup = args
                calls.append(turn_id)
                if language == "es":
                    if pcm:
                        return [[{"pending": True}]]
                    started.set()
                    await asyncio.Event().wait()
                assert pcm == VOICE and not followup
                return [[{"text": "next", "rows": [[1, 2, 0.1]]}]]

        engine = Engine()
        task = asyncio.create_task(generate_answer(engine, VOICE, "es", False))
        await started.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert (await generate_answer(engine, VOICE, "en", False))["text"] == "next"
        assert calls[0] == calls[1] != calls[2]

    asyncio.run(asyncio.wait_for(scenario(), 3))


def test_endpoint_preserves_onset_and_rejects_click():
    gate = VoiceGate()
    assert not list(gate.feed(QUIET * 12 + VOICE + QUIET * 20))
    audio = VOICE * 20 + QUIET * 20
    events = list(gate.feed(audio[:637])) + list(gate.feed(audio[637:]))
    assert [name for name, _ in events] == ["start", "commit"]
    assert VOICE * 20 in events[-1][1]


def test_followup_requires_a_completed_turn_on_the_same_connection():
    async def scenario():
        history = []

        async def respond(audio, language, followup, emit):
            history.append(followup)
            emit("audio", b"reply")

        for reset in (True, False):
            session = Session(respond, lambda *_: None, "es")
            for turn in range(3):
                if reset and turn == 2:
                    session.interrupt()
                session.feed(VOICE * 20 + QUIET * 20)
                await session.active
            await session.close()
        assert history == [False, True, False, False, True, True]

    asyncio.run(scenario())


def test_interruption_fences_late_worker_audio():
    async def scenario():
        events = []
        started = asyncio.Event()
        finished = asyncio.Event()

        async def respond(audio, language, followup, emit):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                emit("audio", b"stale")
                finished.set()

        session = Session(respond, lambda name, data: events.append((name, data)), "es")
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
    from fastapi import FastAPI

    async def respond(audio, language, followup, emit):
        assert language == "en" and not followup
        assert VOICE * 20 in audio
        emit("audio", b"reply")

    async def scenario():
        app = FastAPI()
        register_routes(app, respond)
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
                url = f"ws://127.0.0.1:{port}/v1/audio/sherry?language=en&transport={transport}"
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

    asyncio.run(asyncio.wait_for(scenario(), 15))
