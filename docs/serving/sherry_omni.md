# SherryOmni

SherryOmni is an experimental bilingual speech-to-speech model based on
Qwen4-35B-A3B. It accepts spoken requests in Spanish or English and streams
an interruptible spoken reply.

## Run locally

The planned Hugging Face ID is `valendra-tech/sherryomni-0.1`. The weights
are not published yet. Until release, substitute the path of a complete
exported snapshot for the ID. Full-size GPU serving is pending validation.

```bash
vllm serve valendra-tech/sherryomni-0.1 --omni
```

Use the CUDA dependencies of this fork. Transformers 5.22 calls the Qwen4
MoE implementation `Qwen4Exp`. The bundled deployment targets a dedicated
96 GB GPU and a single frontend. Budget about 65.3 GiB of VRAM for the
backbone alone and 38.2 GiB of host RAM for the n-gram table, plus working
memory, the audio components and caches. These are weight sizes, not measured
peak usage. WebRTC also needs `aiortc`.

Open `http://127.0.0.1:8000/sherry`, select a language and start the
microphone. The voice socket accepts one loopback connection at a time.
The release ID and local snapshots default to `--host 127.0.0.1`. Use that
flag explicitly with a renamed Hub repository. This preview requires one
stage-zero replica, no API keys and no automatic idle sleep. WebSocket also
works through an SSH tunnel.

## Snapshot layout

The root `config.json` selects `model_type: sherry_omni` and architecture
`SherryOmniForConditionalGeneration`. It contains the backbone, acoustic and
Talker configurations and default voice. All assets belong to one snapshot:

| Location | Contents |
| --- | --- |
| Root | Talker weights, voice vocabulary, merges, tokenizer and generation settings |
| `thinker/` | Merged BF16 Qwen4 shards, weight index and `tokenizer.json` |
| `audio/` | `tower.safetensors` and FP32 `projector.safetensors` |
| `speech_tokenizer/` | Codec weights and configuration |

## What runs where

1. Stage zero encodes 16 kHz microphone audio with the frozen Qwen3-ASR-1.7B
   audio tower. The temporal projector supplies continuous 2048-dimensional
   embeddings to Qwen4-35B-A3B. The audio positions keep constant token IDs
   for the parallel n-gram lookup. There is no input transcript. The stage
   runs Transformers decoding in slices of up to four tokens, using its own
   cache rather than vLLM paged attention.
2. Qwen4 generates a short greedy answer. Each step maps the two most likely
   byte-level pieces into the Talker vocabulary. When both pieces map to the
   same number of rows, the alternative gets its two-way softmax weight capped
   at 0.1. Otherwise only the winning piece is used. The decoded caption is
   for display. It is never passed through a text-to-speech API.
3. The native Qwen3-TTS Talker mixes embedding rows before text projection.
   Code2Wav streams 24 kHz mono PCM16. This bridge still depends on discrete
   response tokens; it is not a trained contextual hidden-state projection.
   Audio starts after Qwen4 finishes its answer. The microphone stays open
   for interruption, but the model does not listen and speak simultaneously.

## Protocol and smoke check

Send little-endian 16 kHz mono PCM16 binary messages of at most 32,000 bytes
to `/v1/audio/sherry?language=es&transport=ws` (`en` for English). The server
detects speech after 60 ms, commits after 320 ms of quiet and caps each turn
at 30 seconds. It keeps at most one preceding exchange when it fits the
768-token context, reserving 96 tokens for the answer. Send `cancel` to
interrupt and reset history. On `clear`, discard queued playback. The
`first_pcm_ms` event measures from commit, excluding endpoint detection.

With the server running, use a short spoken question in a 16 kHz mono PCM16
WAV file. This checks the entire WebSocket path and writes the answer locally:

```bash
python - question.wav es <<'PY'
import json, sys, wave
from websockets.sync.client import connect

with wave.open(sys.argv[1]) as source:
    assert source.getparams()[:3] == (1, 2, 16000)
    audio = source.readframes(source.getnframes()) + bytes(16000)
with connect(f"ws://127.0.0.1:8000/v1/audio/sherry?language={sys.argv[2]}") as ws:
    for i in range(0, len(audio), 640):
        ws.send(audio[i:i+640])
    pcm = bytearray()
    while True:
        message = ws.recv(timeout=150)
        if isinstance(message, bytes):
            pcm.extend(message)
            continue
        event = json.loads(message)
        print(event)
        if event["type"] == "error":
            raise RuntimeError(event["value"])
        if event["type"] == "clear":
            pcm.clear()
        if event["type"] == "done":
            break
    assert any(pcm) and len(pcm) % 2 == 0
    with wave.open("reply.wav", "wb") as target:
        target.setparams((1, 2, 24000, 0, "NONE", ""))
        target.writeframes(pcm)
PY
```

For CPU regression tests in a development install with `pytest`, `pytest-mock`,
`websockets` and `aiortc`:

```bash
python -m pytest -q -m cpu \
  tests/model_executor/models/test_sherry_omni.py \
  tests/model_executor/models/qwen3_tts/test_qwen3_tts_prompt_text_batch.py \
  tests/entrypoints/openai_api/test_sherry_voice.py
```
