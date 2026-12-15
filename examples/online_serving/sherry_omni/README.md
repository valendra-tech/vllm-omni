# SherryOmni

Experimental single-session voice server. Qwen3-ASR audio features enter a
trained temporal CTC adapter. Soft character distributions select mixtures
of Qwen4 input embeddings; no ASR transcript string enters the decoder.
Qwen4-35B-A3B runs through llama.cpp. Final text drives Qwen3-TTS CustomVoice.
This is an interruptible turn-based application, not a native duplex model
or a `vllm serve` plugin.

## Prepare the deployment

Use an isolated Python 3.12 environment with CUDA PyTorch 2.8, Transformers
4.57.3, qwen-tts 0.1.1, safetensors, NumPy, FastAPI, uvicorn, websockets
and aiortc. Run from the repository root. Set `ROOT` to an absolute path
containing trusted local model files. The model bundle is required separately:

- `audio.json` and `tower.safetensors`: Qwen3-ASR-1.7B audio encoder config
  and matching weights without the `thinker.audio_tower.` prefix.
- `tts/`: Qwen3-TTS-12Hz-0.6B-CustomVoice including its speech tokenizer.
- `Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf` and second shard.
- `llama/llama-b13335/`: CUDA shared libraries, including GPU backends.
  Point `HEADERS` to the matching llama.cpp and ggml headers.
- `adapter.pt`: trusted TorchScript accepting float32 `[frames,2048]` on
  CUDA and returning `[nonblank_runs,2048]` Qwen4 input vectors. Use an
  English/Spanish checkpoint for both languages. Weights are not included.

To produce the adapter from an existing training provider, `export.py`
expects an importable module exposing `load_adapter(checkpoint)` and
`embedding_rows(alphabet)` in matching CTC order, excluding blank. Its
network takes a batch and lengths and returns logits with blank at index
zero. Export on the serving GPU with the provider's tokenizer available:

```bash
python examples/online_serving/sherry_omni/export.py \
  --provider bridge --checkpoint "$ROOT/bilingual-bridge.safetensors" \
  --table "$ROOT/q4-table.bin" --output "$ROOT/adapter.pt"
```

The table is row-major BF16 with width 2048. Build and launch:

```bash
LIB="$ROOT/llama/llama-b13335"
export LD_LIBRARY_PATH="$LIB:${LD_LIBRARY_PATH:-}"
g++ -O3 -std=c++17 -fPIC -shared -I"$HEADERS" \
  vllm_omni/entrypoints/sherry_omni/decoder.cpp \
  -L"$LIB" -lllama -lggml -o "$ROOT/sherry.so"
PYTHONPATH="$PWD/vllm_omni/entrypoints" python -m sherry_omni.server \
  --root "$ROOT" --adapter "$ROOT/adapter.pt" \
  --client examples/online_serving/sherry_omni/index.html
```

Open `http://127.0.0.1:17861`. Use WebSocket for SSH forwarding. WebRTC
uses an ordered `sherry` data channel with host candidates only; the
signaling WebSocket must remain connected. Bind only to trusted loopback:
there is no authentication. Only one connection owns the decoder at a time.
Use `--eager` to disable the fixed greedy CUDA codebook graph; this changes
residual sampling and may generate slower than playback.

With the browser disconnected, run `python examples/online_serving/sherry_omni/measure.py
first.wav second.wav` using short 16 kHz mono PCM16 Spanish recordings.
It reports client receipt, not speaker playback, for each turn.

## Timing and protocol

`/sherry?language=es&thinking=off&transport=ws` accepts mono little-endian
PCM16 at 16 kHz, preferably 20 ms per binary message. Send silence between
turns. Receive binary 24 kHz mono PCM16 and JSON `{type,value}` events:
`clear`, `text`, `first_pcm_ms`, `done`, `error`. Flush queued playback on
`clear`. Send the string `cancel` to interrupt. With `transport=rtc`,
exchange an SDP offer and answer over the socket, then use the data channel
for the same protocol and send `ping` on the socket every 30 seconds.

The energy gate uses 60 ms attack and 320 ms silence, with a 30 s turn cap.
The encoder recomputes previews, caching the last matching prefix. Generation
starts at commit. The server timer starts when the worker picks up a turn,
excluding endpoint detection, queueing, network and playback. Measure from
last voiced input to first played sample separately. Use headphones to
avoid echo interruptions. Residual codes stream within each phrase; the
waveform decoder reprocesses prefixes, so long responses cost more.

Select `en` or `es`. Thinking can be `off`, `low`, `high`, or `auto`
(`low` above 90 acoustic vectors, otherwise `off`). Reasoning is withheld
from the client and voice. The KV cache resets on disconnect, context
rollover, effort changes and aborted generation. An interruption after
generation may leave the full reply in history even if playback was cut.
