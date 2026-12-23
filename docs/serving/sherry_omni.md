# SherryOmni S320 (experimental)

SherryOmni uses the native Qwen4Exp language model with a FastConformer
encoder and a two-frame projection. The speech stages use Qwen3-Omni
Talker and Code2Wav. The two tokenizers are different: the language model
sees audio pad 248076, while speech consumes retokenized visible text.
Text-only requests should bypass synthesis.

## Local validation

Use a vLLM build with Qwen4Exp and Engram host offload and the normal
CUDA dependencies (Transformers 5.22.0). The native PyTorch S320 encoder
and log-mel frontend require neither an ASR decoder nor another model
download. The separate Transformers integration is not a serving dependency.
The validation profile targets a single 96 GB GPU, BF16, two requests
and 32,768 positions. These are configuration settings, not measured
capacity or throughput.
Plan for at least 38.2 GiB of host memory for PLE alone, plus runtime
overhead. Input clips must be mono at 16 kHz, 20 ms to 30 seconds.
The Talker has a separate 8192-position budget. By default it keeps at
most 4082 user tokens, reserving 14 control positions and 4096 codec steps.
The Thinker's prompt and cache remain independent of this speech-only limit.

Prepare a new local directory from immutable checkpoint inputs. The
destination parent must share a filesystem with the language shards.
The packer reuses those files by hard link. Never update their contents
in place. The source backbone must have a `thinker/` directory with a
tokenizer and a Safetensors index.

```bash
python -m vllm_omni.model_executor.models.sherry_omni.pack \
  --backbone "$BACKBONE" --cohere "$COHERE" --alignment "$ALIGNMENT" \
  --projector "$PROJECTOR" --omni "$OMNI" --profiles "$PROFILES" \
  --output "$SNAPSHOT"
```

The packer selects encoder, adapter, projector, speech embedding, Talker
and codec tensors. It excludes the ASR decoder and the original Omni
language model. The six speaker rows are Dave (default), Alba, Bruno,
Clara, Mateo and Piper. `--staging-links` is for temporary cross-device
tests only; the resulting directory depends on the original shards.

To export an existing staging directory to a **different** filesystem
without duplicating it on the source disk, stream the manifest inventory
to an empty directory on the destination. Allow at least 115 GiB there.
Run the following from the source checkout, using Bash:

```bash
set -eo pipefail
mkdir "$DESTINATION"
python vllm_omni/model_executor/models/sherry_omni/export.py "$SNAPSHOT" |
    tar -xf - -C "$DESTINATION"
test -f "$DESTINATION/checksums.json"
SNAPSHOT="$DESTINATION"
```

The stream contains ordinary files, including the resolved backbone shards.
The exporter verifies each file and emits an updated manifest last. Discard
incomplete output if either process fails. Never serve from a partial export.

Run the local startup check:

```bash
HF_HUB_OFFLINE=1 vllm serve "$SNAPSHOT" --omni --host 127.0.0.1
```

Before using a build, check `/health` and submit both text and audio inputs
to `/v1/chat/completions`. Check streaming against the complete response,
including an interrupted request alongside an uninterrupted one. The
template accepts `reasoning_effort` values `off`, `low`, `high`, `xhigh`.
For the OpenAI API omit the field or use `none` for `off`. With reasoning
enabled, the default parser separates `reasoning` from `content`; set
`include_reasoning: false` to omit the former. A request cut short before
the end of reasoning should finish without audio.
Do not treat passing processor tests as evidence of end-to-end inference.
