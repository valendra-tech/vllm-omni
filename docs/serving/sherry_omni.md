# SherryOmni S320 (experimental)

SherryOmni uses the native Qwen4Exp language model with a FastConformer
encoder and a two-frame projection. The speech stages use Qwen3-Omni
Talker and Code2Wav. The two tokenizers are different: the language model
sees audio pad 248076, while speech consumes retokenized visible text.
Text-only requests should bypass synthesis.

## Local validation

Use a vLLM build with Qwen4Exp and Engram host offload, and Transformers
with both `qwen4_exp` and `cohere_asr_v2` (tested imports: 5.27.1).
The validation profile targets a single 96 GB GPU, BF16, two requests
and 32,768 positions. These are configuration settings, not measured
capacity or throughput.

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

Run the local startup check:

```bash
HF_HUB_OFFLINE=1 vllm serve "$SNAPSHOT" --omni --host 127.0.0.1
```

Before using a build, check `/health` and submit both text and audio inputs
to `/v1/chat/completions`. Check streaming against the complete response,
including an interrupted request alongside an uninterrupted one. The
template accepts `reasoning_effort` values `off`, `low`, `high`, `xhigh`.
Do not treat passing processor tests as evidence of end-to-end inference.
