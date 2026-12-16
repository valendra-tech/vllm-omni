# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_snapshot_config_requires_the_complete_qwen4_backbone(tmp_path):
    import json

    from vllm_omni.model_executor.models.sherry_omni.configuration_sherry_omni import SherryOmniConfig

    data = {
        "model_type": "sherry_omni",
        "architectures": ["SherryOmniForConditionalGeneration"],
        "tts_model_type": "custom_voice",
        "talker_config": {"spk_id": {"ryan": 1}, "codec_eos_token_id": 2150},
        "acoustic_config": {"output_dim": 2048},
        "thinker_config": {
            "model_type": "qwen4_moe_text",
            "num_hidden_layers": 40,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "hidden_size": 2048,
            "ple_layer_ids": [2],
            "split_ngram_parts": 128,
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(data))
    config = SherryOmniConfig.from_pretrained(tmp_path)
    config.validate_checkpoint()
    assert config.model_type == "sherry_omni"
    assert config.get_text_config() is config.talker_config
    config.thinker_config.pop("ple_layer_ids")
    with pytest.raises(ValueError, match="complete"):
        config.validate_checkpoint()


def test_tiny_qwen4_merged_decode_matches_greedy_and_resets(tmp_path, monkeypatch):
    """Exercise the actual hybrid cache, n-gram lookup and acoustic injection on CPU."""
    import json
    from types import SimpleNamespace

    from accelerate import init_empty_weights
    from safetensors.torch import save_file
    from tokenizers import Tokenizer
    from tokenizers.models import BPE

    from vllm_omni.model_executor.models.sherry_omni import thinker
    from vllm_omni.model_executor.models.sherry_omni.checkpoint import load_backbone

    torch.manual_seed(136)
    config_cls, model_cls = thinker.backbone_classes()
    config = config_cls(
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        ple_layer_ids=[1],
        hidden_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        hc_lowrank=8,
        ngram_vocab_size_base=64,
        ple_embed_dim=64,
        heads_per_ngram=2,
        split_ngram_parts=2,
        indexer_head_dim=16,
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        output_gate_type="sigmoid",
        make_ngram_vocab_size_divisible_by=512,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [1, 1, 2],
        },
        vocab_size=64,
        eos_token_id=63,
        bos_token_id=63,
    )
    config._attn_implementation = "eager"
    reference = model_cls(config).bfloat16().eval()
    weights = reference.state_dict()
    key = next(k for k in weights if k.endswith("ngram_embedding.weight"))
    for i, piece in enumerate(weights.pop(key).chunk(2)):
        weights[key.removesuffix("weight") + f"shard_{i}.weight"] = piece.clone()
    save_file(weights, tmp_path / "test.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(weights, "test.safetensors")})
    )
    with init_empty_weights():
        model = model_cls(config)
    load_backbone(model, tmp_path, torch.device("cpu"), 2)
    monkeypatch.setattr(thinker, "PAD", 9)
    monkeypatch.setattr(thinker, "ANSWER", 6)
    prompt = torch.tensor([[2, 9, 9, 3]])
    frames = torch.randn(2, 64) * 0.0115
    with torch.inference_mode(), thinker.acoustic_prefill(reference.get_input_embeddings(), prompt, 9, frames):
        expected = reference.generate(
            input_ids=prompt,
            attention_mask=torch.ones_like(prompt),
            max_new_tokens=6,
            min_new_tokens=6,
            do_sample=False,
            use_cache=True,
            pad_token_id=63,
        )
    vocab = BPE({chr(65 + i): i for i in range(64)}, [])
    brain = thinker.Thinker.__new__(thinker.Thinker)
    brain.model = model
    brain.processor = SimpleNamespace(
        prepare=lambda *_: (prompt, frames, frames), tokenizer=Tokenizer(vocab), vocab=vocab
    )
    brain.active = brain.history = None
    assert brain.step("old", b"xx", "es", False)["pending"]
    assert brain.step("new", b"xx", "en", False)["pending"]
    with pytest.raises(ValueError, match="Stale"):
        brain.step("old", b"", "es", False)
    result = brain.step("new", b"", "en", False)
    assert [row[0] for row in result["rows"]] == expected[0, 4:].tolist()
    assert brain.active is None


def test_merged_shards_restore_numeric_ngram_order_and_fail_closed(tmp_path):
    import json

    from safetensors.torch import save_file

    from vllm_omni.model_executor.models.sherry_omni.checkpoint import load_backbone

    model = torch.nn.Module()
    model.ngram_embedding = torch.nn.Embedding(11, 2, device="meta", dtype=torch.bfloat16)
    model.proj = torch.nn.Linear(2, 2, bias=False, device="meta", dtype=torch.bfloat16)
    rows = torch.arange(22).reshape(11, 2).bfloat16()
    weights = {f"ngram_embedding.shard_{i}.weight": rows[i : i + 1].clone() for i in reversed(range(11))}
    weights["proj.weight"] = torch.eye(2).bfloat16()
    save_file(weights, tmp_path / "weights.safetensors")
    index = tmp_path / "model.safetensors.index.json"
    mapping = dict.fromkeys(weights, "weights.safetensors")
    index.write_text(json.dumps({"weight_map": mapping}))
    load_backbone(model, tmp_path, torch.device("cpu"), 11)
    torch.testing.assert_close(model.ngram_embedding.weight, rows)
    torch.testing.assert_close(model.proj(rows), rows)
    del mapping["ngram_embedding.shard_3.weight"]
    index.write_text(json.dumps({"weight_map": mapping}))
    with pytest.raises(ValueError, match="missing|mismatch"):
        load_backbone(model, tmp_path, torch.device("cpu"), 11)
    mapping["proj.lora_A.weight"] = "../adapter.safetensors"
    index.write_text(json.dumps({"weight_map": mapping}))
    with pytest.raises(ValueError):
        load_backbone(model, tmp_path, torch.device("cpu"), 11)


def test_audio_keeps_ids_and_does_not_leak_into_decode_or_other_turns():
    from vllm_omni.model_executor.models.sherry_omni.thinker import acoustic_prefill

    embed = torch.nn.Embedding(10, 4)
    prompt = torch.tensor([[1, 9, 9, 3, 9, 5]])
    before = embed(prompt)
    frames = torch.arange(12.0).reshape(3, 4)
    with acoustic_prefill(embed, prompt, 9, frames):
        result = embed(prompt)
        assert torch.equal(result[0, [1, 2, 4]], frames)
        assert torch.equal(result[0, [0, 3, 5]], before[0, [0, 3, 5]])
        assert torch.equal(embed(prompt[:, :1]), before[:, :1])
    assert prompt.tolist() == [[1, 9, 9, 3, 9, 5]]
    assert torch.equal(embed(prompt), before)
    with pytest.raises(ValueError, match="placeholder"), acoustic_prefill(embed, prompt, 9, frames[:2]):
        embed(prompt)
    with pytest.raises(RuntimeError, match="prefill"), acoustic_prefill(embed, prompt, 9, frames):
        pass
    assert torch.equal(embed(prompt), before)


def test_cross_vocab_split_and_posterior():
    from tokenizers.models import BPE

    from vllm_omni.model_executor.models.sherry_omni.thinker import soft_rows

    vocab = BPE({"a": 0, "b": 1, "c": 2}, [])
    rows = soft_rows(vocab, "ab", "ca", 1.0)
    assert [r[:2] for r in rows] == [[0, 2], [1, 0]]
    assert 0 < rows[0][2] <= 0.1
    assert soft_rows(vocab, "ab", "c", 1.0) == [[0, 0, 0.0], [1, 1, 0.0]]
    assert soft_rows(vocab, "a", None, 1.0) == [[0, 0, 0.0]]


def test_soft_conditioning_mixes_before_projection_and_checks_alignment():
    from vllm_omni.model_executor.models.qwen3_tts.soft_tokens import mix_embeddings

    table = torch.nn.Embedding.from_pretrained(torch.eye(3))
    result = mix_embeddings(table, [[0, 2, 0.1], [1, 0, 0.0]], 2)
    torch.testing.assert_close(result, torch.tensor([[[0.9, 0, 0.1], [0, 1, 0]]]))
    for bad in ([], [[0, -1, 0.1]], [[0, 3, 0.1]], [[0, 1, float("nan")]], [[0, 0, 1.1]]):
        with pytest.raises(ValueError):
            mix_embeddings(table, bad, 1)
