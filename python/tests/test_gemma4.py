"""Gemma 4 on a tiny random model: spec, packing, the compiled graphs run by the interpreter (all four attention kinds, per-layer embeddings, KV sharing, softcap) vs the numpy reference."""
import json

import numpy as np
import pytest

from m2w import compile as C
from m2w.frontends.hf_llm import arch, pack_gemma4
from m2w.frontends.hf_llm.builders import decoder as D
from m2w.frontends.hf_llm.builders import gemma4 as G
from m2w.frontends.hf_llm.safetensors_io import TensorStore
from m2w.reference.gemma4_package import Gemma4PackageReader
from m2w.reference.gemma4_ref import Gemma4Reference
from m2w.reference.gemma4_runner import Gemma4Runner
from m2w.verify import verify_package

from tiny_gemma4 import CONFIG, TEXT, write_tiny_gemma4


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp("tiny_gemma4")
    write_tiny_gemma4(root / "hf", dtype="F32")
    spec = arch.spec_from_config(CONFIG)
    manifest = pack_gemma4.pack_model(spec, TensorStore.open(root / "hf"), root / "pkg" / "weights", workers=2)
    reader = Gemma4PackageReader(spec, root / "pkg" / "weights")
    return spec, manifest, root, Gemma4Reference(TEXT, reader.read)


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_spec_of_the_real_e4b_config():
    from pathlib import Path

    fixtures = Path(__file__).parent / "fixtures"
    spec = arch.spec_from_config(json.loads((fixtures / "gemma4_e4b_config.json").read_text()), json.loads((fixtures / "gemma4_e4b_generation_config.json").read_text()))
    assert spec.builder == "gemma4" and spec.num_layers == 42 and spec.ple_dim == 256 and spec.logit_softcap == 30.0 and spec.eos_token_ids == [1, 106, 50]
    assert spec.layer_dims == {"full_attention": {"head_dim": 512, "num_heads": 8, "num_kv_heads": 2}} and spec.decoder_dims("sliding_attention").head_dim == 256
    assert spec.kv_producer[:24] == [-1] * 24 and set(spec.kv_producer[24:]) == {22, 23}
    assert [spec.layer_kind(i) for i in (22, 23, 24, 29)] == ["sliding_attention_own", "full_attention_own", "sliding_attention_shared", "full_attention_shared"]
    assert spec.rope["full_attention"] == {"type": "proportional", "theta": 1000000.0, "partial_rotary_factor": 0.25} and spec.rope["sliding_attention"]["theta"] == 10000.0


def test_moe_and_unsupported_options_are_refused():
    for key, value in (("enable_moe_block", True), ("attention_k_eq_v", True), ("hidden_activation", "silu")):
        config = json.loads(json.dumps(CONFIG))
        config["text_config"][key] = value
        with pytest.raises(arch.UnsupportedModel):
            arch.spec_from_config(config)


def test_the_shards_have_what_the_graphs_bind(tiny):
    spec, manifest, _, _ = tiny
    layers = {f["layer"]: f for f in manifest["files"] if f["role"] == "layer"}
    for i in range(spec.num_layers):
        kind = spec.layer_kind(i)
        names = {t["name"] for t in layers[i]["tensors"]}
        assert names == {n for n, _, _ in G.attention_weight_specs(spec, kind) + G.feed_forward_weight_specs(spec)}, i
        assert ("key_norm_gamma" in names) == (not G.kind_shared(kind))   # a layer that shares K / V has no k / v projection
    assert {f["role"] for f in manifest["files"]} == {"layer", "final_norm", "head_extra", "embedding", "ple_table"}
    ple = next(f for f in manifest["files"] if f["role"] == "ple_table")
    assert [t["dtype"] for t in ple["tensors"]] == ["int8", "float16"] and ple["tensors"][0]["shape"] == [300, 6 * 128]


def test_graph_interfaces(tiny):
    spec, _, _, _ = tiny
    opt = D.GraphOptions(staging_rows=4)
    P = 63
    for kind in G.KINDS:
        d = spec.decoder_dims(G.kind_type(kind))
        decode = G.build_block_graph(spec, opt, kind, seq=1, past_len=P)
        assert decode.inputs["past_key"].shape == (1, 2, P, d.head_dim) and decode.inputs["rope_cos"].shape == (1, 1, 1, d.head_dim)
        assert ("updated_key" in decode.outputs) == (not G.kind_shared(kind))
        prefill = G.build_block_graph(spec, opt, kind, seq=8, past_len=P)
        assert prefill.inputs["attention_mask"].shape == (1, 1, 8, P if G.kind_shared(kind) else P + 8)   # a shared layer reads the updated cache: mask columns = cache rows
        assert ("staging_key" in decode.inputs) and ("staging_key" not in prefill.inputs)
    head = G.build_head_graph(spec, opt, seq=8, past_len=P)
    assert [n for n in head.outputs if n.startswith("ple_")] == [f"ple_{i}" for i in range(6)] and head.inputs["ple_token"].shape == (1, 8, 6 * 128)
    lm = G.build_lm_head_graph(spec, opt)
    assert lm.values[lm.outputs["logits"]].shape == (1, 1, spec.vocab_padded)


@pytest.mark.parametrize("compute_type", ["float32", "float16"])
@pytest.mark.parametrize("chunks", [(8,), (4, 8)])
def test_compiled_graphs_match_the_numpy_reference_in_prefill_and_decode(tiny, chunks, compute_type):
    """Prefill (one / several chunk sizes, left-padded last chunk, sliding window crossed) and decode steps across flushes of the staging buffer: logits = the reference on the dequantized weights."""
    spec, _, root, ref = tiny
    tokens = [int(t) for t in np.random.default_rng(1).integers(3, spec.vocab, 27)]
    runner = Gemma4Runner(spec, root / "pkg" / "weights", max_length=64, chunk_sizes=chunks, opt=D.GraphOptions(staging_rows=4, compute_type=compute_type), prefill_fixed_tokens=2)
    tolerance = 0.9999 if compute_type == "float32" else 0.999
    got = runner.prefill(tokens[:21])
    assert cosine(got, ref.logits(tokens[:21])[0][: spec.vocab]) > tolerance, (chunks, runner.plan(21))
    for i in range(21, 27):   # six steps: the 4-row staging buffer is flushed once; layers 4 and 5 read the caches of layers 2 and 3
        got = runner.step(tokens[i])
        assert cosine(got, ref.logits(tokens[: i + 1])[0][: spec.vocab]) > tolerance, i


def test_compile_a_gemma4_model_into_a_package_and_verify_it(tmp_path, capsys):
    write_tiny_gemma4(tmp_path / "hf", dtype="BF16")
    out = C.compile_model(str(tmp_path / "hf"), tmp_path / "pkg", max_lengths=(64,), chunks=(8, 16), staging_rows=(4,), compute_types=("float32", "float16"), workers=2, progress=lambda m: None)
    index = json.loads((out / "m2w.json").read_text())
    plan = json.loads((out / "plan.json").read_text())
    assert plan["architecture_kind"] == "gemma4" and [v["id"] for v in plan["variants"]] == ["staged-r4-float32", "staged-r4-float16"]
    assert "tanh" in index["requires"]["webnn"]["ops"]
    table = plan["graphs"]["staged-r4-float32"]
    assert set(table["decode"]["64"]["blocks"]) == {"sliding_attention_own", "full_attention_own", "sliding_attention_shared", "full_attention_shared"}
    assert set(table["decode"]["64"]["flush"]) == {"sliding_attention", "full_attention"} and set(table["prefill"]["64"]) == {"8", "16"}
    assert plan["chain"]["kinds"][4:] == ["full_attention_shared", "sliding_attention_shared"]
    with pytest.raises(ValueError, match="staged KV protocol only"):   # the window cache is staged only (the other styles: tests/test_kv_styles.py)
        C.compile_model(str(tmp_path / "hf"), tmp_path / "pkg2", kv_styles=("onehot",), sliding_cache="window", workers=2, progress=lambda m: None)
    ids = [int(t) for t in np.random.default_rng(0).integers(3, 300, 19)]
    assert verify_package(out, str(tmp_path / "hf"), prompt="", steps=4, token_ids=ids, variants=["staged-r4-float32"], chunks=[8, 16], skip_float_reference=True) == 0
    assert "RESULT: pipeline OK" in capsys.readouterr().out


def test_lm_head_is_split_into_row_blocks_when_one_tensor_would_exceed_the_webnn_limit(tiny, monkeypatch):
    """The dequantized lm_head matrix of the real vocabulary in float32 is 2.7 GB (limit 2 GiB per WebNN tensor): row blocks, bound as contiguous views of the table, same logits."""
    from pathlib import Path

    fixtures = Path(__file__).parent / "fixtures"
    real = arch.spec_from_config(json.loads((fixtures / "gemma4_e4b_config.json").read_text()), json.loads((fixtures / "gemma4_e4b_generation_config.json").read_text()))
    assert G.lm_head_parts(real, D.GraphOptions(compute_type="float32")) == 4 and G.lm_head_parts(real, D.GraphOptions(compute_type="float16")) == 2
    spec, _, root, _ = tiny
    tokens = [int(t) for t in np.random.default_rng(2).integers(3, spec.vocab, 11)]
    whole = Gemma4Runner(spec, root / "pkg" / "weights", max_length=64, chunk_sizes=(8,), staging_rows=4)
    assert G.lm_head_parts(spec, whole.opt) == 1
    expected = whole.prefill(tokens)
    monkeypatch.setattr(G, "WEBNN_TENSOR_LIMIT", 131072)   # 3 blocks of 128 rows for the tiny vocabulary of 384
    split = Gemma4Runner(spec, root / "pkg" / "weights", max_length=64, chunk_sizes=(8,), staging_rows=4)
    assert G.lm_head_parts(spec, split.opt) == 3 and sorted(c.external for c in split.g["lm_head"].constants.values() if c.external) == [f"lm_head_{k}_{i}" for k in ("scale", "weight") for i in range(3)]
    np.testing.assert_allclose(split.prefill(tokens), expected, atol=1e-3)


# ---------------------------------------------------------------------------------------------------------------------
# decode block groups
# ---------------------------------------------------------------------------------------------------------------------
def test_block_group_schedule_layout_and_keys(tiny):
    """The tiny model: blocks 0..4 are the attention halves of layers 1..5 = sliding own, full own, sliding own, full shared (reads layer 2), sliding shared (reads layer 3)."""
    spec, _, _, _ = tiny
    assert G.block_group_key(G.block_group_layout(spec, 0, 5)) == "so-fo-so-fs-ss"
    assert G.block_group_schedule(spec, 2) == [(0, 2), (2, 2), (4, 1)] and G.block_group_schedule(spec, 5) == [(0, 5)] and G.block_group_schedule(spec, 3) == [(0, 3), (3, 2)]
    owners = lambda first, n: [item["owner"] for item in G.block_group_layout(spec, first, n)]   # noqa: E731
    assert owners(0, 5) == [0, 1, 2, 1, 2]   # layer 4 reads layer 2 = block 1, layer 5 reads layer 3 = block 2: both producers are inside the group
    assert owners(2, 2) == [0, 1] and owners(4, 1) == [0]   # blocks 2, 3: layer 4 reads layer 2, which an earlier group wrote: its first reader declares the cache inputs
    assert owners(3, 2) == [0, 1]            # both producers are outside: the first reader of each declares the cache inputs


def test_block_group_graph_interface(tiny):
    spec, _, _, _ = tiny
    opt, P, R = D.GraphOptions(staging_rows=4), 63, 4
    g = G.build_block_group_graph(spec, opt, G.block_group_layout(spec, 0, 5), seq=1, past_len=P, name="g")
    names = list(g.inputs)
    # controls once per layer TYPE, never per block
    assert sorted(n for n in names if n.endswith(("rope_cos", "rope_sin", "attention_mask"))) == sorted(f"{t}_{c}" for t in ("sliding_attention", "full_attention") for c in ("rope_cos", "rope_sin", "attention_mask"))
    assert g.inputs["full_attention_attention_mask"].shape == (1, 1, 1, P + R) and g.inputs["full_attention_rope_cos"].shape == (1, 1, 1, 64)
    assert [n for n in names if n.endswith("past_key")] == ["b0_past_key", "b1_past_key", "b2_past_key"]   # blocks 3 and 4 read the caches of blocks 1 and 2
    assert [n for n in names if n.endswith("staging_key")] == ["b0_staging_key", "b1_staging_key", "b2_staging_key"]
    assert [n for n in names if n.endswith("per_layer_input")] == [f"b{j}_per_layer_input" for j in range(5)]
    assert g.inputs["b1_past_key"].shape == (1, 2, P, 64) and g.inputs["b0_past_key"].shape == (1, 2, P, 32)
    assert "b3_qkv_projection_weight" not in g.inputs and "b3_query_projection_weight" in g.inputs and "b3_gate_up_projection_weight" in g.inputs
    assert list(g.outputs) == ["b0_updated_key", "b0_updated_value", "b1_updated_key", "b1_updated_value", "b2_updated_key", "b2_updated_value", "next_residual", "next_attention_output"]
    # a group of the two shared blocks: both producers are outside, the first reader of each declares the caches
    g2 = G.build_block_group_graph(spec, opt, G.block_group_layout(spec, 3, 2), seq=1, past_len=P)
    assert [n for n in g2.inputs if n.endswith("past_key")] == ["b0_past_key", "b1_past_key"] and list(g2.outputs) == ["next_residual", "next_attention_output"]
    with pytest.raises(ValueError, match="decode only"):
        G.build_block_group_graph(spec, opt, G.block_group_layout(spec, 0, 2), seq=8, past_len=P)


@pytest.mark.parametrize("compute_type", ["float32", "float16"])
def test_grouped_decode_is_the_ungrouped_decode(tiny, compute_type):
    """Several group sizes: groups that hold the producers of the shared layers (G = 4, 5), groups that read caches written by earlier groups (G = 2, 3); the staging buffer is flushed on the way."""
    spec, _, root, _ = tiny
    tokens = [int(t) for t in np.random.default_rng(3).integers(3, spec.vocab, 30)]
    opt = D.GraphOptions(staging_rows=4, compute_type=compute_type)
    plain = Gemma4Runner(spec, root / "pkg" / "weights", max_length=64, chunk_sizes=(8,), opt=opt)
    expected = [plain.prefill(tokens[:21])] + [plain.step(t) for t in tokens[21:30]]
    for count in (2, 3, 4, 5):
        grouped = Gemma4Runner(spec, root / "pkg" / "weights", max_length=64, chunk_sizes=(8,), opt=opt, blocks_per_graph=count)
        assert len(grouped.g["decode"]["groups"]) == -(-5 // count)
        got = [grouped.prefill(tokens[:21])] + [grouped.step(t) for t in tokens[21:30]]
        for i, (a, b) in enumerate(zip(got, expected)):
            assert int(np.argmax(a)) == int(np.argmax(b)), (count, i)
            np.testing.assert_allclose(a, b, atol=2e-3 if compute_type == "float32" else 2e-2, err_msg=f"group {count}, step {i}")
        for layer in grouped.k:   # the same caches, so the staging protocol is right and not only the logits
            np.testing.assert_allclose(grouped.k[layer].astype(np.float32), plain.k[layer].astype(np.float32), atol=1e-2)
            np.testing.assert_allclose(grouped.sk[layer].astype(np.float32), plain.sk[layer].astype(np.float32), atol=1e-2)


def test_compile_with_block_groups_writes_the_schedule_and_the_compiled_groups_run(tmp_path, capsys):
    write_tiny_gemma4(tmp_path / "hf", dtype="BF16")
    out = C.compile_model(str(tmp_path / "hf"), tmp_path / "pkg", max_lengths=(64,), chunks=(8,), staging_rows=(4,), blocks_per_graph=(1, 2, 4), workers=2, progress=lambda m: None)
    plan = json.loads((out / "plan.json").read_text())
    assert plan["blocks_per_graph"] == [1, 2, 4] and plan["prefill_blocks_per_graph"] == [1] and plan["chain"]["block_groups"]["kind_codes"]["so"] == "sliding_attention_own"
    groups = plan["graphs"]["staged-r4-float32"]["decode"]["64"]["block_groups"]
    assert set(groups) == {"2", "4"}
    assert [(e["first_block"], e["blocks"], e["key"]) for e in groups["2"]] == [(0, 2, "so-fo"), (2, 2, "so-fs"), (4, 1, "ss")]
    assert [(e["first_block"], e["blocks"], e["key"]) for e in groups["4"]] == [(0, 4, "so-fo-so-fs"), (4, 1, "ss")]
    assert groups["2"][2]["graph"] == "graphs/staged-r4-float32/decode_group_ss_L64.json" and (out / groups["4"][0]["graph"]).exists()
    # prefill grouping is refused, before anything is quantized
    with pytest.raises(ValueError, match="decode only"):
        C.compile_model(str(tmp_path / "hf"), tmp_path / "pkg2", prefill_blocks_per_graph=(1, 2), workers=2, progress=lambda m: None)
    ids = [int(t) for t in np.random.default_rng(0).integers(3, 300, 19)]
    for count in (2, 4):
        assert verify_package(out, str(tmp_path / "hf"), prompt="", steps=6, token_ids=ids, chunks=[8], skip_float_reference=True, decode_group=count) == 0
    assert "RESULT: pipeline OK" in capsys.readouterr().out
    with pytest.raises(ValueError, match="no decode block groups of 3"):
        Gemma4Runner.from_package(out, arch.ModelSpec.from_dict(json.loads((out / "model.json").read_text())), decode_group=3)
    # m2w rebuild-graphs adds / drops groups without touching the weights
    C.rebuild_graphs(out, staging_rows=(4,), blocks_per_graph=(1, 3), progress=lambda m: None)
    rebuilt = json.loads((out / "plan.json").read_text())
    assert rebuilt["blocks_per_graph"] == [1, 3] and set(rebuilt["graphs"]["staged-r4-float32"]["decode"]["64"]["block_groups"]) == {"3"}
    assert [e["key"] for e in rebuilt["graphs"]["staged-r4-float32"]["decode"]["64"]["block_groups"]["3"]] == ["so-fo-so", "fs-ss"]
    assert not (out / "graphs" / "staged-r4-float32" / "decode_group_so-fo_L64.json").exists()
    C.rebuild_graphs(out, staging_rows=(4,), blocks_per_graph=(1,), progress=lambda m: None)   # --blocks-per-graph 1 drops the groups (not given: the package keeps its groups)
    assert "block_groups" not in json.loads((out / "plan.json").read_text())["graphs"]["staged-r4-float32"]["decode"]["64"]
