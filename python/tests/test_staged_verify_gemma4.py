"""The staged VERIFY graphs of Gemma 4 (GraphOptions.staged_verify, tools/spec_verify_bench_graphs_gemma4.py; a spike: the compiler does not write them into packages): C rows through one block / HEAD in one
dispatch (main cache read-only, rows into the staging buffer, causal mask inside it) give the same outputs as C sequential staged decode steps, for the four attention kinds (a layer that shares K / V
reads the producer's main cache AND its staging buffer after the producer's update). The tail for all rows and the lm_head of C rows equal the one-row graphs row by row. The default graphs
(decode, prefill) are not changed by any of it."""
import json
from pathlib import Path

import numpy as np
import pytest

from m2w.frontends.hf_llm import arch
from m2w.frontends.hf_llm.builders import decoder as D
from m2w.frontends.hf_llm.builders import gemma4 as G
from m2w.ir import serialize
from m2w.ir.interpreter import run

GOLDEN = Path(__file__).resolve().parents[2] / "tests" / "golden" / "tiny-gemma4-package"
NEG = np.float16(-30000)
P = 63


@pytest.fixture(scope="module")
def spec():
    return arch.ModelSpec.from_dict(json.loads((GOLDEN / "model.json").read_text()))


def staged(R: int, **changes):
    return D.GraphOptions(kv_style="staged", compute_type="float32", staging_rows=R, **changes)


def cosine(a, b):
    a, b = np.asarray(a, np.float32).ravel(), np.asarray(b, np.float32).ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def random_weights(graph, rng):
    out = {}
    for name, s in graph.inputs.items():
        if s.role != "weight":
            continue
        if s.dtype == "int4":
            out[name] = rng.integers(-7, 8, s.shape).astype(np.int8)
        elif name.endswith("_gamma") or name == "layer_scalar":
            out[name] = (rng.random(s.shape) * 0.4 + 0.8).astype(np.float16)
        else:
            out[name] = (rng.random(s.shape) * 0.02 + 0.005).astype(np.float16)
    return out


def rope(rng, rows, head_dim):
    angle = rng.random((rows, head_dim // 2)) * 6
    return (np.concatenate([np.cos(angle)] * 2, 1).astype(np.float16)[None, None], np.concatenate([np.sin(angle)] * 2, 1).astype(np.float16)[None, None])


def controls(graph, rows, first, R, cos, sin):
    """rope rows, mask [n, P + R] (the whole main cache + the staging rows 0 .. first + i) and the staging selectors for the staging rows first .. first + n - 1 (only what the graph declares)."""
    n = len(rows)
    f = {"rope_cos": cos[:, :, rows], "rope_sin": sin[:, :, rows]}
    mask = np.full((n, P + R), NEG, np.float16)
    mask[:, :P] = 0
    selector, keep = np.zeros((R, n), np.float16), np.ones((R, 1), np.float16)
    for i in range(n):
        mask[i, P:P + first + i + 1] = 0
        selector[first + i, i] = 1
        keep[first + i] = 0
    f["attention_mask"], f["staging_row_selector"], f["staging_rows_to_keep"] = mask[None, None], selector[None, None], keep[None, None]
    return {k: v for k, v in f.items() if k in graph.inputs}


@pytest.mark.parametrize("kind", G.KINDS)
@pytest.mark.parametrize("C,filled,R", [(4, 0, 8), (4, 3, 8), (8, 5, 16), (1, 2, 8)])
def test_verify_block_rows_equal_sequential_decode_steps(spec, kind, C, filled, R):
    opt = staged(R)
    d = spec.decoder_dims(G.kind_type(kind))
    decode = G.build_block_graph(spec, opt, kind, seq=1, past_len=P, name="decode")
    verify = G.build_block_graph(spec, D.with_options(opt, staged_verify=True), kind, seq=C, past_len=P, name="verify")
    assert verify.inputs["attention_mask"].shape == (1, 1, C, P + R)   # the shared kinds too: the producer's main cache + its staging buffer
    assert verify.inputs["staging_key"].shape == (1, 2, R, d.head_dim) and ("staging_row_selector" in verify.inputs) == (not G.kind_shared(kind))
    assert set(verify.inputs) == set(decode.inputs) and list(verify.outputs) == list(decode.outputs)
    rng = np.random.default_rng(7 + C + filled)
    fixed = random_weights(decode, rng)   # weights, main cache, the staging rows that are already there: identical for both graphs
    for name in ("past_key", "past_value", "staging_key", "staging_value"):
        fixed[name] = (rng.standard_normal(decode.inputs[name].shape) * 0.2).astype(np.float16)
    residual = (rng.standard_normal((1, C, spec.hidden)) * 0.5).astype(np.float16)
    attention_output = (rng.standard_normal((1, C, spec.hidden)) * 0.5).astype(np.float16)
    ple = (rng.standard_normal((1, C, spec.ple_dim)) * 0.5).astype(np.float16)
    cos, sin = rope(rng, C, d.head_dim)

    def feeds(rows, first):
        return {**fixed, "residual": residual[:, rows], "attention_output": attention_output[:, rows], "per_layer_input": ple[:, rows], **controls(decode, rows, first, R, cos, sin)}

    want_res, want_att, staging = [], [], {"staging_key": fixed["staging_key"], "staging_value": fixed["staging_value"]}
    for i in range(C):   # sequential decode steps: each one sees the staging rows the previous ones wrote (an own layer; a shared layer reads the producer's staging buffer as it is)
        f = {**feeds([i], filled + i), **staging}
        out = run(decode, f)
        want_res.append(out["next_residual"]), want_att.append(out["next_attention_output"])
        if "updated_key" in out:
            staging = {"staging_key": out["updated_key"], "staging_value": out["updated_value"]}
    got = run(verify, {k: v for k, v in feeds(list(range(C)), filled).items() if k in verify.inputs})
    checks = [(np.concatenate(want_res, 1), "next_residual"), (np.concatenate(want_att, 1), "next_attention_output")]
    if not G.kind_shared(kind):
        checks += [(staging["staging_key"], "updated_key"), (staging["staging_value"], "updated_value")]
    for want, name in checks:
        assert cosine(want, got[name]) > 0.99999, name
        assert np.abs(want.astype(np.float32) - got[name].astype(np.float32)).max() < 5e-2 * max(1.0, float(np.abs(want).max())), name
    # the rows differ from each other (a mask that let every row see the same columns would pass a row-by-row equality only by accident)
    if C > 1:
        assert cosine(got["next_attention_output"][:, 0], got["next_attention_output"][:, C - 1]) < 0.999


@pytest.mark.parametrize("C,filled", [(4, 0), (4, 3)])
def test_verify_head_rows_equal_sequential_decode_steps(spec, C, filled):
    R, kind = 8, spec.layer_kind(0)
    opt = staged(R)
    decode = G.build_head_graph(spec, opt, seq=1, past_len=P, name="decode_head")
    verify = G.build_head_graph(spec, D.with_options(opt, staged_verify=True), seq=C, past_len=P, name="verify_head")
    assert verify.inputs["ple_token"].shape == (1, C, spec.num_layers * spec.ple_dim) and verify.outputs.keys() == decode.outputs.keys()
    rng = np.random.default_rng(3)
    fixed = random_weights(decode, rng)
    for name in ("past_key", "past_value", "staging_key", "staging_value"):
        fixed[name] = (rng.standard_normal(decode.inputs[name].shape) * 0.2).astype(np.float16)
    hidden = (rng.standard_normal((1, C, spec.hidden)) * 0.5).astype(np.float16)
    token = (rng.standard_normal((1, C, spec.num_layers * spec.ple_dim)) * 0.5).astype(np.float16)
    cos, sin = rope(rng, C, spec.decoder_dims(G.kind_type(kind)).head_dim)
    staging = {"staging_key": fixed["staging_key"], "staging_value": fixed["staging_value"]}
    want = {name: [] for name in decode.outputs if not name.startswith("updated")}
    for i in range(C):
        out = run(decode, {**fixed, **staging, "hidden_states": hidden[:, [i]], "ple_token": token[:, [i]], **controls(decode, [i], filled + i, R, cos, sin)})
        for name in want:
            want[name].append(out[name])
        staging = {"staging_key": out["updated_key"], "staging_value": out["updated_value"]}
    got = run(verify, {**fixed, "hidden_states": hidden, "ple_token": token, **controls(verify, list(range(C)), filled, R, cos, sin)})
    for name, rows in want.items():
        assert cosine(np.concatenate(rows, 1), got[name]) > 0.99999, name
    assert cosine(staging["staging_key"], got["updated_key"]) > 0.99999 and cosine(staging["staging_value"], got["updated_value"]) > 0.99999


def test_tail_with_all_rows_equals_the_one_row_tail_row_by_row(spec):
    C = 4
    opt = staged(8)
    one = G.build_tail_graph(spec, opt, seq=1)
    every = G.build_tail_graph(spec, opt, seq=C, all_rows=True)
    last = G.build_tail_graph(spec, opt, seq=C)   # the prefill form: the last row only
    assert every.values[every.outputs["final_hidden_states"]].shape == (1, C, spec.hidden) and last.values[last.outputs["final_hidden_states"]].shape == (1, 1, spec.hidden)
    rng = np.random.default_rng(5)
    fixed = random_weights(one, rng)
    residual = (rng.standard_normal((1, C, spec.hidden)) * 0.5).astype(np.float16)
    attention_output = (rng.standard_normal((1, C, spec.hidden)) * 0.5).astype(np.float16)
    ple = (rng.standard_normal((1, C, spec.ple_dim)) * 0.5).astype(np.float16)
    got = run(every, {**fixed, "residual": residual, "attention_output": attention_output, "per_layer_input": ple})["final_hidden_states"]
    for i in range(C):
        want = run(one, {**fixed, "residual": residual[:, [i]], "attention_output": attention_output[:, [i]], "per_layer_input": ple[:, [i]]})["final_hidden_states"]
        np.testing.assert_allclose(got[:, [i]].astype(np.float32), want.astype(np.float32), atol=2e-3)
    np.testing.assert_array_equal(run(last, {**fixed, "residual": residual, "attention_output": attention_output, "per_layer_input": ple})["final_hidden_states"], got[:, [C - 1]])


@pytest.mark.parametrize("limit", [None, 131072])   # the whole table in one block / three blocks of 128 rows (the real vocabulary is split the same way: lm_head_parts)
def test_lm_head_of_c_rows_equals_the_one_row_graph_row_by_row(spec, monkeypatch, limit):
    if limit:
        monkeypatch.setattr(G, "WEBNN_TENSOR_LIMIT", limit)
    C, opt = 4, staged(8)
    parts = G.lm_head_parts(spec, opt)
    assert parts == (3 if limit else 1)
    one, rows = G.build_lm_head_graph(spec, opt), G.build_lm_head_graph(spec, opt, rows=C)
    assert rows.inputs["final_hidden_states"].shape == (1, C, spec.hidden) and rows.values[rows.outputs["logits"]].shape == (1, C, spec.vocab_padded)
    assert sorted(c.external for c in rows.constants.values() if c.external) == sorted(c.external for c in one.constants.values() if c.external)   # the same table blocks
    rng = np.random.default_rng(9)
    weight = rng.integers(-100, 100, (spec.vocab_padded, spec.hidden)).astype(np.int8)
    scale = (rng.random((spec.vocab_padded, 1)) * 0.004 + 0.001).astype(np.float16)
    names = [("lm_head_weight", "lm_head_scale")] if parts == 1 else [(f"lm_head_weight_{i}", f"lm_head_scale_{i}") for i in range(parts)]
    block = spec.vocab_padded // parts
    externals = {}
    for i, (w, s) in enumerate(names):
        externals[w], externals[s] = weight[i * block:(i + 1) * block], scale[i * block:(i + 1) * block]
    hidden = (rng.standard_normal((1, C, spec.hidden)) * 2).astype(np.float16)
    got = run(rows, {"final_hidden_states": hidden}, externals=externals)["logits"]
    for i in range(C):
        want = run(one, {"final_hidden_states": hidden[:, [i]]}, externals=externals)["logits"]
        assert int(np.argmax(want)) == int(np.argmax(got[0, i]))
        np.testing.assert_allclose(got[:, [i]].astype(np.float32), want.astype(np.float32), atol=2e-2)
    assert np.abs(got.astype(np.float32)).max() <= 30.0 + 1e-3   # the softcap applies to every row


def test_the_default_graphs_do_not_change_and_c1_verify_is_the_decode_graph(spec):
    """staged_verify is off by default and a seq = 1 verify block is the decode block, byte for byte; a prefill block (seq > 1, staged_verify off) keeps its one-hot cache update and its columns."""
    opt = staged(8)
    verify = D.with_options(opt, staged_verify=True)
    for kind in G.KINDS:
        assert serialize.dumps(G.build_block_graph(spec, opt, kind, seq=1, past_len=P)) == serialize.dumps(G.build_block_graph(spec, verify, kind, seq=1, past_len=P))
        prefill = G.build_block_graph(spec, opt, kind, seq=8, past_len=P)
        assert "staging_key" not in prefill.inputs and prefill.inputs["attention_mask"].shape == (1, 1, 8, P if G.kind_shared(kind) else P + 8)
        assert "staging_key" in G.build_block_graph(spec, verify, kind, seq=8, past_len=P).inputs
    assert serialize.dumps(G.build_lm_head_graph(spec, opt)) == serialize.dumps(G.build_lm_head_graph(spec, opt, rows=1))
    assert serialize.dumps(G.build_tail_graph(spec, opt, seq=8)) == serialize.dumps(G.build_tail_graph(spec, opt, seq=8, all_rows=False))
