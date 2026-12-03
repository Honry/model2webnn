"""The VERIFY graphs of Qwen3.5 (GraphOptions.staged_verify, tools/spec_verify_bench_graphs_qwen35.py; the compiler writes them into packages since the speculative decoding phase 3: test_speculative_qwen35.py): C rows through one block / HEAD in one dispatch
give the same outputs AND the same states as C sequential decode steps (numpy interpreter, tiny Qwen3.5 package).
  * full attention block: main cache read-only, the C rows go into the staging buffer, causal mask inside it (like the other families);
  * linear attention block (Gated DeltaNet): the recurrent state and the conv state after C rows equal those after C decode steps, for both cores of the recurrence (verify_linear = "unrolled" / "chunk");
    with `valid_mask` / `conv_select` a RE-RUN with only the first k rows valid leaves the states as if k tokens had been fed and gives the same first k output rows (option (a) of the design note);
  * block groups of verify blocks equal the chain of the single verify blocks; the tail for all rows and the lm_head of C rows equal the one-row graphs row by row;
  * the default graphs do not change: a seq = 1 verify block IS the decode block, prefill blocks keep their controls."""
import json
from pathlib import Path

import numpy as np
import pytest

from m2w.frontends.hf_llm import arch
from m2w.frontends.hf_llm.builders import decoder as D
from m2w.frontends.hf_llm.builders import gemma4 as G
from m2w.frontends.hf_llm.builders import qwen35 as Q
from m2w.ir import serialize
from m2w.ir.interpreter import run

GOLDEN = Path(__file__).resolve().parents[2] / "tests" / "golden" / "tiny-qwen35-package"
NEG = np.float16(-30000)
P = 63
R = 8


@pytest.fixture(scope="module")
def spec():
    return arch.ModelSpec.from_dict(json.loads((GOLDEN / "model.json").read_text()))


def staged(core="unrolled", **changes):
    return D.GraphOptions(kv_style="staged", compute_type="float32", staging_rows=R, verify_linear=core, **changes)


def verify_of(opt):
    return D.with_options(opt, staged_verify=True)


def cosine(a, b):
    a, b = np.asarray(a, np.float32).ravel(), np.asarray(b, np.float32).ravel()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def close(want, got, name, tol=5e-2):
    want, got = np.asarray(want, np.float32), np.asarray(got, np.float32)
    assert cosine(want, got) > 0.99999, name
    assert np.abs(want - got).max() < tol * max(1.0, float(np.abs(want).max())), name


def random_weights(graph, rng):
    out = {}
    for name, s in graph.inputs.items():
        if s.role != "weight":
            continue
        if s.dtype == "int4":
            out[name] = rng.integers(-7, 8, s.shape).astype(np.int8)
        elif name.endswith("_gamma"):
            out[name] = (rng.random(s.shape) * 0.4 + 0.8).astype(np.float16)
        elif name == "decay_rate":
            out[name] = (rng.random(s.shape) * 1.5 + 0.5).astype(np.float16)
        elif name in ("dt_bias", "ba_weight", "conv_weight"):
            out[name] = (rng.standard_normal(s.shape) * 0.4).astype(np.float16)
        else:
            out[name] = (rng.random(s.shape) * 0.02 + 0.005).astype(np.float16)
    return out


def rope(rng, rows, head_dim):
    angle = rng.random((rows, head_dim // 2)) * 6
    return (np.concatenate([np.cos(angle)] * 2, 1).astype(np.float16)[None, None], np.concatenate([np.sin(angle)] * 2, 1).astype(np.float16)[None, None])


def controls(graph, rows, first, cos, sin):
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


def verify_controls(C, valid):
    """(valid_mask [1,1,C,1], conv_select [1,3,C+3,1]) of a verify pass whose first `valid` rows are fed: the new conv state = rows valid .. valid + 2 of [3 state rows | C rows]."""
    mask = np.zeros((1, 1, C, 1), np.float16)
    mask[0, 0, :valid, 0] = 1
    select = np.zeros((1, 3, C + 3, 1), np.float16)
    for j in range(3):
        select[0, j, valid + j, 0] = 1
    return {"valid_mask": mask, "conv_select": select}


def states(spec, rng):
    ld = Q.linear_dims(spec)
    return ((rng.standard_normal((1, Q.CONV_TAPS - 1, ld["conv_width"])) * 0.5).astype(np.float16),
            (rng.standard_normal((1, ld["v_heads"], ld["k_dim"], ld["v_dim"])) * 0.1).astype(np.float16))


# ---------------------------------------------------------------------------------------------------------------------
# the linear attention block
# ---------------------------------------------------------------------------------------------------------------------
def linear_setup(spec, C, core, seed):
    opt = staged(core)
    decode = Q.build_block_graph(spec, opt, "linear_attention", seq=1, past_len=P, name="decode")
    verify = Q.build_block_graph(spec, verify_of(opt), "linear_attention", seq=C, past_len=P, name="verify")
    assert "conv_perm" not in verify.inputs and verify.inputs["conv_select"].shape == (1, 3, C + 3, 1) and verify.inputs["valid_mask"].shape == (1, 1, C, 1)
    assert set(verify.inputs) - set(decode.inputs) == {"conv_select", "valid_mask"} and list(verify.outputs) == list(decode.outputs)
    rng = np.random.default_rng(seed)
    data = {"weights": random_weights(decode, rng), "states": states(spec, rng),
            "residual": (rng.standard_normal((1, C, spec.hidden)) * 0.5).astype(np.float16), "attention_output": (rng.standard_normal((1, C, spec.hidden)) * 0.5).astype(np.float16)}
    return decode, verify, data


def sequential(decode, data, count):
    """`count` decode steps: the outputs of every row and the states after each step (index 0 = the state before)."""
    conv, rec = data["states"]
    rows_res, rows_att, history = [], [], [(conv, rec)]
    for i in range(count):
        out = run(decode, {**data["weights"], "residual": data["residual"][:, [i]], "attention_output": data["attention_output"][:, [i]], "conv_state": conv, "recurrent_state": rec})
        rows_res.append(out["next_residual"]), rows_att.append(out["next_attention_output"])
        conv, rec = out["new_conv_state"], out["new_recurrent_state"]
        history.append((conv, rec))
    return np.concatenate(rows_res, 1), np.concatenate(rows_att, 1), history


def verify_run(verify, data, C, valid):
    conv, rec = data["states"]
    return run(verify, {**data["weights"], "residual": data["residual"], "attention_output": data["attention_output"], "conv_state": conv, "recurrent_state": rec, **verify_controls(C, valid)})


@pytest.mark.parametrize("core", ["unrolled", "chunk"])
@pytest.mark.parametrize("C", [4, 8, 16])
def test_linear_verify_block_equals_sequential_decode_steps_states_included(spec, core, C):
    decode, verify, data = linear_setup(spec, C, core, 11 + C)
    want_res, want_att, history = sequential(decode, data, C)
    got = verify_run(verify, data, C, C)
    close(want_res, got["next_residual"], "next_residual")
    close(want_att, got["next_attention_output"], "next_attention_output")
    close(history[C][0], got["new_conv_state"], "new_conv_state")        # the conv state after C rows
    close(history[C][1], got["new_recurrent_state"], "new_recurrent_state")   # the recurrent state after C rows
    assert cosine(got["next_attention_output"][:, 0], got["next_attention_output"][:, C - 1]) < 0.999   # the rows differ from each other
    assert cosine(history[0][1], history[C][1]) < 0.999                                                  # and the state has moved


@pytest.mark.parametrize("core", ["unrolled", "chunk"])
@pytest.mark.parametrize("C,valid", [(4, 1), (4, 2), (4, 3), (8, 1), (8, 5), (8, 7), (16, 9)])
def test_rerun_with_fewer_valid_rows_leaves_the_state_of_that_many_tokens(spec, core, C, valid):
    """Option (a): the state before the pass is kept, the pass is run again with only the accepted rows valid: the states are those of `valid` decode steps, the first rows of the output those of the full pass."""
    decode, verify, data = linear_setup(spec, C, core, 100 + 10 * C + valid)
    want_res, want_att, history = sequential(decode, data, valid)
    full = verify_run(verify, data, C, C)
    rerun = verify_run(verify, data, C, valid)
    close(history[valid][0], rerun["new_conv_state"], "new_conv_state")
    close(history[valid][1], rerun["new_recurrent_state"], "new_recurrent_state")
    close(want_res, rerun["next_residual"][:, :valid], "next_residual of the rows that are valid")
    close(want_att, rerun["next_attention_output"][:, :valid], "next_attention_output of the rows that are valid")
    close(full["next_attention_output"][:, :valid], rerun["next_attention_output"][:, :valid], "rows < k equal the full pass")
    # the full pass would have left a different state (the test would pass vacuously otherwise)
    assert cosine(full["new_recurrent_state"], rerun["new_recurrent_state"]) < 0.9999 and cosine(full["new_conv_state"], rerun["new_conv_state"]) < 0.9999


@pytest.mark.parametrize("C", [4, 8])
def test_the_two_cores_agree(spec, C):
    _, unrolled, data = linear_setup(spec, C, "unrolled", 5)
    _, chunk, _ = linear_setup(spec, C, "chunk", 5)
    for valid in (C, C // 2):
        a, b = verify_run(unrolled, data, C, valid), verify_run(chunk, data, C, valid)
        for name in a:
            close(a[name], b[name], f"{name} ({valid} valid rows)")


def test_the_chunk_core_pads_to_a_sub_chunk_in_the_graph(spec):
    """C = 4 / 8 rows: the graph takes C rows, the sub-chunk core runs on 16; C = 16: no padding; the unrolled core has no 16-row operand at all."""
    def shapes(graph):
        return {tuple(graph.values[v].shape) for v in graph.values}
    for C in (4, 8, 16):
        chunk = Q.build_block_graph(spec, verify_of(staged("chunk")), "linear_attention", seq=C, past_len=P)
        assert chunk.inputs["residual"].shape == (1, C, spec.hidden) and any(len(s) == 4 and s[2] == 16 for s in shapes(chunk))
    unrolled = Q.build_block_graph(spec, verify_of(staged("unrolled")), "linear_attention", seq=8, past_len=P)
    assert not any(len(s) == 4 and s[2] == 16 for s in shapes(unrolled))


def test_verify_linear_option_is_checked(spec):
    with pytest.raises(ValueError, match="verify_linear"):
        Q.build_block_graph(spec, verify_of(staged("nonsense")), "linear_attention", seq=4, past_len=P)


# ---------------------------------------------------------------------------------------------------------------------
# the full attention block and HEAD
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("C,filled", [(4, 0), (4, 3), (8, 0), (8, 0), (1, 2)])
def test_full_attention_verify_block_equals_sequential_decode_steps(spec, C, filled):
    opt = staged()
    d = spec.decoder_dims("full_attention")
    decode = Q.build_block_graph(spec, opt, "full_attention", seq=1, past_len=P, name="decode")
    verify = Q.build_block_graph(spec, verify_of(opt), "full_attention", seq=C, past_len=P, name="verify")
    assert verify.inputs["attention_mask"].shape == (1, 1, C, P + R) and verify.inputs["staging_row_selector"].shape == (1, 1, R, C)
    assert verify.inputs["staging_key"].shape == (1, d.num_kv_heads, R, d.head_dim) and set(verify.inputs) == set(decode.inputs) and list(verify.outputs) == list(decode.outputs)
    rng = np.random.default_rng(7 + C + filled)
    fixed = random_weights(decode, rng)
    for name in ("past_key", "past_value", "staging_key", "staging_value"):
        fixed[name] = (rng.standard_normal(decode.inputs[name].shape) * 0.2).astype(np.float16)
    residual = (rng.standard_normal((1, C, spec.hidden)) * 0.5).astype(np.float16)
    attention_output = (rng.standard_normal((1, C, spec.hidden)) * 0.5).astype(np.float16)
    cos, sin = rope(rng, C, d.head_dim)

    def feeds(rows, first):
        return {**fixed, "residual": residual[:, rows], "attention_output": attention_output[:, rows], **controls(decode, rows, first, cos, sin)}

    want_res, want_att, staging = [], [], {"staging_key": fixed["staging_key"], "staging_value": fixed["staging_value"]}
    for i in range(C):
        out = run(decode, {**feeds([i], filled + i), **staging})
        want_res.append(out["next_residual"]), want_att.append(out["next_attention_output"])
        staging = {"staging_key": out["updated_key"], "staging_value": out["updated_value"]}
    got = run(verify, feeds(list(range(C)), filled))
    close(np.concatenate(want_res, 1), got["next_residual"], "next_residual")
    close(np.concatenate(want_att, 1), got["next_attention_output"], "next_attention_output")
    close(staging["staging_key"], got["updated_key"], "updated_key")
    close(staging["staging_value"], got["updated_value"], "updated_value")
    if C > 1:
        assert cosine(got["next_attention_output"][:, 0], got["next_attention_output"][:, C - 1]) < 0.999


@pytest.mark.parametrize("core", ["unrolled", "chunk"])
def test_verify_head_rows_and_states_equal_sequential_decode_steps(spec, core):
    """HEAD = the attention half of layer 0: a linear layer in this package (and in the real one)."""
    C = 4
    opt = staged(core)
    assert spec.layer_kind(0) == "linear_attention"
    decode = Q.build_head_graph(spec, opt, seq=1, past_len=P, name="decode_head")
    verify = Q.build_head_graph(spec, verify_of(opt), seq=C, past_len=P, name="verify_head")
    assert verify.inputs["hidden_states"].shape == (1, C, spec.hidden) and verify.outputs.keys() == decode.outputs.keys()
    rng = np.random.default_rng(3)
    weights = random_weights(decode, rng)
    conv, rec = states(spec, rng)
    hidden = (rng.standard_normal((1, C, spec.hidden)) * 0.5).astype(np.float16)
    res, att, c1, r1 = [], [], conv, rec
    for i in range(C):
        out = run(decode, {**weights, "hidden_states": hidden[:, [i]], "conv_state": c1, "recurrent_state": r1})
        res.append(out["residual"]), att.append(out["attention_output"])
        c1, r1 = out["new_conv_state"], out["new_recurrent_state"]
    got = run(verify, {**weights, "hidden_states": hidden, "conv_state": conv, "recurrent_state": rec, **verify_controls(C, C)})
    close(np.concatenate(res, 1), got["residual"], "residual")
    close(np.concatenate(att, 1), got["attention_output"], "attention_output")
    close(c1, got["new_conv_state"], "new_conv_state")
    close(r1, got["new_recurrent_state"], "new_recurrent_state")
    rerun = run(verify, {**weights, "hidden_states": hidden, "conv_state": conv, "recurrent_state": rec, **verify_controls(C, 2)})
    two_c, two_r = conv, rec
    for i in range(2):
        out = run(decode, {**weights, "hidden_states": hidden[:, [i]], "conv_state": two_c, "recurrent_state": two_r})
        two_c, two_r = out["new_conv_state"], out["new_recurrent_state"]
    close(two_c, rerun["new_conv_state"], "new_conv_state of the re-run")
    close(two_r, rerun["new_recurrent_state"], "new_recurrent_state of the re-run")


@pytest.mark.parametrize("core", ["unrolled", "chunk"])
@pytest.mark.parametrize("C,valid", [(4, 4), (4, 2), (8, 5)])
def test_state_advance_graph_gives_the_states_of_the_head_and_nothing_else(spec, core, C, valid):
    """Option (c) experiment: the attention half of a linear layer reduced to its new states (hidden rows in, states in and out) equals the states of the verify HEAD with the same controls; the feed-forward
    half, the output projection and the gated norm weights are not inputs of it."""
    opt = verify_of(staged(core))
    head = Q.build_head_graph(spec, opt, seq=C, past_len=P)
    advance = Q.build_state_advance_graph(spec, opt, seq=C)
    assert list(advance.outputs) == ["new_conv_state", "new_recurrent_state"]
    assert not any(n.startswith(("output_projection", "post_attention", "gate_up", "down_")) for n in advance.inputs) and len(advance.nodes) < len(head.nodes)
    assert set(advance.inputs) <= set(head.inputs) and "hidden_states" in advance.inputs
    rng = np.random.default_rng(21 + C + valid)
    weights = random_weights(head, rng)
    conv, rec = states(spec, rng)
    hidden = (rng.standard_normal((1, C, spec.hidden)) * 0.5).astype(np.float16)
    feeds = {**weights, "hidden_states": hidden, "conv_state": conv, "recurrent_state": rec, **verify_controls(C, valid)}
    want, got = run(head, feeds), run(advance, {k: v for k, v in feeds.items() if k in advance.inputs})
    for name in ("new_conv_state", "new_recurrent_state"):
        close(want[name], got[name], name)


# ---------------------------------------------------------------------------------------------------------------------
# block groups of verify blocks
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("core", ["unrolled", "chunk"])
@pytest.mark.parametrize("kinds", [["linear_attention", "linear_attention", "full_attention"], ["full_attention", "linear_attention"]])
def test_verify_group_equals_the_chain_of_the_single_verify_blocks(spec, core, kinds):
    C, valid, filled = 4, 3, 1
    opt = verify_of(staged(core))
    group = Q.build_block_group_graph(spec, opt, kinds, seq=C, past_len=P, name="group")
    singles = [Q.build_block_graph(spec, opt, kind, seq=C, past_len=P) for kind in kinds]
    assert ("valid_mask" in group.inputs and "conv_select" in group.inputs) == ("linear_attention" in kinds)
    assert ("attention_mask" in group.inputs and "staging_row_selector" in group.inputs) == ("full_attention" in kinds)   # the controls are inputs of the group ONCE
    assert sum(n.endswith("recurrent_state") for n in group.inputs) == kinds.count("linear_attention") and sum(n.endswith("staging_key") for n in group.inputs) == kinds.count("full_attention")
    rng = np.random.default_rng(len(kinds) * 10 + C)
    d = spec.decoder_dims("full_attention")
    cos, sin = rope(rng, C, d.head_dim)
    shared = {**verify_controls(C, valid), **controls(singles[0] if kinds[0] == "full_attention" else singles[-1], list(range(C)), filled, cos, sin)}
    residual = (rng.standard_normal((1, C, spec.hidden)) * 0.5).astype(np.float16)
    attention_output = (rng.standard_normal((1, C, spec.hidden)) * 0.5).astype(np.float16)
    feeds = {"residual": residual, "attention_output": attention_output, **{n: v for n, v in shared.items() if n in group.inputs}}
    res, att = residual, attention_output
    expected = {}
    for j, (kind, single) in enumerate(zip(kinds, singles)):
        own = random_weights(single, rng)
        if kind == "linear_attention":
            own["conv_state"], own["recurrent_state"] = states(spec, rng)
        else:
            for name in ("past_key", "past_value", "staging_key", "staging_value"):
                own[name] = (rng.standard_normal(single.inputs[name].shape) * 0.2).astype(np.float16)
        for name, value in own.items():
            feeds[f"b{j}_{name}"] = value
        out = run(single, {**own, "residual": res, "attention_output": att, **{n: v for n, v in shared.items() if n in single.inputs}})
        res, att = out["next_residual"], out["next_attention_output"]
        for name, value in out.items():
            if name not in ("next_residual", "next_attention_output"):
                expected[f"b{j}_{name}"] = value
    got = run(group, feeds)
    assert set(expected) <= set(got)
    close(res, got["next_residual"], "next_residual")
    close(att, got["next_attention_output"], "next_attention_output")
    for name, value in expected.items():
        close(value, got[name], name)


def test_a_group_of_prefill_rows_is_still_refused(spec):
    with pytest.raises(ValueError, match="decode"):
        Q.build_block_group_graph(spec, staged(), ["linear_attention", "full_attention"], seq=4, past_len=P)


# ---------------------------------------------------------------------------------------------------------------------
# tail, lm_head
# ---------------------------------------------------------------------------------------------------------------------
def test_tail_with_all_rows_equals_the_one_row_tail_row_by_row(spec):
    C = 4
    opt = staged()
    one = Q.build_tail_graph(spec, opt, seq=1)
    every = Q.build_tail_graph(spec, opt, seq=C, all_rows=True)
    last = Q.build_tail_graph(spec, opt, seq=C)   # the prefill form: the last row only
    assert every.values[every.outputs["final_hidden_states"]].shape == (1, C, spec.hidden) and last.values[last.outputs["final_hidden_states"]].shape == (1, 1, spec.hidden)
    rng = np.random.default_rng(5)
    fixed = random_weights(one, rng)
    residual = (rng.standard_normal((1, C, spec.hidden)) * 0.5).astype(np.float16)
    attention_output = (rng.standard_normal((1, C, spec.hidden)) * 0.5).astype(np.float16)
    got = run(every, {**fixed, "residual": residual, "attention_output": attention_output})["final_hidden_states"]
    for i in range(C):
        want = run(one, {**fixed, "residual": residual[:, [i]], "attention_output": attention_output[:, [i]]})["final_hidden_states"]
        np.testing.assert_allclose(got[:, [i]].astype(np.float32), want.astype(np.float32), atol=2e-3)
    np.testing.assert_array_equal(run(last, {**fixed, "residual": residual, "attention_output": attention_output})["final_hidden_states"], got[:, [C - 1]])


@pytest.mark.parametrize("limit", [None, 131072])   # the whole table in one block / three blocks of 128 rows (the real vocabulary is split the same way: lm_head_parts, 4 blocks)
def test_lm_head_of_c_rows_equals_the_one_row_graph_row_by_row(spec, monkeypatch, limit):
    if limit:
        monkeypatch.setattr(G, "WEBNN_TENSOR_LIMIT", limit)
    C, opt = 4, staged()
    parts = Q.lm_head_parts(spec, opt)
    assert parts == (3 if limit else 1)
    one, rows = Q.build_lm_head_graph(spec, opt), Q.build_lm_head_graph(spec, opt, rows=C)
    assert rows.inputs["final_hidden_states"].shape == (1, C, spec.hidden) and rows.values[rows.outputs["logits"]].shape == (1, C, spec.vocab_padded)
    assert sorted(c.external for c in rows.constants.values() if c.external) == sorted(c.external for c in one.constants.values() if c.external)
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


def test_the_real_shapes_split_the_vocabulary_in_four_blocks_and_c_rows_use_the_same_table():
    real = Path(__file__).resolve().parents[1] / "_out" / "qwen35-4b-vl-pkg" / "model.json"
    if not real.exists():
        pytest.skip("the real package is not here")
    big = arch.ModelSpec.from_dict(json.loads(real.read_text()))
    assert big.vocab_padded == 248320 and Q.lm_head_parts(big, staged()) == 4
    one, rows = Q.build_lm_head_graph(big, staged()), Q.build_lm_head_graph(big, staged(), rows=8)
    assert sorted(c.external for c in rows.constants.values() if c.external) == sorted(c.external for c in one.constants.values() if c.external)


# ---------------------------------------------------------------------------------------------------------------------
# the defaults do not change
# ---------------------------------------------------------------------------------------------------------------------
def test_the_default_graphs_do_not_change_and_c1_verify_is_the_decode_graph(spec):
    opt = staged()
    verify = verify_of(opt)
    for kind in Q.KINDS:
        assert serialize.dumps(Q.build_block_graph(spec, opt, kind, seq=1, past_len=P)) == serialize.dumps(Q.build_block_graph(spec, verify, kind, seq=1, past_len=P))
    prefill = Q.build_block_graph(spec, opt, "linear_attention", seq=16, past_len=P)
    assert "conv_perm" in prefill.inputs and "valid_mask" in prefill.inputs and "conv_select" not in prefill.inputs
    assert "staging_key" not in Q.build_block_graph(spec, opt, "full_attention", seq=16, past_len=P).inputs
    assert serialize.dumps(Q.build_tail_graph(spec, opt, seq=8)) == serialize.dumps(Q.build_tail_graph(spec, opt, seq=8, all_rows=False))
    assert serialize.dumps(Q.build_lm_head_graph(spec, opt)) == serialize.dumps(Q.build_lm_head_graph(spec, opt, rows=1))
    from m2w.compile import profile_of
    assert "verify_linear" not in profile_of(opt) and profile_of(opt) == profile_of(D.with_options(opt, staged_verify=True, verify_linear="chunk"))
