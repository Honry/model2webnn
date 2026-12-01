"""The experimental staged VERIFY block (GraphOptions.staged_verify, tools/spec_verify_bench_graphs.py): C rows through one block in one dispatch (main cache read-only, rows into the staging buffer,
causal mask inside it) give the same outputs as C sequential staged decode steps, and the staging buffer ends up the same. This is what makes a rejected draft suffix free to drop with the staged KV."""
import json
from pathlib import Path

import numpy as np
import pytest

from m2w.frontends.hf_llm import arch
from m2w.frontends.hf_llm.builders import decoder as D
from m2w.ir.interpreter import run

GOLDEN = Path(__file__).resolve().parents[2] / "tests" / "golden" / "tiny-package"
NEG = np.float16(-30000)


@pytest.mark.parametrize("C,filled", [(4, 0), (4, 3), (1, 5)])
def test_verify_rows_equal_sequential_decode_steps(C, filled):
    spec = arch.ModelSpec.from_dict(json.loads((GOLDEN / "model.json").read_text()))
    plan = json.loads((GOLDEN / "plan.json").read_text())
    opt = D.GraphOptions(**{k: v for k, v in plan["profile"].items() if k in D.GraphOptions.__dataclass_fields__})
    R, P = 8, 63
    opt = D.with_options(opt, kv_style="staged", compute_type="float32", staging_rows=R)
    dims, heads, hd = spec.decoder_dims(), spec.num_kv_heads, spec.head_dim
    decode = D.build_block_graph(dims, opt, seq=1, past_len=P, name="decode")
    verify = D.build_block_graph(dims, D.with_options(opt, staged_verify=C > 1), seq=C, past_len=P, name="verify")
    rng = np.random.default_rng(11)
    fixed = {}   # weights, main cache, staging rows that are already there: identical for both graphs
    for name, s in decode.inputs.items():
        if s.role == "weight":
            fixed[name] = rng.integers(-7, 8, s.shape).astype(np.int8) if s.dtype == "int4" else (np.ones(s.shape) if name.endswith("_gamma") else rng.random(s.shape) * 0.02 + 0.005).astype(np.float16)
        elif name in ("past_key", "past_value", "staging_key", "staging_value"):
            fixed[name] = (rng.standard_normal(s.shape) * 0.5).astype(np.float16)
    residual = (rng.standard_normal((1, C, spec.hidden)) * 0.5).astype(np.float16)
    attention_output = (rng.standard_normal((1, C, dims.attention_width)) * 0.5).astype(np.float16)
    angle = rng.random((C, hd // 2)) * 6
    cos = np.concatenate([np.cos(angle)] * 2, 1).astype(np.float16)[None, None]
    sin = np.concatenate([np.sin(angle)] * 2, 1).astype(np.float16)[None, None]

    def feeds(graph, rows, first):   # rows: the C rows or one of them, `first`: the staging row of the first one
        f = dict(fixed)
        n = len(rows)
        f["residual"], f["attention_output"] = residual[:, rows], attention_output[:, rows]
        f["rope_cos"], f["rope_sin"] = cos[:, :, rows], sin[:, :, rows]
        mask = np.full((n, P + R), NEG, np.float16)
        mask[:, :P] = 0
        for i in range(n):
            mask[i, P:P + first + i + 1] = 0   # the staging rows that were there + the rows of the draft up to this one
        f["attention_mask"] = mask[None, None]
        selector = np.zeros((R, n), np.float16)
        keep = np.ones((R, 1), np.float16)
        for i in range(n):
            selector[first + i, i] = 1
            keep[first + i] = 0
        f["staging_row_selector"], f["staging_rows_to_keep"] = selector[None, None], keep[None, None]
        return f

    want_res, want_att, staging = [], [], dict(fixed)
    for i in range(C):   # sequential decode steps: each one sees the staging rows the previous ones wrote
        f = feeds(decode, [i], filled + i)
        f["staging_key"], f["staging_value"] = staging["staging_key"], staging["staging_value"]
        out = run(decode, f)
        want_res.append(out["next_residual"]), want_att.append(out["next_attention_output"])
        staging = {**staging, "staging_key": out["updated_key"], "staging_value": out["updated_value"]}
    got = run(verify, feeds(verify, list(range(C)), filled))
    for want, name in ((np.concatenate(want_res, 1), "next_residual"), (np.concatenate(want_att, 1), "next_attention_output"),
                       (staging["staging_key"], "updated_key"), (staging["staging_value"], "updated_value")):
        a, b = want.astype(np.float32).ravel(), got[name].astype(np.float32).ravel()
        assert np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)) > 0.99999, name
        assert np.abs(a - b).max() < 5e-2 * max(1.0, np.abs(a).max()), name
