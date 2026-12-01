"""The experimental int8 KV decode block (builders/decoder.py Ctx.kv_int8, tools/kv_int8_bench_graphs.py): with the float16 cache set to q * scale, the int8 graph gives the same outputs as the float16 graph."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from m2w.frontends.hf_llm import arch
from m2w.frontends.hf_llm.builders import decoder as D
from m2w.ir.interpreter import run

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from kv_int8_bench_graphs import VARIANTS  # noqa: E402

GOLDEN = Path(__file__).resolve().parents[2] / "tests" / "golden" / "tiny-package"


def feeds_of(graph, rng, q8, k_q, v_q, k_scale, v_scale):
    feeds = {}
    for name, spec in graph.inputs.items():
        shape, dtype = tuple(spec.shape), spec.dtype
        if name == "past_key":
            feeds[name] = k_q if q8 else (k_q.astype(np.float32) * np.broadcast_to(k_scale, k_q.shape)).astype(np.float16)
        elif name == "past_value":
            feeds[name] = v_q if q8 else (v_q.astype(np.float32) * np.broadcast_to(v_scale, v_q.shape)).astype(np.float16)
        elif name == "past_key_scale":
            feeds[name] = k_scale
        elif name == "past_value_scale":
            feeds[name] = v_scale
        elif name == "attention_mask":
            m = np.zeros(shape, np.float16)
            m[..., -4:] = -30000
            feeds[name] = m
        elif name == "staging_row_selector":
            feeds[name] = np.eye(shape[2], 1, dtype=np.float16).reshape(shape)
        elif name == "staging_rows_to_keep":
            keep = np.ones(shape, np.float16)
            keep[0, 0, 0, 0] = 0
            feeds[name] = keep
        elif dtype == "int4":
            feeds[name] = rng.integers(-7, 8, shape).astype(np.int8)
        elif name.endswith("_scale"):
            feeds[name] = np.full(shape, 0.01, np.float16)
        elif name.endswith("_gamma"):
            feeds[name] = np.ones(shape, np.float16)
        elif name == "rope_cos":
            feeds[name] = np.ones(shape, np.float16)
        elif name == "rope_sin":
            feeds[name] = np.zeros(shape, np.float16)
        else:
            feeds[name] = (rng.standard_normal(shape) * 0.5).astype(np.float16)
    return feeds


@pytest.mark.parametrize("variant", [v for v in VARIANTS if v != "f16"])
def test_the_int8_block_equals_the_float16_block_on_the_dequantized_cache(variant):
    spec = arch.ModelSpec.from_dict(json.loads((GOLDEN / "model.json").read_text()))
    plan = json.loads((GOLDEN / "plan.json").read_text())
    opt = D.GraphOptions(**{k: v for k, v in plan["profile"].items() if k in D.GraphOptions.__dataclass_fields__})
    opt = D.with_options(opt, kv_style="staged", compute_type="float32", staging_rows=8)
    dims, q8, past = spec.decoder_dims(), VARIANTS[variant], 63
    heads, hd = spec.num_kv_heads, spec.head_dim
    rng = np.random.default_rng(3)
    k_q = rng.integers(-127, 128, (1, heads, past, hd)).astype(np.int8)
    v_q = rng.integers(-127, 128, (1, heads, past, hd)).astype(np.int8)
    shapes = {"tok": (1, heads, past, 1), "chan": (1, heads, 1, hd), "head": (1, heads, 1, 1)}
    k_scale = (rng.random(shapes[q8["k"]]) * 0.02 + 0.005).astype(np.float16)
    v_scale = (rng.random(shapes[q8["v"]]) * 0.02 + 0.005).astype(np.float16)
    base = D.build_block_graph(dims, opt, seq=1, past_len=past, name="f16")
    graph = D.build_block_graph(dims, opt, seq=1, past_len=past, name="q8", kv_int8=q8)
    assert graph.inputs["past_key"].dtype == "int8" and graph.inputs["past_key_scale"].shape == shapes[q8["k"]]
    assert "past_key_scale" not in base.inputs and base.inputs["past_key"].dtype == "float16"   # the default graph is unchanged
    want = run(base, feeds_of(base, np.random.default_rng(5), False, k_q, v_q, k_scale, v_scale))
    got = run(graph, feeds_of(graph, np.random.default_rng(5), True, k_q, v_q, k_scale, v_scale))
    for name in want:
        a, b = want[name].astype(np.float32).ravel(), got[name].astype(np.float32).ravel()
        assert np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)) > 0.99999, (variant, name)
