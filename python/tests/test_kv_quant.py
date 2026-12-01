"""The experimental int8 KV study (m2w/reference/kv_quant.py, tools/kv_quant_study_fast.py): the quantizer, and the fast layer-by-layer float32 forward against the PackageRunner with the same hook."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from m2w.frontends.hf_llm import arch
from m2w.reference import protocol
from m2w.reference.graph_runner import PackageRunner
from m2w.reference.kv_quant import KVQuant
from m2w.reference.package_reader import PackageReader
from m2w.reference.transformer_ref import ReferenceModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from kv_quant_study_fast import forward  # noqa: E402

GOLDEN = Path(__file__).resolve().parents[2] / "tests" / "golden" / "tiny-package"


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_the_quantizer_rounds_to_the_int8_grid_of_its_scale():
    rng = np.random.default_rng(1)
    x = (rng.standard_normal((1, 2, 5, 16)) * 3).astype(np.float16)
    hook = KVQuant("tok", "head_first")
    k = hook._quantize(0, "k", x, 0, True)   # a scale per row and head
    for h in range(2):
        for r in range(5):
            scale = np.float16(np.abs(x[0, h, r]).max() / 127).astype(np.float32)
            codes = k[0, h, r].astype(np.float32) / scale
            assert np.allclose(codes, np.rint(codes), atol=0.1) and np.abs(codes).max() <= 127.1
    assert np.abs(k.astype(np.float32) - x.astype(np.float32)).max() <= np.abs(x).max() / 127 * 0.6
    v = hook._quantize(0, "v", x, 0, True)   # one scale per head, fixed by the first rows: later rows beyond it are clamped
    big = (x * 10).astype(np.float16)
    clamped = hook._quantize(0, "v", big, 5, False)
    assert np.abs(clamped).max() <= np.abs(x).max() * 1.01 and hook.stats["v"]["clamped"] > 0
    assert KVQuant("none", "none")._quantize(0, "k", x, 0, True) is x


@pytest.mark.parametrize("modes", [("tok", "tok"), ("chan_first", "tok"), ("head_first", "head_first"), ("chan_blk", "tok")])
def test_the_fast_forward_matches_the_runner_with_the_hook(modes):
    spec = arch.ModelSpec.from_dict(json.loads((GOLDEN / "model.json").read_text()))
    n, steps, chunk = 40, 6, 8
    tokens = [int(t) for t in np.random.default_rng(11).integers(3, 250, n + steps)]
    plan = protocol.plan_prefill([chunk], n)
    model = ReferenceModel(spec, PackageReader(spec, GOLDEN / "weights").read)
    capture = {"name": "f16", "amax": {}}
    base = forward(model, tokens, n, plan, {"f16": "f16"}, capture=capture)
    fast = forward(model, tokens, n, plan, {"q": KVQuant(modes[0], modes[1], calib=capture["amax"], block=chunk)})["q"]
    runner = PackageRunner.from_package(GOLDEN, spec, chunk_sizes=[chunk])
    runner.kv_hook = KVQuant(modes[0], modes[1], calib=capture["amax"], block=chunk)
    rows = [runner.prefill(tokens[:n])] + [runner.step(tokens[n + j]) for j in range(steps)]
    assert len(rows) == len(fast) == steps + 1
    for i in range(len(rows)):
        assert cosine(fast[i], rows[i]) > 0.999, (modes, i, cosine(fast[i], rows[i]))
    assert cosine(fast[0], base["f16"][0]) < 1.0   # the quantization changes something
