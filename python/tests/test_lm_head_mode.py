"""The lm_head with the output table as a graph INPUT (weight_mode="input", tools/lm_head_mode_bench_graphs.py, bench/raw/lmheadmode.html; a spike: no package and no runtime uses it): for 1 and for 8 rows the input form gives
exactly the logits of the constant form for the same table, with one block and with the table split into row blocks (Gemma 4 / Qwen3.5 builders), int8 and uint8-asymmetric tables, softcap included; the input form has no
baked constants and takes the table under the very names of the constants (so ONE set of tensors can be bound to the 1-row and the 8-row graph); the default graphs (weight_mode left out) are byte for byte what they were,
also against the lm_head files the golden packages already carry."""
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

GOLDEN = Path(__file__).resolve().parents[2] / "tests" / "golden"
PACKAGES = ["tiny-package", "tiny-gemma4-package", "tiny-qwen35-package"]


def load(package: str):
    root = GOLDEN / package
    spec = arch.ModelSpec.from_dict(json.loads((root / "model.json").read_text(encoding="utf-8")))
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    variant = next(v for v in plan["variants"] if v["id"] == plan["default_variant"])
    base = D.GraphOptions(**{k: v for k, v in plan["profile"].items() if k in D.GraphOptions.__dataclass_fields__})
    opt = D.with_options(base, kv_style=variant["kv_style"], compute_type=variant["compute_type"], staging_rows=variant.get("staging_rows", base.staging_rows))
    module, arg = (G, spec) if spec.builder in ("gemma4", "qwen35") else (D, spec.decoder_dims())
    return root, spec, plan, opt, module, arg


def table(graph, rng):
    """random table tensors by input / external name, from the specs of the INPUT graph (the constants have the same names)"""
    out = {}
    for name, s in graph.inputs.items():
        if s.role != "weight":
            continue
        if s.dtype == "int8":
            out[name] = rng.integers(-100, 100, s.shape).astype(np.int8)
        elif s.dtype == "uint8":
            out[name] = rng.integers(0, 255, s.shape).astype(np.uint8)
        else:   # scale per row, a zero point of a uint8 table is handled above
            out[name] = (rng.random(s.shape) * 0.004 + 0.001).astype(np.float16)
    return out


@pytest.mark.parametrize("rows", [1, 8])
@pytest.mark.parametrize("package", PACKAGES)
@pytest.mark.parametrize("limit", [None, 131072])   # the table in one block / three row blocks (Gemma 4 / Qwen3.5: lm_head_parts; the Qwen3-like builder never splits)
def test_input_form_gives_the_logits_of_the_constant_form(package, rows, limit, monkeypatch):
    root, spec, plan, opt, module, arg = load(package)
    if limit:
        monkeypatch.setattr(G, "WEBNN_TENSOR_LIMIT", limit)
    constant = module.build_lm_head_graph(arg, opt, rows=rows)
    inputs = module.build_lm_head_graph(arg, opt, rows=rows, weight_mode="input")
    expected_parts = (3 if limit else 1) if module is G else 1
    assert (G.lm_head_parts(spec, opt) if module is G else 1) == expected_parts
    # the input form: no baked table, the table under the names of the constants, the same output
    assert not [c for c in inputs.constants.values() if c.external]
    externals = sorted(c.external for c in constant.constants.values() if c.external)
    assert sorted(n for n, s in inputs.inputs.items() if s.role == "weight") == externals
    assert len(externals) == 2 * expected_parts
    assert set(inputs.inputs) == {"final_hidden_states", *externals}
    for name in externals:
        c = next(c for c in constant.constants.values() if c.external == name)
        assert (inputs.inputs[name].dtype, tuple(inputs.inputs[name].shape)) == (c.dtype, tuple(c.shape))
    assert inputs.values[inputs.outputs["logits"]].shape == constant.values[constant.outputs["logits"]].shape == (1, rows, spec.vocab_padded)
    # the same logits, bit for bit, for the same table
    rng = np.random.default_rng(3)
    data = table(inputs, rng)
    hidden = (rng.standard_normal((1, rows, spec.hidden)) * 2).astype(np.float16)
    want = run(constant, {"final_hidden_states": hidden}, externals=data)["logits"]
    got = run(inputs, {"final_hidden_states": hidden, **data})["logits"]
    np.testing.assert_array_equal(got, want)
    assert np.isfinite(got.astype(np.float32)).all() and np.abs(want.astype(np.float32)).max() > 0.5


@pytest.mark.parametrize("limit", [None, 131072])
def test_one_set_of_tensors_serves_the_1_row_and_the_8_row_graph(limit, monkeypatch):
    """the shared-tensor idea in numpy: the table is created once and fed to both input graphs; row i of the 8-row graph equals the 1-row graph on row i and both equal the constant forms"""
    root, spec, plan, opt, module, arg = load("tiny-gemma4-package")
    if limit:
        monkeypatch.setattr(G, "WEBNN_TENSOR_LIMIT", limit)
    one, many = (module.build_lm_head_graph(arg, opt, rows=r, weight_mode="input") for r in (1, 8))
    assert {n: (s.dtype, tuple(s.shape)) for n, s in one.inputs.items() if s.role == "weight"} == {n: (s.dtype, tuple(s.shape)) for n, s in many.inputs.items() if s.role == "weight"}
    rng = np.random.default_rng(5)
    data = table(one, rng)   # ONE set
    hidden = (rng.standard_normal((1, 8, spec.hidden)) * 2).astype(np.float16)
    batch = run(many, {"final_hidden_states": hidden, **data})["logits"]
    const_one = module.build_lm_head_graph(arg, opt, rows=1)
    for i in range(8):
        single = run(one, {"final_hidden_states": hidden[:, [i]], **data})["logits"]
        np.testing.assert_allclose(batch[:, [i]].astype(np.float32), single.astype(np.float32), atol=2e-2)
        assert int(np.argmax(single)) == int(np.argmax(batch[0, i]))
        np.testing.assert_array_equal(single, run(const_one, {"final_hidden_states": hidden[:, [i]]}, externals=data)["logits"])
    # rewriting one tensor of the set changes what BOTH graphs read (no private copy inside either graph)
    scale0 = min(n for n in data if n.startswith("lm_head_scale"))   # lm_head_scale or lm_head_scale_0: the first part
    changed = {**data, scale0: (data[scale0].astype(np.float32) * 2).astype(np.float16)}
    for graph, h in ((one, hidden[:, [0]]), (many, hidden)):
        assert not np.array_equal(run(graph, {"final_hidden_states": h, **data})["logits"], run(graph, {"final_hidden_states": h, **changed})["logits"])


@pytest.mark.parametrize("rows", [1, 8])
def test_uint8_asymmetric_table_input_form(rows):
    """lm_head_format uint8-asym of the Qwen3-like builder: weight, zero point and scale are all inputs of the input form"""
    root, spec, plan, opt, module, arg = load("tiny-package")
    opt = D.with_options(opt, lm_head_format="uint8-asym")
    constant, inputs = module.build_lm_head_graph(arg, opt, rows=rows), module.build_lm_head_graph(arg, opt, rows=rows, weight_mode="input")
    assert sorted(n for n, s in inputs.inputs.items() if s.role == "weight") == ["lm_head_scale", "lm_head_weight", "lm_head_zero_point"]
    assert sorted(c.external for c in constant.constants.values() if c.external) == ["lm_head_scale", "lm_head_weight", "lm_head_zero_point"]
    rng = np.random.default_rng(7)
    data = table(inputs, rng)
    data["lm_head_zero_point"] = rng.integers(100, 150, inputs.inputs["lm_head_zero_point"].shape).astype(np.uint8)
    hidden = (rng.standard_normal((1, rows, spec.hidden)) * 2).astype(np.float16)
    np.testing.assert_array_equal(run(inputs, {"final_hidden_states": hidden, **data})["logits"], run(constant, {"final_hidden_states": hidden}, externals=data)["logits"])


@pytest.mark.parametrize("package", PACKAGES)
def test_default_graphs_are_unchanged(package):
    """weight_mode defaults to constant: the default graph is the explicit constant graph, and the 1-row one is the lm_head file the golden package carries (written before this option existed)"""
    root, spec, plan, opt, module, arg = load(package)
    for rows in (1, 8):
        default = serialize.dumps(module.build_lm_head_graph(arg, opt, rows=rows, name="lm_head"))
        assert default == serialize.dumps(module.build_lm_head_graph(arg, opt, rows=rows, weight_mode="constant", name="lm_head"))
        assert default != serialize.dumps(module.build_lm_head_graph(arg, opt, rows=rows, weight_mode="input", name="lm_head"))
    shipped = (root / plan["graphs"][plan["default_variant"]]["lm_head"]).read_text(encoding="utf-8")
    assert serialize.dumps(module.build_lm_head_graph(arg, opt, name="lm_head")) == shipped
    assert Q.build_lm_head_graph is G.build_lm_head_graph   # Qwen3.5 shares the Gemma 4 row-block lm_head


def test_bench_tool_writes_a_consistent_manifest(tmp_path):
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "tools" / "lm_head_mode_bench_graphs.py"
    tool = importlib.util.spec_from_file_location("lm_head_mode_bench_graphs", path)
    module = importlib.util.module_from_spec(tool)
    tool.loader.exec_module(module)
    manifest = module.build([GOLDEN / p for p in PACKAGES], tmp_path, [1, 8], None)
    assert manifest == json.loads((tmp_path / "lmheadmode.json").read_text(encoding="utf-8"))
    assert list(manifest["models"]) == PACKAGES
    for name, model in manifest["models"].items():
        assert model["matches_package_decode_lm_head"] is True   # the generated 1-row constant graph IS the package's decode lm_head
        assert sorted(model["graphs"]) == ["C1/constant", "C1/input", "C8/constant", "C8/input"]
        table_names = [t["name"] for t in model["table"]["tensors"]]
        for key, graph in model["graphs"].items():
            assert (tmp_path / graph["file"]).is_file()
            if graph["mode"] == "input":
                assert graph["externals"] == [] and graph["table_inputs"] == table_names
            else:
                assert graph["externals"] == sorted(table_names) and graph["table_inputs"] == []
            assert graph["outputs"] == [{"name": "logits", "shape": [1, graph["rows"], model["vocab"]], "dtype": "float16"}]
        assert model["table"]["bytes"] == sum(t["bytes"] for t in model["table"]["tensors"])
        assert [t["row_start"] for t in model["table"]["tensors"] if t["kind"] == "weight"] == [i * model["block_rows"] for i in range(model["parts"])]
    assert (tmp_path / "graphs" / "tiny-gemma4-package" / "lm_head_C8_input.json").read_bytes().count(b"\r") == 0   # LF
