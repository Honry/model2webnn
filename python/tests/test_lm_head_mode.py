"""The lm_head with the output table as a graph INPUT (weight_mode="input", tools/lm_head_mode_bench_graphs.py, bench/raw/lmheadmode.html; a spike: no package and no runtime uses it): for 1 and for 8 rows the input form gives
exactly the logits of the constant form for the same table, with one block and with the table split into row blocks (Gemma 4 / Qwen3.5 builders), int8 and uint8-asymmetric tables, softcap included; the input form has no
baked constants and takes the table under the very names of the constants (so ONE set of tensors can be bound to the 1-row and the 8-row graph); the default graphs (weight_mode left out) are byte for byte what they were,
also against the lm_head files the golden packages already carry."""
import dataclasses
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


# ---- the parts split of the Qwen3-like lm_head (spike: Qwen3 / Aion with the table in n row blocks, python tools/lm_head_mode_bench_graphs.py `<package>@parts<n>`)

def close(got, want):
    """the same logits up to float32 accumulation order (a matmul over fewer rows may round the last float16 bit differently) and the same argmax"""
    np.testing.assert_allclose(got.astype(np.float32), want.astype(np.float32), atol=2e-2)
    assert (np.argmax(got, axis=-1) == np.argmax(want, axis=-1)).all()


def split_table(single: dict, blocks) -> dict:
    """the single-part table tensors (lm_head_weight / lm_head_scale / lm_head_zero_point) cut into the row blocks of the parts graph, under the names lm_head_<kind>_<i>"""
    out, start = {}, 0
    for i, rows in enumerate(blocks):
        for name, data in single.items():
            out[f"{name}_{i}"] = data[start:start + rows]
        start += rows
    return out


def tiny_dims(vocab: "int | None" = None):
    root, spec, plan, opt, module, arg = load("tiny-package")
    return spec, opt, (arg if vocab is None else dataclasses.replace(arg, vocab=vocab))


@pytest.mark.parametrize("vocab,parts,blocks", [(None, 2, [256, 128]), (None, 3, [128, 128, 128]), (301, 2, [151, 150]), (301, 3, [101, 101, 99]), (301, 4, [76, 76, 76, 73])])
@pytest.mark.parametrize("rows", [1, 8])
def test_parts_form_equals_the_single_part_form(vocab, parts, blocks, rows):
    """the table in `parts` row blocks (the last one smaller when the rows do not divide evenly): constant and input forms give the logits of today's single-part graph, 1 and 8 rows"""
    spec, opt, dims = tiny_dims(vocab)
    assert D.lm_head_row_blocks(dims.vocab, parts) == blocks and sum(blocks) == dims.vocab
    single_constant = D.build_lm_head_graph(dims, opt, rows=rows)
    constant = D.build_lm_head_graph(dims, opt, rows=rows, parts=parts)
    inputs = D.build_lm_head_graph(dims, opt, rows=rows, weight_mode="input", parts=parts)
    single_input = D.build_lm_head_graph(dims, opt, rows=rows, weight_mode="input")
    # names, shapes, dtypes of the Gemma 4 convention; nothing baked in the input form
    expected = [(f"lm_head_{kind}_{i}", dtype, (n, cols)) for i, n in enumerate(blocks) for kind, dtype, cols in (("weight", "int8", dims.hidden), ("scale", "float16", 1))]
    assert [(n, s.dtype, tuple(s.shape)) for n, s in inputs.inputs.items() if s.role == "weight"] == expected
    assert sorted(c.external for c in constant.constants.values() if c.external) == sorted(n for n, _, _ in expected)
    assert not [c for c in inputs.constants.values() if c.external]
    assert inputs.values[inputs.outputs["logits"]].shape == constant.values[constant.outputs["logits"]].shape == (1, rows, dims.vocab)
    rng = np.random.default_rng(11)
    single = table(single_input, rng)
    data = split_table(single, blocks)
    hidden = (rng.standard_normal((1, rows, dims.hidden)) * 2).astype(np.float16)
    want = run(single_constant, {"final_hidden_states": hidden}, externals=single)["logits"]
    close(run(constant, {"final_hidden_states": hidden}, externals=data)["logits"], want)
    close(run(inputs, {"final_hidden_states": hidden, **data})["logits"], want)
    assert np.abs(want.astype(np.float32)).max() > 0.5


@pytest.mark.parametrize("rows", [1, 8])
@pytest.mark.parametrize("parts", [2, 3])
def test_parts_form_uint8_asymmetric_zero_point(rows, parts):
    """uint8-asym: weight, zero point and scale of every block are inputs / externals of the same name scheme, and the logits equal the single-part graph (a non-trivial zero point per row)"""
    spec, opt, dims = tiny_dims(301)
    opt = D.with_options(opt, lm_head_format="uint8-asym")
    blocks = D.lm_head_row_blocks(dims.vocab, parts)
    constant, inputs = D.build_lm_head_graph(dims, opt, rows=rows, parts=parts), D.build_lm_head_graph(dims, opt, rows=rows, weight_mode="input", parts=parts)
    names = [f"lm_head_{k}_{i}" for i in range(parts) for k in ("weight", "zero_point", "scale")]
    assert [n for n, s in inputs.inputs.items() if s.role == "weight"] == names
    assert sorted(c.external for c in constant.constants.values() if c.external) == sorted(names)
    rng = np.random.default_rng(13)
    single = table(D.build_lm_head_graph(dims, opt, rows=rows, weight_mode="input"), rng)
    single["lm_head_zero_point"] = rng.integers(100, 150, single["lm_head_zero_point"].shape).astype(np.uint8)
    data = split_table(single, blocks)
    hidden = (rng.standard_normal((1, rows, dims.hidden)) * 2).astype(np.float16)
    want = run(D.build_lm_head_graph(dims, opt, rows=rows), {"final_hidden_states": hidden}, externals=single)["logits"]
    close(run(constant, {"final_hidden_states": hidden}, externals=data)["logits"], want)
    close(run(inputs, {"final_hidden_states": hidden, **data})["logits"], want)


def test_row_blocks_of_the_real_vocabularies():
    """Qwen3-4B (151936 rows) and Aion (200064) in 2 / 4 blocks: 128-row aligned, the first blocks equal, the last the rest"""
    assert D.lm_head_row_blocks(151936, 4) == [38016, 38016, 38016, 37888]
    assert D.lm_head_row_blocks(151936, 2) == [76032, 75904]
    assert D.lm_head_row_blocks(200064, 4) == [50048, 50048, 50048, 49920]
    assert D.lm_head_row_blocks(200064, 2) == [100096, 99968]
    assert D.lm_head_row_blocks(262144, 4) == [65536] * 4   # the Gemma 4 split: the same rule gives its blocks
    for vocab in (151936, 200064):
        for parts in (2, 3, 4, 5, 8):
            blocks = D.lm_head_row_blocks(vocab, parts)
            assert len(blocks) == parts and sum(blocks) == vocab and all(b % 128 == 0 and b > 0 for b in blocks)
    for bad in (0, 1000):
        with pytest.raises(ValueError):
            D.lm_head_row_blocks(384, bad)


def test_parts_default_graphs_are_byte_identical():
    """parts None / 1 is the graph of today for every default decoder lm_head (1 and 8 rows, input and constant, both table formats), the graph files of the golden packages and (when present, read only) of the real Qwen3 / Aion packages"""
    for package in ("tiny-package", "tiny-window-package"):
        root, spec, plan, opt, module, arg = load(package)
        for fmt in ("int8-sym", "uint8-asym"):
            opt2 = D.with_options(opt, lm_head_format=fmt)
            for rows in (1, 8):
                for mode in ("constant", "input"):
                    default = serialize.dumps(D.build_lm_head_graph(arg, opt2, rows=rows, weight_mode=mode, name="lm_head"))
                    assert default == serialize.dumps(D.build_lm_head_graph(arg, opt2, rows=rows, weight_mode=mode, name="lm_head", parts=None))
                    assert default == serialize.dumps(D.build_lm_head_graph(arg, opt2, rows=rows, weight_mode=mode, name="lm_head", parts=1))
                    assert default != serialize.dumps(D.build_lm_head_graph(arg, opt2, rows=rows, weight_mode=mode, name="lm_head", parts=2))
        shipped = (root / plan["graphs"][plan["default_variant"]]["lm_head"]).read_text(encoding="utf-8")
        assert serialize.dumps(D.build_lm_head_graph(arg, opt, name="lm_head", parts=None)) == shipped
    out_root = Path(__file__).resolve().parents[1] / "_out"
    for package in ("qwen3-4b-pkg-i8", "aion-2.3b-i8"):
        root = out_root / package
        if not (root / "plan.json").exists():
            continue
        spec = arch.ModelSpec.from_dict(json.loads((root / "model.json").read_text(encoding="utf-8")))
        plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
        variant = next(v for v in plan["variants"] if v["id"] == plan["default_variant"])
        base = D.GraphOptions(**{k: v for k, v in plan["profile"].items() if k in D.GraphOptions.__dataclass_fields__})
        opt = D.with_options(base, kv_style=variant["kv_style"], compute_type=variant["compute_type"], staging_rows=variant.get("staging_rows", base.staging_rows))
        shipped = (root / plan["graphs"][plan["default_variant"]]["lm_head"]).read_text(encoding="utf-8")
        assert serialize.dumps(D.build_lm_head_graph(spec.decoder_dims(), opt, name="lm_head")) == shipped
        assert serialize.dumps(D.build_lm_head_graph(spec.decoder_dims(), opt, name="lm_head", parts=None)) == shipped


def test_bench_tool_parts_variants(tmp_path):
    import importlib.util
    path = Path(__file__).resolve().parents[1] / "tools" / "lm_head_mode_bench_graphs.py"
    tool = importlib.util.spec_from_file_location("lm_head_mode_bench_graphs", path)
    module = importlib.util.module_from_spec(tool)
    tool.loader.exec_module(module)
    manifest = module.build([GOLDEN / "tiny-package", GOLDEN / "tiny-gemma4-package"], tmp_path, [1, 8], None, [2, 3, 4])
    assert list(manifest["models"]) == ["tiny-package", "tiny-package@parts2", "tiny-package@parts3", "tiny-gemma4-package"]   # 4 parts do not fit 384 rows (3 x 128): skipped; Gemma 4 has none
    plain = manifest["models"]["tiny-package"]
    assert sorted(plain["graphs"]) == ["C1/constant", "C1/input", "C8/constant", "C8/input"] and "base_table" not in plain and plain["package"] == "tiny-package"
    for n, blocks in ((2, [256, 128]), (3, [128, 128, 128])):
        model = manifest["models"][f"tiny-package@parts{n}"]
        assert model["package"] == f"tiny-package@parts{n}" and model["source_package"] == "tiny-package" and model["parts"] == n and model["block_rows_list"] == blocks and model["block_rows"] == blocks[0]
        assert sorted(model["graphs"]) == ["C1/base", "C1/constant", "C1/input", "C8/base", "C8/constant", "C8/input"]
        assert model["matches_package_decode_lm_head"] is True
        weights = [t for t in model["table"]["tensors"] if t["kind"] == "weight"]
        assert [t["shape"][0] for t in weights] == blocks and [t["row_start"] for t in weights] == [sum(blocks[:i]) for i in range(n)]
        assert [t["row_start"] for t in model["table"]["tensors"] if t["kind"] == "scale"] == [t["row_start"] for t in weights]
        assert [t["name"] for t in model["base_table"]["tensors"]] == ["lm_head_weight", "lm_head_scale"] and model["base_table"]["bytes"] == model["table"]["bytes"]
        for rows in (1, 8):
            base = model["graphs"][f"C{rows}/base"]
            # the baseline is today's single-part constant graph, the same bytes as the plain model's constant graph (but for the graph name)
            assert base["externals"] == ["lm_head_scale", "lm_head_weight"] and base["table_inputs"] == []
            assert (tmp_path / base["file"]).read_bytes() == (tmp_path / plain["graphs"][f"C{rows}/constant"]["file"]).read_bytes().replace(b"lm_head_C%d_constant" % rows, b"lm_head_C%d_base" % rows)
            assert model["graphs"][f"C{rows}/input"]["table_inputs"] == [t["name"] for t in model["table"]["tensors"]]
            assert model["graphs"][f"C{rows}/constant"]["externals"] == sorted(t["name"] for t in model["table"]["tensors"])
            assert model["graphs"][f"C{rows}/input"]["outputs"] == [{"name": "logits", "shape": [1, rows, 384], "dtype": "float16"}]
        for graph in model["graphs"].values():
            assert (tmp_path / graph["file"]).read_bytes().count(b"\r") == 0   # LF
    assert manifest == json.loads((tmp_path / "lmheadmode.json").read_text(encoding="utf-8"))
    assert module.build([GOLDEN / "tiny-package"], tmp_path / "plain", [1, 8], None)["models"].keys() == {"tiny-package"}   # no variants by default
