"""The output table as graph INPUTS in Gemma 4 / Qwen3.5 packages (the session option lmHead 'input' of the runtime: one set of device tensors for the decode lm_head and the verify lm_head instead of a baked copy in
each): the compiler writes, per variant, the decode graph `lm_head_input` (1 row) and, for the verify graphs, `lm_head_input` per row count next to `lm_head`; the input graphs take the table under the names, shapes
and data types of the constants of the constant graphs; through the reference runners' own lm_head path (prefill, decode steps, verify passes) the input graph gives exactly the logits of the constant graph;
`rebuild-graphs` adds the graphs without touching the weights (and for Qwen3.5 not the image tower); Qwen3 / Aion packages are unchanged (no such key)."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from m2w import compile as C
from m2w.frontends.hf_llm import arch
from m2w.frontends.hf_llm.builders import decoder as D
from m2w.frontends.hf_llm.builders import gemma4 as G
from m2w.ir import serialize
from m2w.reference import gemma4_runner, qwen35_runner
from m2w.reference.gemma4_runner import Gemma4Runner
from m2w.reference.qwen35_runner import Qwen35Runner

REPO = Path(__file__).resolve().parents[2]
GOLDEN = REPO / "tests" / "golden"
FAMILIES = {"gemma4": GOLDEN / "tiny-gemma4-package", "qwen35": GOLDEN / "tiny-qwen35-package"}
STAGED = ["staged-r8-float32", "staged-r8-float16"]
MAX_LENGTH = 128


def plan_of(package: Path) -> dict:
    return json.loads((package / "plan.json").read_text(encoding="utf-8"))


def table_inputs(graph) -> dict:
    return {n: (s.dtype, tuple(s.shape)) for n, s in graph.inputs.items() if s.role == "weight"}


def table_externals(graph) -> dict:
    return {c.external: (c.dtype, tuple(c.shape)) for c in graph.constants.values() if c.external}


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_every_variant_has_the_decode_input_graph_next_to_the_constant_one(family):
    package = FAMILIES[family]
    plan = plan_of(package)
    for variant, table in plan["graphs"].items():
        assert table["lm_head_input"] == f"graphs/{variant}/lm_head_input.json" and table["lm_head"] == f"graphs/{variant}/lm_head.json"
        constant, inputs = serialize.load(package / table["lm_head"]), serialize.load(package / table["lm_head_input"])
        assert not table_externals(inputs) and table_inputs(inputs) == table_externals(constant) and table_inputs(inputs)   # the table comes in under the names / shapes / dtypes of the constants
        assert list(inputs.outputs) == list(constant.outputs) == ["logits"]
        assert inputs.inputs["final_hidden_states"].shape == constant.inputs["final_hidden_states"].shape == (1, 1, 128)
        assert all(not c.external for c in inputs.constants.values())   # nothing baked
        assert all(n.startswith("lm_head_") for n in table_inputs(inputs))


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_verify_entries_have_the_input_graph_per_row_count(family):
    package = FAMILIES[family]
    plan = plan_of(package)
    for variant in STAGED:
        for C_, entry in plan["graphs"][variant]["verify"][str(MAX_LENGTH)].items():
            constant, inputs = serialize.load(package / entry["lm_head"]), serialize.load(package / entry["lm_head_input"])
            assert entry["lm_head_input"] == f"graphs/{variant}/verify_lm_head_input_C{C_}.json"
            assert table_inputs(inputs) == table_externals(constant) == table_inputs(serialize.load(package / plan["graphs"][variant]["lm_head_input"]))   # the verify graph reads the very table of the decode graph
            assert inputs.inputs["final_hidden_states"].shape == (1, int(C_), 128) and not table_externals(inputs)
    for variant, table in plan["graphs"].items():   # variants without verify graphs only have the decode one
        assert ("verify" in table) == (variant in STAGED)


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_the_plans_validate_against_the_schema(family):
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((REPO / "spec" / "plan.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(plan_of(FAMILIES[family]), schema)
    assert "lm_head_input" in schema["properties"]["graphs"]["additionalProperties"]["properties"]


def test_qwen3_like_packages_are_unchanged():
    """Qwen3 / Aion: no decode lm_head_input (single-part table: measured NO-GO); the verify graphs keep their experimental lm_head_input"""
    plan = plan_of(GOLDEN / "tiny-package")
    assert all("lm_head_input" not in table for table in plan["graphs"].values())
    for variant in STAGED:
        assert all("lm_head_input" in entry for entry in plan["graphs"][variant]["verify"][str(MAX_LENGTH)].values())


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_the_input_graphs_are_what_the_builders_write(family):
    """the committed input graphs are the builders' weight_mode='input' graphs of the variant's options, and the default graphs are still the constant ones"""
    package = FAMILIES[family]
    plan, spec = plan_of(package), arch.ModelSpec.from_dict(json.loads((package / "model.json").read_text(encoding="utf-8")))
    module = G if family == "gemma4" else __import__("m2w.frontends.hf_llm.builders.qwen35", fromlist=["x"])
    base = D.GraphOptions(**{k: v for k, v in plan["profile"].items() if k in D.GraphOptions.__dataclass_fields__})
    for variant in plan["variants"]:
        opt = D.with_options(base, kv_style=variant["kv_style"], compute_type=variant["compute_type"], staging_rows=variant.get("staging_rows", base.staging_rows), scatter_index_type=variant.get("scatter_index_type", base.scatter_index_type))
        table = plan["graphs"][variant["id"]]
        assert (package / table["lm_head_input"]).read_text(encoding="utf-8") == serialize.dumps(module.build_lm_head_graph(spec, opt, weight_mode="input", name="lm_head_input"))
        assert (package / table["lm_head"]).read_text(encoding="utf-8") == serialize.dumps(module.build_lm_head_graph(spec, opt))


def test_the_table_split_into_parts_has_the_same_names_in_every_input_graph(tmp_path, monkeypatch):
    """a vocabulary whose table is cut into row blocks (the real shapes: 4): the decode and the verify input graphs have the inputs lm_head_weight_<i> / lm_head_scale_<i> that the constant graphs have as externals"""
    monkeypatch.setattr(G, "WEBNN_TENSOR_LIMIT", 131072)
    for family, fn in (("gemma4", C.write_graphs_gemma4), ("qwen35", C.write_graphs_qwen35)):
        package = FAMILIES[family]
        spec = arch.ModelSpec.from_dict(json.loads((package / "model.json").read_text(encoding="utf-8")))
        variants = [{"id": "staged-r8-float32", "kv_style": "staged", "staging_rows": 8, "compute_type": "float32"}]
        out = tmp_path / family
        table = fn(spec, D.GraphOptions(), out, variants, (MAX_LENGTH,), (16,), (1,), spec_verify_rows=(4, 8))["staged-r8-float32"]
        decode = table_externals(serialize.load(out / table["lm_head"]))
        assert len(decode) == 6 and "lm_head_weight_2" in decode and "lm_head_scale_0" in decode
        assert table_inputs(serialize.load(out / table["lm_head_input"])) == decode
        for C_ in ("4", "8"):
            entry = table["verify"][str(MAX_LENGTH)][C_]
            assert table_inputs(serialize.load(out / entry["lm_head_input"])) == table_externals(serialize.load(out / entry["lm_head"])) == decode


# ------------------------------------------------------------------------------------------- the same logits through the runners' lm_head path
def table_feeds(runner, graph) -> dict:
    """the table of the runner (its externals: the very bytes the constant graphs bake) under the input names of an input graph"""
    return {name: runner.externals[name] for name in table_inputs(graph)}


def compare_input_and_constant(monkeypatch, module, runner, input_graphs: dict, log: list):
    """every lm_head graph the runner runs (prefill's last chunk, decode steps, verify passes) is also run in its input form on the same hidden rows: the logits must be identical"""
    real = module.run

    def run(graph, feeds, externals=None):
        out = real(graph, feeds, externals=externals)
        if graph.name == "lm_head" or graph.name.startswith("verify_lm_head_C"):
            rows = feeds["final_hidden_states"].shape[1]
            twin = input_graphs[rows]
            got = real(twin, {**feeds, **table_feeds(runner, twin)})
            assert got["logits"].dtype == out["logits"].dtype and np.array_equal(got["logits"], out["logits"]), f"input form differs from the constant form for {rows} row(s)"
            log.append(rows)
        return out

    monkeypatch.setattr(module, "run", run)


@pytest.mark.parametrize("variant", STAGED)
def test_gemma4_runner_lm_head_path_gives_identical_logits_with_the_table_as_input(monkeypatch, variant):
    package = FAMILIES["gemma4"]
    spec, plan = arch.ModelSpec.from_dict(json.loads((package / "model.json").read_text(encoding="utf-8"))), plan_of(package)
    runner = Gemma4Runner.from_package(package, spec, variant=variant, max_length=MAX_LENGTH, chunk_sizes=[16], spec_rows=8)
    table = plan["graphs"][variant]
    twins = {1: serialize.load(package / table["lm_head_input"]), 8: serialize.load(package / table["verify"][str(MAX_LENGTH)]["8"]["lm_head_input"])}
    seen: list = []
    compare_input_and_constant(monkeypatch, gemma4_runner, runner, twins, seen)
    tokens = [int(t) for t in np.random.default_rng(3).integers(3, 280, 30)]
    runner.prefill(tokens)
    runner.step(40), runner.step(41)
    runner.verify(50, [51, 52, 53, 54, 55, 56, 57])
    assert seen.count(1) >= 3 and seen.count(8) == 1   # the prefill, two decode steps and one verify pass went through both forms


@pytest.mark.parametrize("variant", STAGED)
def test_qwen35_runner_lm_head_path_gives_identical_logits_with_the_table_as_input(monkeypatch, variant):
    package = FAMILIES["qwen35"]
    spec, plan = arch.ModelSpec.from_dict(json.loads((package / "model.json").read_text(encoding="utf-8"))), plan_of(package)
    runner = Qwen35Runner.from_package(package, spec, variant=variant, max_length=MAX_LENGTH, chunk_sizes=[16, 32], spec_rows=8)
    table = plan["graphs"][variant]
    twins = {1: serialize.load(package / table["lm_head_input"]), 8: serialize.load(package / table["verify"][str(MAX_LENGTH)]["8"]["lm_head_input"])}
    seen: list = []
    compare_input_and_constant(monkeypatch, qwen35_runner, runner, twins, seen)
    tokens = [int(t) for t in np.random.default_rng(4).integers(3, 280, 30)]
    runner.prefill(tokens)
    runner.step(40), runner.step(41)
    runner.verify(50, [51, 52, 53, 54, 55, 56, 57])
    assert seen.count(1) >= 3 and seen.count(8) == 1


# ------------------------------------------------------------------------------------------- rebuild-graphs
def digests(package: Path, sub: str) -> dict:
    return {str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((package / sub).rglob("*")) if p.is_file()}


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_rebuild_graphs_adds_the_input_graphs_to_an_older_package_without_touching_weights_or_the_image_tower(tmp_path, family):
    """a package built before (no lm_head_input anywhere) gets them from rebuild-graphs, keeps its verify rows, and weights / tokenizer / image tower graphs are byte for byte the same"""
    old = tmp_path / "pkg"
    shutil.copytree(FAMILIES[family], old)
    plan = plan_of(old)
    for table in plan["graphs"].values():   # make it look like an older package: no input graphs in the plan and none on disk
        table.pop("lm_head_input")
        for rows in table.get("verify", {}).values():
            for entry in rows.values():
                entry.pop("lm_head_input")
    (old / "plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8", newline="\n")
    for f in list((old / "graphs").rglob("*lm_head_input*.json")):
        f.unlink()
    assert not list((old / "graphs").rglob("*lm_head_input*"))
    weights, tokenizer, vision = digests(old, "weights"), digests(old, "tokenizer"), digests(old, "graphs/vision") if (old / "graphs" / "vision").exists() else {}
    stat = {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in (old / "weights").rglob("*") if p.is_file()}
    C.rebuild_graphs(old, progress=lambda m: None)
    rebuilt = plan_of(old)
    assert rebuilt == plan_of(FAMILIES[family])   # the same plan (and so the same files) as the committed golden package
    assert rebuilt["speculative"]["verify_rows"] == [4, 8]   # the verify rows are kept
    assert len(list((old / "graphs").rglob("lm_head_input.json"))) == len(rebuilt["graphs"]) and len(list((old / "graphs").rglob("verify_lm_head_input_C*.json"))) == 2 * 2
    assert digests(old, "weights") == weights and digests(old, "tokenizer") == tokenizer
    assert {p.name: (p.stat().st_size, p.stat().st_mtime_ns) for p in (old / "weights").rglob("*") if p.is_file()} == stat
    if family == "qwen35":
        assert vision and digests(old, "graphs/vision") == vision
    index = {f["path"]: f["sha256"] for f in json.loads((old / "m2w.json").read_text(encoding="utf-8"))["files"]}
    assert index == {f["path"]: f["sha256"] for f in json.loads((FAMILIES[family] / "m2w.json").read_text(encoding="utf-8"))["files"]}


def test_rebuild_with_other_verify_rows_keeps_the_input_graphs_in_step(tmp_path):
    package = tmp_path / "pkg"
    shutil.copytree(FAMILIES["gemma4"], package)
    C.rebuild_graphs(package, spec_verify_rows=(8,), progress=lambda m: None)
    plan = plan_of(package)
    for variant in STAGED:
        assert sorted(plan["graphs"][variant]["verify"][str(MAX_LENGTH)]) == ["8"] and "lm_head_input" in plan["graphs"][variant]["verify"][str(MAX_LENGTH)]["8"]
    assert not list((package / "graphs").rglob("verify_lm_head_input_C4.json"))   # no stale files
    C.rebuild_graphs(package, spec_verify_rows=(), progress=lambda m: None)
    plan = plan_of(package)
    assert all("verify" not in t and "lm_head_input" in t for t in plan["graphs"].values())   # without verify rows the decode input graphs stay
    assert not list((package / "graphs").rglob("verify_*"))
