"""Speculative decoding for Qwen3.5 (docs/superpowers/specs/2026-12-04-speculative-decoding-qwen35-design.md), compiler and reference side: the verify graphs the compiler writes (plan.speculative,
graphs.<variant>.verify, `m2w rebuild-graphs --spec-verify`; the weights and the image tower graphs stay as they were), what it refuses, the default graphs that must not change, and the reference runner
(Qwen35Runner: verify / commit with the re-run of the pass / generate_speculative) whose speculative greedy generation must equal the plain greedy one: with the states of the Gated DeltaNet layers read from
the current tensors, written to spare ones and swapped by the commit; at every accepted count 0 .. C - 1 (a re-run exactly when fewer rows than were fed are accepted), across flushes of the staging buffer,
with short drafts (padding rows), stop tokens and max_new_tokens inside a run, the next turn, regenerate / edit with the linear-state snapshots, and a prompt with a picture (non-zero rope delta).
The last section is option (a'): rerun="linear" (the second pass dispatches HEAD + the linear blocks only, from the inputs the first pass produced) against rerun="full" and sequential decode steps."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from m2w import cli
from m2w import compile as C
from m2w.frontends.hf_llm import arch
from m2w.frontends.hf_llm import vision as V
from m2w.frontends.hf_llm.builders import decoder as D
from m2w.frontends.hf_llm.builders import gemma4 as G
from m2w.frontends.hf_llm.builders import qwen35 as Q
from m2w.ir import serialize
from m2w.reference import protocol
from m2w.reference import qwen35_runner
from m2w.reference.qwen35_runner import Qwen35Runner

REPO = Path(__file__).resolve().parents[2]
GOLDEN = REPO / "tests" / "golden" / "tiny-qwen35-package"
SPEC = arch.ModelSpec.from_dict(json.loads((GOLDEN / "model.json").read_text(encoding="utf-8")))
PLAN = json.loads((GOLDEN / "plan.json").read_text(encoding="utf-8"))
MAX_LENGTH = 128
STAGED = ["staged-r8-float32", "staged-r8-float16"]
KINDS = ["full_attention", "linear_attention"]
START, END, PAD = (SPEC.vision[k] for k in ("vision_start_token_id", "vision_end_token_id", "image_token_id"))
GRID = (4, 4)   # patches: 4 image tokens (a 2 x 2 merge grid): rope positions advance by 2 for them, so rope_delta = -2


# ---------------------------------------------------------------------------------------------------- the compiler
def test_the_tiny_package_has_verify_graphs_for_its_staged_variants():
    spec = PLAN["speculative"]
    assert spec["method"] == "lookup" and spec["verify_rows"] == [4, 8] and spec["variants"] == STAGED
    assert spec["linear_core"] == {"4": "unrolled", "8": "chunk"}
    assert sorted(spec["controls"]) == ["conv_select", "valid_mask"]
    assert spec["controls"]["valid_mask"]["shape"] == [1, 1, "rows", 1] and spec["controls"]["conv_select"]["shape"] == [1, 3, "rows + 3", 1]
    assert "speculative" not in PLAN.get("recommended", {})   # off unless the caller asks
    for variant, table in PLAN["graphs"].items():
        assert ("verify" in table) == (variant in STAGED), variant
    assert sorted(PLAN["graphs"]["staged-r8-float32"]["decode"][str(MAX_LENGTH)]["blocks"]) == KINDS
    for variant in STAGED:
        by_rows = PLAN["graphs"][variant]["verify"][str(MAX_LENGTH)]
        assert sorted(by_rows) == ["4", "8"]
        for C_, entry in by_rows.items():
            assert set(entry) == {"head", "blocks", "tail", "lm_head", "lm_head_input", "linear_core"}   # single blocks: no block / block_groups; lm_head_input: the table as graph inputs (session option lmHead 'input')
            assert sorted(entry["blocks"]) == KINDS   # the kinds exactly as the decode plan names them
            assert entry["linear_core"] == spec["linear_core"][C_]
            assert all((GOLDEN / path).exists() for path in [entry["head"], entry["tail"], entry["lm_head"], *entry["blocks"].values()])
            assert entry["lm_head"] == f"graphs/{variant}/verify_lm_head_C{C_}.json"   # per variant and C, the same file for every cache length
            assert entry["lm_head_input"] == f"graphs/{variant}/verify_lm_head_input_C{C_}.json" and (GOLDEN / entry["lm_head_input"]).exists()


def test_the_plan_still_validates_against_the_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((REPO / "spec" / "plan.schema.json").read_text(encoding="utf-8"))
    jsonschema.validate(PLAN, schema)


def test_verify_graph_shapes_and_interfaces():
    P, R = MAX_LENGTH - 1, 8
    decode = PLAN["graphs"]["staged-r8-float32"]["decode"][str(MAX_LENGTH)]
    for C_ in (4, 8):
        entry = PLAN["graphs"]["staged-r8-float32"]["verify"][str(MAX_LENGTH)][str(C_)]
        head, tail, lm = (serialize.load(GOLDEN / entry[k]) for k in ("head", "tail", "lm_head"))
        assert head.inputs["hidden_states"].shape == (1, C_, SPEC.hidden) and SPEC.layer_kind(0) == "linear_attention"   # HEAD = layer 0, a linear layer: it carries the controls
        assert head.inputs["valid_mask"].shape == (1, 1, C_, 1) and head.inputs["conv_select"].shape == (1, 3, C_ + 3, 1) and "conv_perm" not in head.inputs
        assert tail.values[tail.outputs["final_hidden_states"]].shape == (1, C_, SPEC.hidden)   # ALL rows
        assert lm.inputs["final_hidden_states"].shape == (1, C_, SPEC.hidden) and lm.values[lm.outputs["logits"]].shape == (1, C_, SPEC.vocab_padded)
        for kind, path in entry["blocks"].items():
            block, one = serialize.load(GOLDEN / path), serialize.load(GOLDEN / decode["blocks"][kind])
            assert list(block.outputs) == list(one.outputs)   # the decode block with C rows
            if kind == "linear_attention":
                assert set(block.inputs) - set(one.inputs) == {"valid_mask", "conv_select"} and set(one.inputs) <= set(block.inputs)
                assert block.inputs["valid_mask"].shape == (1, 1, C_, 1) and block.inputs["conv_select"].shape == (1, 3, C_ + 3, 1)
                assert block.inputs["conv_state"].shape == one.inputs["conv_state"].shape   # the states do not grow with the rows
            else:
                assert set(block.inputs) == set(one.inputs)
                assert block.inputs["attention_mask"].shape == (1, 1, C_, P + R) and block.inputs["staging_key"].shape[2] == R
                assert block.inputs["staging_row_selector"].shape == (1, 1, R, C_) and block.values[block.outputs["updated_key"]].shape[2] == R   # the staging buffer comes back, the main cache is read-only


def test_the_linear_core_is_the_chunk_core_for_8_rows_and_the_unrolled_one_otherwise():
    assert [Q.verify_linear_core(c) for c in (2, 4, 7, 8, 12, 16, 17, 32)] == ["unrolled"] * 3 + ["chunk"] * 3 + ["unrolled"] * 2
    # the committed graphs are the ones of that core
    for C_ in (4, 8):
        opt = D.GraphOptions(kv_style="staged", compute_type="float32", staging_rows=8, staged_verify=True, verify_linear=Q.verify_linear_core(C_))
        written = serialize.load(GOLDEN / PLAN["graphs"]["staged-r8-float32"]["verify"][str(MAX_LENGTH)][str(C_)]["blocks"]["linear_attention"])
        other = D.with_options(opt, verify_linear="chunk" if opt.verify_linear == "unrolled" else "unrolled")
        make = lambda o: serialize.dumps(Q.build_block_graph(SPEC, o, "linear_attention", seq=C_, past_len=MAX_LENGTH - 1, name=written.name))   # noqa: E731
        assert make(opt) == serialize.dumps(written) and make(other) != serialize.dumps(written)


def test_the_verify_lm_head_binds_the_parts_of_the_decode_lm_head(tmp_path, monkeypatch):
    """a vocabulary whose table is cut into row blocks (the real one: 4): the verify lm_head has the same externals as the decode lm_head, lm_head_weight_<i> / lm_head_scale_<i>"""
    monkeypatch.setattr(G, "WEBNN_TENSOR_LIMIT", 131072)
    variants = [{"id": "staged-r8-float32", "kv_style": "staged", "staging_rows": 8, "compute_type": "float32"}]
    table = C.write_graphs_qwen35(SPEC, D.GraphOptions(), tmp_path, variants, (MAX_LENGTH,), (16,), (1,), spec_verify_rows=(4, 8))["staged-r8-float32"]
    externals = lambda path: sorted(c.external for c in serialize.load(tmp_path / path).constants.values() if c.external)   # noqa: E731
    decode_names = externals(table["lm_head"])
    assert len(decode_names) == 6 and "lm_head_weight_2" in decode_names and "lm_head_scale_0" in decode_names
    for C_ in ("4", "8"):
        assert externals(table["verify"][str(MAX_LENGTH)][C_]["lm_head"]) == decode_names


def test_verify_rows_leave_the_default_graphs_byte_identical(tmp_path):
    """the compiler with and without verify rows writes the same default graphs, and they are the committed ones of the golden package"""
    variants = [v for v in PLAN["variants"] if v["id"] in STAGED]
    opt = D.GraphOptions(**{k: v for k, v in PLAN["profile"].items() if k in D.GraphOptions.__dataclass_fields__})
    plain = C.write_graphs_qwen35(SPEC, opt, tmp_path / "plain", variants, (MAX_LENGTH,), (16, 32), (1, 2, 3, 5))
    with_verify = C.write_graphs_qwen35(SPEC, opt, tmp_path / "verify", variants, (MAX_LENGTH,), (16, 32), (1, 2, 3, 5), spec_verify_rows=(4, 8))
    for variant in STAGED:
        assert "verify" not in plain[variant] and set(with_verify[variant]) == set(plain[variant]) | {"verify"}
        assert {k: v for k, v in with_verify[variant].items() if k != "verify"} == plain[variant]
        assert with_verify[variant]["verify"] == PLAN["graphs"][variant]["verify"]
    default_files = sorted(p.relative_to(tmp_path / "plain") for p in (tmp_path / "plain").rglob("*.json"))
    assert default_files and all(not p.name.startswith("verify_") for p in default_files)
    for rel in default_files:
        written = (tmp_path / "plain" / rel).read_bytes()
        assert written == (tmp_path / "verify" / rel).read_bytes()
        assert written == (GOLDEN / rel).read_bytes(), rel
    verify_files = sorted(p.relative_to(tmp_path / "verify") for p in (tmp_path / "verify").rglob("verify_*.json"))
    assert verify_files and all((GOLDEN / rel).read_bytes() == (tmp_path / "verify" / rel).read_bytes() for rel in verify_files)   # the committed verify graphs are what the compiler writes today


REAL = REPO / "python" / "_out" / "qwen35-4b-vl-pkg"


@pytest.mark.skipif(not (REAL / "model.json").exists(), reason="the real Qwen3.5-4B package is not built here (only its model.json is read)")
def test_real_shapes_default_graphs_are_unchanged_and_verify_graphs_fit_them():
    """the default graphs of the real Qwen3.5-4B shapes keep their bytes (pinned digests: an intentional change of a builder updates them); the verify graphs of C = 4 / 8 have the real shapes"""
    spec = arch.ModelSpec.from_dict(json.loads((REAL / "model.json").read_text(encoding="utf-8")))
    opt, P = D.GraphOptions(kv_style="staged", compute_type="float32", staging_rows=64, **{k: v for k, v in json.loads((REAL / "plan.json").read_text())["profile"].items() if k in D.GraphOptions.__dataclass_fields__}), 1023
    digest = lambda g: hashlib.sha256(serialize.dumps(g).encode("utf-8")).hexdigest()[:16]   # noqa: E731
    got = {"head": digest(Q.build_head_graph(spec, opt, seq=1, past_len=P)), "tail": digest(Q.build_tail_graph(spec, opt, seq=1)), "lm_head": digest(Q.build_lm_head_graph(spec, opt)),
           "flush": digest(Q.build_flush_graph(spec, staging_rows=64, past_len=P)), "prefill_head": digest(Q.build_head_graph(spec, opt, seq=64, past_len=P)), "prefill_tail": digest(Q.build_tail_graph(spec, opt, seq=64))}
    for kind in KINDS:
        got["decode_" + kind] = digest(Q.build_block_graph(spec, opt, kind, seq=1, past_len=P))
        got["prefill_" + kind] = digest(Q.build_block_graph(spec, opt, kind, seq=64, past_len=P))
    assert got == REAL_DIGESTS
    for rows in (4, 8):
        vopt = D.with_options(opt, staged_verify=True, verify_linear=Q.verify_linear_core(rows))
        lm = Q.build_lm_head_graph(spec, vopt, rows=rows)
        assert Q.lm_head_parts(spec, opt) == 4 and sorted(c.external for c in lm.constants.values() if c.external) == sorted(f"lm_head_{k}_{i}" for k in ("weight", "scale") for i in range(4))
        assert lm.values[lm.outputs["logits"]].shape == (1, rows, spec.vocab_padded)
        full = Q.build_block_graph(spec, vopt, "full_attention", seq=rows, past_len=P)
        assert full.inputs["attention_mask"].shape == (1, 1, rows, P + 64)
        assert Q.build_block_graph(spec, vopt, "linear_attention", seq=rows, past_len=P).inputs["conv_select"].shape == (1, 3, rows + 3, 1)


REAL_DIGESTS = {
    "head": "f922acb76ebaad00", "tail": "f83e7e83b2d6e0af", "lm_head": "4e9ef60adac9a655", "flush": "48cb6b2f3d7fc793", "prefill_head": "49957634e52921cb", "prefill_tail": "53f701ed545a2de8",
    "decode_full_attention": "388d8909e211cc5e", "prefill_full_attention": "afeec2a460efa9b6", "decode_linear_attention": "786f79aee2fe8bbd", "prefill_linear_attention": "9b6a72df4ce64ef2"}


def test_the_compiler_accepts_qwen35_and_refuses_what_has_no_verify_graphs():
    opt = D.GraphOptions()
    staged = [{"id": "s", "kv_style": "staged", "staging_rows": 8, "compute_type": "float32"}]
    assert SPEC.builder == "qwen35" and C.check_spec_verify(SPEC, opt, staged, (128,), [8, 4, 8]) == (4, 8)
    assert C.check_spec_verify(SPEC, opt, staged, (128,), []) == ()
    with pytest.raises(ValueError, match="staging_rows >= 16"):
        C.check_spec_verify(SPEC, opt, staged, (128,), [16])
    with pytest.raises(ValueError, match="no staged variant"):
        C.check_spec_verify(SPEC, opt, [{"id": "o", "kv_style": "onehot", "compute_type": "float32"}], (128,), [4])
    with pytest.raises(ValueError, match="at least 2 rows"):
        C.check_spec_verify(SPEC, opt, staged, (128,), [1])
    with pytest.raises(ValueError, match="window"):
        C.check_spec_verify(SPEC, D.with_options(opt, sliding_cache="window"), staged, (128,), [4])
    with pytest.raises(ValueError, match="do not fit the smallest max length"):
        C.check_spec_verify(SPEC, opt, staged, (8,), [8])


@pytest.fixture(scope="module")
def rebuildable(tmp_path_factory):
    """a copy of the golden Qwen3.5 package (weights, image tower graphs and all; the tiny files)"""
    copy = tmp_path_factory.mktemp("qwen35_rebuild") / "pkg"
    shutil.copytree(GOLDEN, copy)
    return copy


def digests(package: Path, sub: str) -> dict:
    return {str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((package / sub).rglob("*")) if p.is_file()}


def test_rebuild_graphs_adds_keeps_and_removes_the_verify_graphs_without_touching_weights_or_the_image_tower(rebuildable, capsys):
    weights, vision, tokenizer = digests(rebuildable, "weights"), digests(rebuildable, "graphs/vision"), digests(rebuildable, "tokenizer")
    assert vision and PLAN["vision"]["presets"]   # the package has an image tower with its graphs
    assert cli.main(["rebuild-graphs", str(rebuildable), "--spec-verify"]) == 0   # no rows: remove
    plan = json.loads((rebuildable / "plan.json").read_text(encoding="utf-8"))
    assert "speculative" not in plan and all("verify" not in t for t in plan["graphs"].values())
    assert not list((rebuildable / "graphs").rglob("verify_*"))
    assert digests(rebuildable, "graphs/vision") == vision
    assert cli.main(["rebuild-graphs", str(rebuildable), "--spec-verify", "4", "8"]) == 0   # add
    plan = json.loads((rebuildable / "plan.json").read_text(encoding="utf-8"))
    assert plan["speculative"]["verify_rows"] == [4, 8] and plan["speculative"]["variants"] == STAGED
    assert plan == PLAN   # the same plan (and so the same files) as the committed golden package
    assert len(list((rebuildable / "graphs").rglob("verify_*"))) == 2 * 2 * (1 + 2 + 1 + 1 + 1)   # per staged variant and C: head, 2 kinds, tail, lm_head, lm_head_input
    index = {f["path"]: f["sha256"] for f in json.loads((rebuildable / "m2w.json").read_text(encoding="utf-8"))["files"]}
    assert index == {f["path"]: f["sha256"] for f in json.loads((GOLDEN / "m2w.json").read_text(encoding="utf-8"))["files"]}
    assert cli.main(["rebuild-graphs", str(rebuildable), "--blocks-per-graph", "1", "2"]) == 0   # not given: keep the verify graphs the package has
    assert json.loads((rebuildable / "plan.json").read_text(encoding="utf-8"))["speculative"]["verify_rows"] == [4, 8]
    assert cli.main(["rebuild-graphs", str(rebuildable), "--spec-verify", "8"]) == 0   # another set of rows
    plan = json.loads((rebuildable / "plan.json").read_text(encoding="utf-8"))
    assert plan["speculative"]["verify_rows"] == [8] and plan["speculative"]["linear_core"] == {"8": "chunk"}
    assert all(sorted(t["verify"][str(MAX_LENGTH)]) == ["8"] for v, t in plan["graphs"].items() if v in STAGED)
    assert digests(rebuildable, "weights") == weights and digests(rebuildable, "tokenizer") == tokenizer   # the weights are not touched
    assert digests(rebuildable, "graphs/vision") == vision   # the image tower graphs come back byte for byte
    assert json.loads((rebuildable / "plan.json").read_text(encoding="utf-8"))["vision"] == PLAN["vision"]
    capsys.readouterr()


def test_a_non_staged_package_is_refused_before_anything_is_written(tmp_path):
    copy = tmp_path / "pkg"
    shutil.copytree(GOLDEN, copy, ignore=shutil.ignore_patterns("graphs"))
    with pytest.raises(ValueError, match="staging_rows >= 16"):
        C.rebuild_graphs(copy, spec_verify_rows=(16,), progress=lambda m: None)   # the staged variants have 8 staging rows


def test_the_cli_help_says_qwen35_is_supported(capsys):
    with pytest.raises(SystemExit):
        cli.main(["rebuild-graphs", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    verify_help = text[text.index("--spec-verify [ROWS ...] also write"):].replace("- ", "-")   # argparse wraps at hyphens
    assert "Gemma 4 and Qwen3.5" in verify_help and "not Qwen3.5" not in verify_help


# ---------------------------------------------------------------------------------------------------- the reference runner
# the helpers below ask for the mode "full" unless a test says otherwise: the library's default is "linear" (see default_runner), and most tests here are about the full re-run
def package_runner(variant="staged-r8-float32", rows=8, group=1, rerun="full"):
    return Qwen35Runner.from_package(GOLDEN, SPEC, variant=variant, max_length=MAX_LENGTH, chunk_sizes=[16, 32], decode_group=group, spec_rows=rows, rerun=rerun)


def staged_runner(staging_rows, rows=8, compute="float32", rerun="full"):
    """graphs built from the options with a staging buffer that the package does not have (r16 / r32)"""
    opt = D.GraphOptions(**{k: v for k, v in PLAN["profile"].items() if k in D.GraphOptions.__dataclass_fields__})
    opt = D.with_options(opt, kv_style="staged", compute_type=compute, staging_rows=staging_rows)
    return Qwen35Runner(SPEC, GOLDEN / "weights", max_length=MAX_LENGTH, chunk_sizes=(16, 32), opt=opt, spec_rows=rows, rerun=rerun)


def prompts():
    """prompts whose greedy answers (48 tokens) have no near tie of the two best logits: the logits are float16 and the tiny random model has a small spread, so a flip by floating point noise (a position inside a
    batch of rows against a single row) would make a comparison of long answers flaky; these seeds keep a margin of at least 0.01 (several float16 steps)"""
    ids = lambda seed, n: [int(t) for t in np.random.default_rng(seed).integers(3, 300, n)]   # noqa: E731
    repeated, short = ids(21, 12), ids(19, 3)
    return {"random": ids(38, 30), "repeated": repeated * 3 + repeated[:5], "short": short * 2 + short[:2], "long": ids(15, 45)}   # long: chunks 16 / 32 with a padded last chunk


def f32(a):
    return np.asarray(a, np.float32)


def assert_same_states(a, b, atol=2e-2):
    """the linear-layer states of two runners (conv state and recurrent state of every Gated DeltaNet layer)"""
    assert a.conv.keys() == b.conv.keys() and a.rec.keys() == b.rec.keys() and len(a.conv) > 0
    for i in a.conv:
        np.testing.assert_allclose(f32(a.conv[i]), f32(b.conv[i]), atol=atol, rtol=atol, err_msg=f"conv state of layer {i}")
        np.testing.assert_allclose(f32(a.rec[i]), f32(b.rec[i]), atol=atol, rtol=atol, err_msg=f"recurrent state of layer {i}")


def assert_same_up_to_ties(plain, plain_logits, got, margin=0.03):
    """float16: a position inside a batch of rows is computed with other rounding than a single row, so an exact or near tie of the two best logits may flip: equal tokens, or the first difference is a near tie"""
    if plain == got:
        return
    i = next(i for i, (a, b) in enumerate(zip(plain, got)) if a != b)
    assert i < len(plain_logits) and abs(float(plain_logits[i][plain[i]] - plain_logits[i][got[i]])) < margin, (i, plain[i], got[i])


def assert_same_argmax(got, want, tol=0.02):
    """the same best token, or a tie (the two logits are within a few float16 steps: noise may decide)"""
    a, b = int(np.argmax(got)), int(np.argmax(want))
    assert a == b or abs(float(want[a] - want[b])) < tol, (a, b)


def test_the_tiny_model_has_both_kinds_of_layers_and_an_image_tower():
    assert {SPEC.layer_kind(i) for i in range(SPEC.num_layers)} == set(Q.KINDS) and SPEC.layer_kind(0) == "linear_attention"
    assert package_runner().vision is not None


def test_the_runner_refuses_what_has_no_verify_graphs():
    with pytest.raises(ValueError, match="staging buffer of at least"):
        staged_runner(8, rows=16)
    with pytest.raises(ValueError, match="staged KV protocol"):
        Qwen35Runner(SPEC, GOLDEN / "weights", max_length=MAX_LENGTH, chunk_sizes=(16,), opt=D.GraphOptions(kv_style="onehot"), spec_rows=4)
    with pytest.raises(ValueError, match="no verify graphs of 16 rows"):
        package_runner(rows=16)
    plain = Qwen35Runner.from_package(GOLDEN, SPEC, variant="staged-r8-float32", max_length=MAX_LENGTH, chunk_sizes=[16, 32])
    plain.prefill(prompts()["short"])
    with pytest.raises(ValueError, match="needs verify graphs"):
        plain.verify(5, [6])
    runner = package_runner(rows=4)
    runner.prefill(prompts()["short"])
    with pytest.raises(ValueError, match="pass of 5 rows needs verify graphs"):
        runner.verify(5, [6, 7, 8, 9])
    with pytest.raises(ValueError, match="without a verify"):
        runner.commit([5])
    runner.verify(5, [6, 7])
    with pytest.raises(ValueError, match="cannot commit 4 rows of a pass of 3"):
        runner.commit([5, 6, 7, 8])
    with pytest.raises(ValueError, match="cannot commit 0 rows"):
        runner.commit([])


@pytest.mark.parametrize("rows,filled_before", [(8, 0), (4, 3), (8, 5)])
def test_verify_rows_equal_sequential_decode_steps_and_stage_the_same_rows_and_states(rows, filled_before):
    """the C rows of a verify pass give the logits of C sequential decode steps, the same K / V rows in the staging buffers of the full attention layers and, after the commit, the same linear states"""
    tokens = prompts()["random"]
    seq = [11, 22, 33, 44, 55, 66, 77, 88][:rows]
    a, b = package_runner(rows=rows), package_runner(rows=rows)
    a.prefill(tokens), b.prefill(tokens)
    for t in range(filled_before):   # staging rows that are already there
        a.step(200 + t), b.step(200 + t)
    want = np.stack([a.step(t) for t in seq])
    got = b.verify(seq[0], seq[1:])
    assert got.shape == (rows, SPEC.vocab)
    for i in range(rows):
        assert_same_argmax(got[i], want[i])
        np.testing.assert_allclose(got[i], want[i], atol=2e-2, rtol=2e-2)
    b.commit(seq)
    assert (b.passes, b.reruns) == (1, 0)   # every row accepted: no second pass
    assert b.base + b.filled == a.base + a.filled and b.position == a.position and b.cache.tokens == a.cache.tokens   # (a verify pass that does not fit flushes the real rows first: base / filled can differ)
    assert_same_states(a, b)

    def logical(runner, layer, cache):   # the rows of the sequence: the main cache up to base, then the staging rows that are filled
        main, staging = (runner.k, runner.sk) if cache == "k" else (runner.v, runner.sv)
        return np.concatenate([main[layer][:, :, : runner.base], staging[layer][:, :, : runner.filled]], 2).astype(np.float32)

    for layer in a.k:
        for cache in ("k", "v"):
            np.testing.assert_allclose(logical(b, layer, cache)[:, :, len(tokens):], logical(a, layer, cache)[:, :, len(tokens):], atol=2e-2)
    next_a, next_b = a.step(99), b.step(99)   # decoding on goes the same way
    assert_same_argmax(next_b, next_a)
    np.testing.assert_allclose(next_a, next_b, atol=2e-2, rtol=2e-2)


def test_verify_reads_the_states_and_writes_spare_ones_and_is_repeatable():
    """nothing is committed by a pass: the state tensors are the ones from before, the pass can be asked again"""
    runner = package_runner()
    runner.prefill(prompts()["random"])
    before = ({i: v.copy() for i, v in runner.conv.items()}, {i: v.copy() for i, v in runner.rec.items()})
    conv_ids, rec_ids = dict(runner.conv), dict(runner.rec)
    first = runner.verify(5, [6, 7, 8])
    assert all(runner.conv[i] is conv_ids[i] and runner.rec[i] is rec_ids[i] for i in before[0])   # not replaced ...
    assert all(np.array_equal(runner.conv[i], before[0][i]) and np.array_equal(runner.rec[i], before[1][i]) for i in before[0])   # ... and not changed
    assert (runner.filled, runner.position) == (0, len(prompts()["random"]))
    np.testing.assert_array_equal(runner.verify(5, [6, 7, 8]), first)   # the same pass again: the same rows
    runner.commit([5, 6])
    assert not all(np.array_equal(runner.conv[i], before[0][i]) for i in before[0])   # the commit advanced the states


def sequential_states(tokens, seq, n, rows=8, variant="staged-r8-float32"):
    """a runner that fed the prompt and `n` tokens of seq with decode steps, and the logits of the next step (seq[n])"""
    runner = package_runner(variant, rows)
    runner.prefill(tokens)
    for t in seq[:n]:
        runner.step(t)
    return runner


@pytest.mark.parametrize("rows,valid", [(8, 8), (8, 5), (8, 2), (4, 4), (4, 3), (4, 2)])
@pytest.mark.parametrize("accepted", ["all", "every"])
def test_a_commit_of_n_rows_leaves_the_states_of_n_decode_steps(rows, valid, accepted):
    """verify of `valid` rows (the rest of the C rows is padding), commit of n = 1 .. valid rows: the states, the staging rows and the next logits are those of n decode steps. n < valid runs the pass again
    (exactly once), n = valid does not"""
    tokens = prompts()["random"]
    seq = [11, 22, 33, 44, 55, 66, 77, 88][:valid] + [99]
    for n in ([valid] if accepted == "all" else range(1, valid + 1)):
        want = sequential_states(tokens, seq, n, rows)
        runner = package_runner(rows=rows)
        runner.prefill(tokens)
        runner.verify(seq[0], seq[1:valid])
        runner.commit(seq[:n])
        assert (runner.passes, runner.reruns) == ((1, 0) if n == valid else (2, 1)), (valid, n)
        assert_same_states(want, runner)
        assert runner.position == want.position and runner.filled == want.filled and runner.cache.tokens == want.cache.tokens
        for layer in want.k:   # the staging rows of the accepted tokens
            np.testing.assert_allclose(f32(runner.sk[layer][:, :, :n]), f32(want.sk[layer][:, :, :n]), atol=2e-2)
        got, expected = runner.step(seq[n]), want.step(seq[n])
        assert_same_argmax(got, expected)
        np.testing.assert_allclose(got, expected, atol=2e-2, rtol=2e-2)


def test_states_of_the_prompt_snapshots_are_not_touched_by_a_speculative_round():
    runner = package_runner()
    runner.prefill(prompts()["long"])
    snapshots = {p: ({i: v.copy() for i, v in c.items()}, {i: v.copy() for i, v in r.items()}) for p, (c, r) in runner.snapshots.items()}
    assert snapshots
    runner.verify(5, [6, 7, 8])
    runner.commit([5, 6])
    runner.verify(7, [8, 9])
    runner.commit([7, 8, 9])
    for p, (c, r) in runner.snapshots.items():
        assert all(np.array_equal(c[i], snapshots[p][0][i]) and np.array_equal(r[i], snapshots[p][1][i]) for i in c)


@pytest.mark.parametrize("make", [package_runner, lambda: package_runner(group=3), lambda: package_runner(rows=4), lambda: staged_runner(32), lambda: staged_runner(16, rows=4)],
                         ids=["r8", "r8-groups", "r8-rows4", "r32", "r16-rows4"])
@pytest.mark.parametrize("name", ["random", "repeated", "short"])
def test_speculative_greedy_equals_plain_greedy(make, name):
    """the drafts of the lookup (ngram 1: the tiny model does not repeat long stretches) are mostly wrong, sometimes right: every accepted count happens"""
    tokens = prompts()[name]
    plain_runner = make()
    plain, _ = plain_runner.generate(tokens, 48)
    runner = make()
    got, stats = runner.generate_speculative(tokens, 48, ngram=1)
    assert got == plain
    assert stats["rounds"] > 0 and runner.cache.tokens == (tokens + plain)[: len(runner.cache.tokens)]   # only fed tokens are in the cache
    assert len(runner.cache.tokens) == len(tokens) + len(got) - 1                                          # the last token was never fed
    assert runner.passes == stats["rounds"] + runner.reruns
    assert_same_states(plain_runner, runner)   # the states after the whole answer are those of plain decoding: no drift


def oracle(prompt_length, answer, wrong_at, length=None):
    """a drafter that knows the plain greedy answer: it proposes the next tokens of it, but the token at index `wrong_at` of every draft is wrong (None: a perfect draft)"""
    def drafter(history, _ngram, max_draft):
        done = len(history) - prompt_length
        draft = list(answer[done:done + min(max_draft, length or max_draft)])
        if wrong_at is not None and wrong_at < len(draft):
            draft[wrong_at] = (draft[wrong_at] + 1) % SPEC.vocab
        return draft
    return drafter


def counting(runner):
    """record (rows fed, rows committed) of every round of a runner"""
    rounds, commit, verify = [], runner.commit, runner.verify
    seen = {}

    def verify_(token, draft):
        seen["fed"] = 1 + len(draft)
        return verify(token, draft)

    def commit_(fed):
        rounds.append((seen["fed"], len(fed)))
        return commit(fed)

    runner.verify, runner.commit = verify_, commit_
    return rounds


@pytest.mark.parametrize("make", [package_runner, lambda: staged_runner(32), lambda: package_runner(rows=4)], ids=["r8", "r32", "rows4"])
@pytest.mark.parametrize("wrong_at", [None, 0, 1, 2, 3, 4, 5, 6])
def test_a_rejection_at_every_row_position_gives_the_plain_tokens_and_reruns_exactly_when_rows_were_dropped(make, wrong_at):
    tokens = prompts()["random"]
    plain_runner = make()
    plain, _ = plain_runner.generate(tokens, 40)
    runner = make()
    if wrong_at is not None and wrong_at >= runner.spec_rows - 1:
        pytest.skip("the draft has no such row")
    rounds = counting(runner)
    got, stats = runner.generate_speculative(tokens, 40, drafter=oracle(len(tokens), plain, wrong_at))
    assert got == plain
    assert stats["rounds"] > 3 and len(rounds) == stats["rounds"]
    assert runner.reruns == sum(1 for fed, kept in rounds if kept < fed) and runner.passes == stats["rounds"] + runner.reruns   # a re-run exactly when n < rows fed
    if wrong_at is None:
        assert stats["accepted"] == stats["drafted"]   # every round accepts everything: tokens per round = rows (the last round may be cut by max_new_tokens)
        assert all(kept == fed for fed, kept in rounds[:-1])
    else:
        assert stats["accepted"] < stats["drafted"] and stats["accepted"] >= wrong_at * (stats["rounds"] - 1)   # each round accepts exactly the rows before the wrong one (but the last)
        assert all(kept == wrong_at + 1 for fed, kept in rounds[:-1]) and all(kept < fed for fed, kept in rounds[:-1])   # n = wrong_at + 1 rows of the pass, always fewer than were fed
    assert_same_states(plain_runner, runner)


@pytest.mark.parametrize("length", [1, 2, 5])
def test_short_drafts_use_padded_rows_and_partial_flushes(length):
    """drafts of 1 / 2 / 5 tokens (2 / 3 / 6 real rows of 8): the padding rows are not valid (valid_mask 0), the staging buffer fills in odd steps and is flushed partially (3 + 3 + 3 > 8, 2 + 2 ...)"""
    tokens = prompts()["random"]
    plain_runner = package_runner()
    plain, _ = plain_runner.generate(tokens, 40)
    runner = package_runner()
    rounds = counting(runner)
    got, stats = runner.generate_speculative(tokens, 40, drafter=oracle(len(tokens), plain, None, length))
    assert got == plain and stats["rounds"] > 3 and runner.base > len(tokens)
    assert runner.reruns <= 1 and all(fed == length + 1 for fed, _ in rounds[:-1])   # a pass whose rows are all accepted never runs again, however many padding rows it has
    assert_same_states(plain_runner, runner)


@pytest.mark.parametrize("max_new", [1, 2, 3, 5, 9, 17])
def test_max_new_tokens_cuts_exactly_inside_a_run(max_new):
    tokens = prompts()["repeated"]
    plain_runner = package_runner()
    plain, _ = plain_runner.generate(tokens, max_new)
    runner = package_runner()
    got, _ = runner.generate_speculative(tokens, max_new, drafter=oracle(len(tokens), package_runner().generate(tokens, 40)[0], None))
    assert got == plain and len(got) == max_new
    assert runner.cache.tokens == plain_runner.cache.tokens
    assert_same_states(plain_runner, runner)   # the rows past the cut were not committed: a re-run kept the states of the fed ones only


def test_a_stop_token_inside_an_accepted_run_ends_the_answer_there():
    tokens = prompts()["repeated"]
    plain, _ = package_runner().generate(tokens, 40)
    for position in (1, 3, 6, 11):
        stop = plain[position]
        want = plain[: plain.index(stop) + 1]
        runner = package_runner()
        got, _ = runner.generate_speculative(tokens, 40, eos={stop}, drafter=oracle(len(tokens), plain, None))
        assert got == want
        reference = package_runner()
        reference.generate(tokens, 40, eos={stop})
        assert runner.cache.tokens == reference.cache.tokens   # the stop token is not fed, exactly like the plain loop
        assert_same_states(reference, runner)


def test_the_cache_after_a_speculative_answer_is_reused_by_the_next_turn():
    tokens = prompts()["repeated"]
    runner = package_runner()
    plain_runner = package_runner()
    plain, _ = plain_runner.generate(tokens, 20)
    got, _ = runner.generate_speculative(tokens, 20, drafter=oracle(len(tokens), plain, 3))
    assert got == plain
    follow_up = tokens + got[:-1] + [11, 12, 13]
    fresh, fresh_logits = package_runner().generate(follow_up, 12)
    again, _ = runner.generate_speculative(follow_up, 12, drafter=oracle(len(follow_up), fresh, 2))
    assert_same_up_to_ties(fresh, fresh_logits, again)
    assert runner.reused == len(tokens) + len(got) - 1   # everything that was fed, nothing that was only drafted
    plain_again, _ = plain_runner.generate(follow_up, 12)
    assert plain_again == fresh and runner.reused == plain_runner.reused


def test_the_next_turn_after_a_speculative_answer_that_ended_with_a_rejected_draft():
    """the staging buffer holds rejected draft rows when the answer ends (a wrong draft in the last round): the next turn's roll-back flush must not let them leak into the answer"""
    tokens = prompts()["random"]
    plain, _ = package_runner().generate(tokens, 14)
    runner = package_runner()
    got, stats = runner.generate_speculative(tokens, 14, drafter=oracle(len(tokens), plain, 1))
    assert got == plain and stats["accepted"] < stats["drafted"]
    follow_up = tokens + got[:-1] + [21, 22]
    fresh, fresh_logits = package_runner().generate(follow_up, 16)
    again, _ = runner.generate_speculative(follow_up, 16, drafter=oracle(len(follow_up), fresh, 2))
    assert_same_up_to_ties(fresh, fresh_logits, again)


def snapshot_positions(runner):
    return sorted(runner.snapshots)


def test_regenerate_and_edit_with_state_snapshots_after_a_speculative_turn():
    """KV reuse after a speculative turn: regenerate (the same prompt: the linear states of the snapshot before the last chunk), edit the last message (the snapshot at the start of the last suffix) and
    continue: the same reuse and the same logits as after a plain turn, and the same answers"""
    turn1 = prompts()["long"]   # chunks 16 / 32: a padded last chunk
    plain_runner = package_runner()
    plain, _ = plain_runner.generate(turn1, 12)
    runner = package_runner()
    got, stats = runner.generate_speculative(turn1, 12, drafter=oracle(len(turn1), plain, 2))
    assert got == plain and stats["rounds"] > 1
    assert snapshot_positions(runner) == snapshot_positions(plain_runner)
    # regenerate
    again = runner.prefill(turn1)
    want = plain_runner.prefill(turn1)
    assert runner.reused == plain_runner.reused and runner.reused > 0
    np.testing.assert_allclose(again, want, atol=1e-3)
    full = package_runner().prefill(turn1, reuse=False)
    np.testing.assert_allclose(again, full, atol=2e-2, rtol=2e-2)
    fresh, fresh_logits = package_runner().generate(turn1, 10)
    answer2, _ = runner.generate_speculative(turn1, 10, drafter=oracle(len(turn1), fresh, 1))
    assert_same_up_to_ties(fresh, fresh_logits, answer2)
    # edit the last message: turn 2 = turn 1 + the answer + a user message, turn 3 changes the first token of the user message
    user = [31, 32, 33, 34, 35, 36, 37]
    runner2, plain2 = package_runner(), package_runner()
    plain_answer1, plain_logits1 = plain2.generate(turn1, 10)
    spec_answer1, _ = runner2.generate_speculative(turn1, 10, drafter=oracle(len(turn1), plain_answer1, 0))
    assert_same_up_to_ties(plain_answer1, plain_logits1, spec_answer1)
    turn2 = turn1 + plain_answer1[:-1] + user   # (the plain answer: a tie that flipped must not change the prompt of the two runners)
    plain_answer2, plain_logits2 = plain2.generate(turn2, 9)
    spec_answer2, _ = runner2.generate_speculative(turn2, 9, drafter=oracle(len(turn2), plain_answer2, 3))
    assert_same_up_to_ties(plain_answer2, plain_logits2, spec_answer2)
    assert runner2.reused == plain2.reused
    edited = turn1 + plain_answer1[:-1] + [(user[0] + 5) % 250 + 3] + user[1:] + plain_answer2[:2]
    got_logits, want_logits = runner2.prefill(edited), plain2.prefill(edited)
    assert runner2.reused == plain2.reused and runner2.reused > 0
    np.testing.assert_allclose(got_logits, want_logits, atol=1e-3)
    np.testing.assert_allclose(got_logits, package_runner().prefill(edited, reuse=False), atol=2e-2, rtol=2e-2)
    fresh, fresh_logits = package_runner().generate(edited, 8)
    tail, _ = runner2.generate_speculative(edited, 8, drafter=oracle(len(edited), fresh, None))
    assert_same_up_to_ties(fresh, fresh_logits, tail)


def test_float16_graphs_work_too():
    tokens = prompts()["repeated"]
    for make in (lambda: package_runner("staged-r8-float16"), lambda: staged_runner(16, rows=8, compute="float16")):
        plain, logits = make().generate(tokens, 24)
        for wrong_at in (None, 1, 4):
            got, stats = make().generate_speculative(tokens, 24, drafter=oracle(len(tokens), plain, wrong_at))
            assert stats["rounds"] > 1
            assert_same_up_to_ties(plain, logits, got)


def test_verify_logits_do_not_depend_on_the_padding_rows():
    """a short draft in graphs of 8 rows: the logits of the real rows are the ones of a pass with a different padding (the unused rows only repeat the last real row and are not valid)"""
    tokens = prompts()["random"]
    a, b = package_runner(rows=8), package_runner(rows=4)
    a.prefill(tokens), b.prefill(tokens)
    np.testing.assert_allclose(a.verify(9, [10, 11]), b.verify(9, [10, 11]), atol=2e-2, rtol=2e-2)
    a.commit([9, 10, 11]), b.commit([9, 10, 11])
    assert_same_states(a, b)   # the padding rows of the 8-row pass did not advance the states (a pass of 3 valid rows: conv_select picks rows 3 .. 5)


# ---------------------------------------------------------------------------------------------------- a picture in the prompt (rope delta)
def pixels(grid, seed=0):
    patch = SPEC.vision["patch_size"]
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((3, grid[0] * patch // 4 + 1, grid[1] * patch // 4 + 1))
    up = np.kron(base, np.ones((1, 4, 4)))[:, :grid[0] * patch, :grid[1] * patch]
    return np.clip(up * 0.5 + rng.standard_normal(up.shape) * 0.05, -1, 1).astype(np.float32)


def image(seed=0):
    patch = SPEC.vision["patch_size"]
    return V.patchify(pixels(GRID, seed), GRID[0], GRID[1], patch, SPEC.vision["temporal_patch_size"], SPEC.vision["merge_size"]).astype(np.float16), GRID


IMAGE_PROMPT = [4, 5, 6, 7, START, PAD, END, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18]   # the pad is expanded to the 4 image tokens of the grid


def test_a_prompt_with_a_picture_has_a_nonzero_rope_delta_and_speculation_equals_plain_decoding():
    patches = image(0)
    plain_runner = package_runner()
    plain, logits = plain_runner.generate(IMAGE_PROMPT, 36, images=[patches])
    assert plain_runner.rope_delta == -2   # the 4 image tokens take 2 positions: the text after them is shifted
    for wrong_at in (None, 0, 2, 5):
        runner = package_runner()
        got, stats = runner.generate_speculative(IMAGE_PROMPT, 36, drafter=oracle(len(IMAGE_PROMPT), plain, wrong_at), images=[patches])
        assert runner.rope_delta == -2 and stats["rounds"] > 3
        assert got == plain, wrong_at
        assert_same_states(plain_runner, runner)


def test_the_rope_positions_of_the_verify_rows_are_the_ones_of_decode_with_the_delta():
    """row i of a pass after a picture gets the rope table of decode position (position + rope_delta + i): the K rows it writes into the staging buffer equal those of decode steps"""
    patches = image(1)
    a, b = package_runner(), package_runner()
    a.prefill(IMAGE_PROMPT, images=[patches]), b.prefill(IMAGE_PROMPT, images=[patches])
    assert a.rope_delta != 0
    seq = [11, 22, 33, 44]
    for t in seq:
        a.step(t)
    b.verify(seq[0], seq[1:])
    b.commit(seq)
    for layer in a.k:
        np.testing.assert_allclose(f32(a.sk[layer][:, :, :4]), f32(b.sk[layer][:, :, :4]), atol=2e-2)   # a wrong rope position would rotate K differently
    wrong = package_runner()
    wrong.prefill(IMAGE_PROMPT, images=[patches])
    wrong.rope_delta = 0   # the same verify with the text positions instead of the multimodal ones
    wrong.verify(seq[0], seq[1:])
    wrong.commit(seq)
    assert any(not np.allclose(f32(a.sk[layer][:, :, :4]), f32(wrong.sk[layer][:, :, :4]), atol=2e-2) for layer in a.k)


def test_a_text_turn_after_a_picture_turn_with_the_option_on():
    patches = image(2)
    plain_runner, runner = package_runner(), package_runner()
    plain, _ = plain_runner.generate(IMAGE_PROMPT, 14, images=[patches])
    got, _ = runner.generate_speculative(IMAGE_PROMPT, 14, drafter=oracle(len(IMAGE_PROMPT), plain, 2), images=[patches])
    assert got == plain
    follow_up = IMAGE_PROMPT[:5] + [PAD] + IMAGE_PROMPT[6:] + got[:-1] + [21, 22, 23]   # the second turn repeats the picture (its tokens are in the cache) and adds text
    want, _ = plain_runner.generate(follow_up, 12, images=[patches])
    again, _ = runner.generate_speculative(follow_up, 12, drafter=oracle(len(follow_up), want, 1), images=[patches])
    assert again == want and runner.reused == plain_runner.reused > 0


def test_the_default_drafter_never_proposes_placeholder_tokens(monkeypatch):
    """a draft that holds an <|image_pad|> id is cut before it, a lookup whose n-gram holds one proposes nothing (the run of identical placeholders of a prompt with pictures matches itself)"""
    runner = package_runner()
    drafts = {"value": [7, PAD, 9]}
    monkeypatch.setattr(qwen35_runner.protocol, "lookup_draft", lambda history, n, max_draft: list(drafts["value"])[:max_draft])
    calls = []
    original = runner.verify
    runner.verify = lambda token, draft: (calls.append(list(draft)), original(token, draft))[1]
    runner.generate_speculative(prompts()["short"], 6)
    assert calls and all(draft == [7] for draft in calls)
    drafts["value"] = [PAD, PAD, PAD]
    _, stats = package_runner().generate_speculative(prompts()["short"], 6)
    assert stats["rounds"] == 0 and stats["drafted"] == 0 and stats["plain_steps"] == 5
    drafts["value"] = [5, 6]
    _, stats = package_runner().generate_speculative(prompts()["short"][:-3] + [PAD, PAD, PAD], 3)   # the 3-gram of the end holds a placeholder for the first two tokens: no draft, two plain steps
    assert stats["rounds"] == 0 and stats["plain_steps"] == 2


# ---------------------------------------------------------------------------------------------------- the tests bite
def run_state_equivalence(rows=8, valid=6, n=2):
    tokens = prompts()["random"]
    seq = [11, 22, 33, 44, 55, 66, 77, 88][:valid] + [99]
    want = sequential_states(tokens, seq, n, rows)
    runner = package_runner(rows=rows)
    runner.prefill(tokens)
    runner.verify(seq[0], seq[1:valid])
    runner.commit(seq[:n])
    assert_same_states(want, runner)
    got, expected = runner.step(seq[n]), want.step(seq[n])
    np.testing.assert_allclose(got, expected, atol=2e-2, rtol=2e-2)


def test_the_state_check_passes_on_the_real_runner():
    run_state_equivalence()


def test_mutant_a_commit_that_ignores_the_valid_mask_is_caught(monkeypatch):
    real = protocol.verify_controls

    def all_valid(C_, valid):
        out = real(C_, valid)
        out["valid_mask"] = real(C_, C_)["valid_mask"]   # every row counts for the recurrence, the pass has fed fewer
        return out

    monkeypatch.setattr(qwen35_runner.protocol, "verify_controls", all_valid)
    with pytest.raises(AssertionError):
        run_state_equivalence()


def test_mutant_a_wrong_conv_select_is_caught(monkeypatch):
    real = protocol.verify_controls

    def wrong(C_, valid):
        out = real(C_, valid)
        out["conv_select"] = real(C_, C_)["conv_select"]   # always the last three rows
        return out

    monkeypatch.setattr(qwen35_runner.protocol, "verify_controls", wrong)
    with pytest.raises(AssertionError):
        run_state_equivalence()


def test_mutant_a_commit_that_does_not_swap_the_states_is_caught(monkeypatch):
    commit = Qwen35Runner.commit

    def no_swap(self, fed):
        conv, rec = self.conv, self.rec
        commit(self, fed)
        self.conv, self.rec = conv, rec   # the old states stay

    monkeypatch.setattr(Qwen35Runner, "commit", no_swap)
    with pytest.raises(AssertionError):
        run_state_equivalence()


def test_mutant_a_commit_that_swaps_the_first_pass_instead_of_the_rerun_is_caught(monkeypatch):
    commit = Qwen35Runner.commit

    def first_pass(self, fed):
        self._pending = {**self._pending, "valid": len(fed)}   # pretend that all rows fed were accepted: the states of the first pass are swapped in
        commit(self, fed)

    monkeypatch.setattr(Qwen35Runner, "commit", first_pass)
    with pytest.raises(AssertionError):
        run_state_equivalence()


# ---------------------------------------------------------------------------------------------------- option (a'): the second pass over the linear layers only
LINEAR_BLOCKS = [i for i in range(1, SPEC.num_layers) if SPEC.layer_kind(i) == "linear_attention"]   # the blocks whose attention half is a Gated DeltaNet layer (the tiny model: 1, 3, 4)
LINEAR_RERUN = 1 + len(LINEAR_BLOCKS)   # HEAD (layer 0 is linear) + the linear blocks: 4 for the tiny model
FULL_RERUN = SPEC.num_layers            # HEAD + N - 1 blocks: 6


def linear_rerun_dispatches(layer_types):
    """the dispatches of a re-run of the mode linear: HEAD when layer 0 is linear + one block per linear layer 1 .. N - 1"""
    return int(layer_types[0] == "linear_attention") + sum(t == "linear_attention" for t in layer_types[1:])


def test_the_dispatch_count_of_a_linear_rerun_follows_the_layer_types():
    assert (linear_rerun_dispatches(SPEC.layer_types), LINEAR_RERUN, FULL_RERUN) == (4, 4, 6)   # tiny: layers L L F L L F
    assert linear_rerun_dispatches(["full_attention" if i % 4 == 3 else "linear_attention" for i in range(32)]) == 24   # Qwen3.5-4B: HEAD + 23 linear blocks (the full mode: 32)


def default_runner(variant="staged-r8-float32", rows=8):
    """a runner built WITHOUT the rerun option: what the library gives when nobody asks for a mode"""
    return Qwen35Runner.from_package(GOLDEN, SPEC, variant=variant, max_length=MAX_LENGTH, chunk_sizes=[16, 32], spec_rows=rows)


def test_the_rerun_mode_is_validated_and_defaults_to_linear():
    assert default_runner().rerun == "linear" and package_runner(rerun="linear").rerun == "linear" and package_runner().rerun == "full"   # package_runner() asks for the full mode (the tests above are about it)
    opt = D.with_options(D.GraphOptions(**{k: v for k, v in PLAN["profile"].items() if k in D.GraphOptions.__dataclass_fields__}), kv_style="staged", compute_type="float32", staging_rows=32)
    assert Qwen35Runner(SPEC, GOLDEN / "weights", max_length=MAX_LENGTH, chunk_sizes=(16, 32), opt=opt, spec_rows=8).rerun == "linear"   # the constructor too
    with pytest.raises(ValueError, match="rerun must be one of"):
        package_runner(rerun="partial")


def test_a_speculative_run_without_the_rerun_option_dispatches_the_linear_rerun_and_matches_the_full_mode():
    tokens = prompts()["repeated"]
    default, full = default_runner(), package_runner(rerun="full")
    got, stats = default.generate_speculative(tokens, 48, ngram=1)
    want, want_stats = full.generate_speculative(tokens, 48, ngram=1)
    assert got == want and stats == want_stats and default.reruns == full.reruns > 0
    assert default.rerun_dispatches == default.reruns * LINEAR_RERUN and full.rerun_dispatches == full.reruns * FULL_RERUN   # HEAD + the linear blocks, not HEAD + every block
    assert_identical_states(full, default)


def assert_identical_states(a, b):
    """bit for bit, not up to a tolerance: the conv state and the recurrent state of every Gated DeltaNet layer"""
    assert a.conv.keys() == b.conv.keys() and a.rec.keys() == b.rec.keys() and len(a.conv) > 0
    for i in a.conv:
        np.testing.assert_array_equal(a.conv[i], b.conv[i], err_msg=f"conv state of layer {i}")
        np.testing.assert_array_equal(a.rec[i], b.rec[i], err_msg=f"recurrent state of layer {i}")


@pytest.mark.parametrize("rows,valid", [(8, 8), (8, 5), (8, 2), (4, 4), (4, 3), (4, 2)])
@pytest.mark.parametrize("variant", ["staged-r8-float32", "staged-r8-float16"])
def test_a_linear_rerun_gives_the_states_logits_and_staging_rows_of_the_full_rerun_and_of_n_decode_steps(rows, valid, variant):
    """verify of `valid` rows, commit of n = 1 .. valid rows in both modes: identical states (bit for bit), identical next logits, identical staging rows of the accepted tokens, and the states of n sequential
    decode steps; a re-run happens for n < valid only and costs HEAD + the linear blocks (linear) / HEAD + every block (full)"""
    tokens = prompts()["random"]
    seq = [11, 22, 33, 44, 55, 66, 77, 88][:valid] + [99]
    for n in range(1, valid + 1):
        full, linear = package_runner(variant, rows), package_runner(variant, rows, rerun="linear")
        want = sequential_states(tokens, seq, n, rows, variant)
        for runner in (full, linear):
            runner.prefill(tokens)
            runner.verify(seq[0], seq[1:valid])
            runner.commit(seq[:n])
        again = n < valid
        assert (full.reruns, linear.reruns) == (int(again), int(again)) and (full.passes, linear.passes) == (1 + again, 1 + again), (valid, n)
        assert (full.rerun_dispatches, linear.rerun_dispatches) == ((FULL_RERUN, LINEAR_RERUN) if again else (0, 0)), (valid, n)
        assert_identical_states(full, linear)
        assert linear.position == want.position and linear.filled == want.filled and linear.cache.tokens == want.cache.tokens
        for layer in want.k:
            np.testing.assert_array_equal(linear.sk[layer][:, :, :n], full.sk[layer][:, :, :n])
            np.testing.assert_array_equal(linear.sv[layer][:, :, :n], full.sv[layer][:, :, :n])
        got_linear, got_full, expected = linear.step(seq[n]), full.step(seq[n]), want.step(seq[n])
        np.testing.assert_array_equal(got_linear, got_full)
        if variant.endswith("float32"):   # (float16: a position inside a batch of rows differs from a single row by more than the tolerance of these checks; the two modes still agree bit for bit)
            assert_same_states(want, linear)
            assert_same_argmax(got_linear, expected)
            np.testing.assert_allclose(got_linear, expected, atol=2e-2, rtol=2e-2)


def spy_on_run(monkeypatch):
    """every dispatch of the reference runner: (graph, the feeds, the outputs)"""
    real, log = qwen35_runner.run, []

    def spy(graph, feeds, **kwargs):
        out = real(graph, feeds, **kwargs)
        log.append((graph, feeds, out))
        return out

    monkeypatch.setattr(qwen35_runner, "run", spy)
    return log


@pytest.mark.parametrize("rows,valid,n", [(8, 8, 3), (8, 5, 4), (4, 4, 1)])
def test_the_linear_rerun_dispatches_head_and_the_linear_blocks_only_each_with_its_saved_inputs(monkeypatch, rows, valid, n):
    """the second pass: HEAD, then the linear blocks in layer order (the tiny model: blocks 1, 3, 4; block 3 contains the feed-forward half of the full attention layer 2); no full attention block, no tail, no
    lm_head. Every block gets the arrays the FIRST pass produced for it (the outputs of the dispatch before it in the first pass), HEAD the same hidden rows, all of them the controls of n rows and the old
    states; the outputs are the new states that are swapped in once"""
    tokens = prompts()["random"]
    seq = [11, 22, 33, 44, 55, 66, 77, 88][:valid]
    runner = package_runner(rows=rows, rerun="linear")
    runner.prefill(tokens)
    log = spy_on_run(monkeypatch)
    runner.verify(seq[0], seq[1:])
    first = list(log)
    verify = runner.g["verify"]
    assert [id(g) for g, _, _ in first] == [id(verify["head"]), *(id(verify["blocks"][SPEC.layer_kind(i + 1)]) for i in range(SPEC.num_layers - 1)), id(verify["tail"]), id(verify["lm_head"])]
    before = (dict(runner.conv), dict(runner.rec))
    del log[:]
    runner.commit(seq[:n])
    assert len(log) == LINEAR_RERUN == runner.rerun_dispatches
    assert [id(g) for g, _, _ in log] == [id(verify["head"])] + [id(verify["blocks"]["linear_attention"])] * len(LINEAR_BLOCKS)
    assert log[0][1]["hidden_states"] is first[0][1]["hidden_states"]
    for (_, feeds, _), layer in zip(log[1:], LINEAR_BLOCKS):   # in the first pass the block of layer L is first[L], fed with the outputs of first[L - 1]
        produced, keys = first[layer - 1][2], ("residual", "attention_output") if layer == 1 else ("next_residual", "next_attention_output")
        assert feeds["residual"] is produced[keys[0]] and feeds["attention_output"] is produced[keys[1]], layer
        assert feeds["residual"] is first[layer][1]["residual"] and feeds["attention_output"] is first[layer][1]["attention_output"], layer
    controls = protocol.verify_controls(rows, n)
    for (_, feeds, out), layer in zip(log, [0, *LINEAR_BLOCKS]):
        assert feeds["conv_state"] is before[0][layer] and feeds["recurrent_state"] is before[1][layer]   # the states from before the pass
        np.testing.assert_array_equal(feeds["valid_mask"], controls["valid_mask"])
        np.testing.assert_array_equal(feeds["conv_select"], controls["conv_select"])
        assert out["new_conv_state"] is runner.conv[layer] and out["new_recurrent_state"] is runner.rec[layer]   # swapped in once, exactly these arrays
        assert runner.conv[layer] is not before[0][layer]
    assert set(runner.conv) == set(before[0]) == {0, *LINEAR_BLOCKS}


def test_the_pass_keeps_the_inputs_of_every_linear_block():
    def saved_by(first):
        runner = package_runner(rows=4, rerun="linear")
        runner.prefill(prompts()["random"])
        runner.verify(first, [6, 7, 8])
        return runner._pending["saved"]

    saved = saved_by(5)
    assert sorted(saved) == LINEAR_BLOCKS and all(r.shape == a.shape == (1, 4, SPEC.hidden) for r, a in saved.values())   # per-block tensors of the C rows
    np.testing.assert_array_equal(saved_by(5)[3][0], saved[3][0])        # deterministic: the same pass saves the same inputs
    assert not np.array_equal(saved_by(9)[3][0], saved[3][0])            # another first token: other inputs


@pytest.mark.parametrize("make", [lambda rerun: package_runner(rerun=rerun), lambda rerun: package_runner(rows=4, rerun=rerun), lambda rerun: staged_runner(32, rerun=rerun), lambda rerun: package_runner("staged-r8-float16", rerun=rerun)],
                         ids=["r8", "rows4", "r32", "float16"])
@pytest.mark.parametrize("name", ["random", "repeated", "short"])
def test_speculative_greedy_with_a_linear_rerun_equals_plain_greedy_and_the_full_rerun(make, name):
    tokens = prompts()[name]
    plain_runner = make("full")
    plain, logits = plain_runner.generate(tokens, 48)
    runs = {}
    for rerun in ("full", "linear"):
        runner = make(rerun)
        got, stats = runner.generate_speculative(tokens, 48, ngram=1)
        assert_same_up_to_ties(plain, logits, got)
        assert stats["rounds"] > 0 and runner.passes == stats["rounds"] + runner.reruns
        assert runner.rerun_dispatches == runner.reruns * (LINEAR_RERUN if rerun == "linear" else FULL_RERUN)
        runs[rerun] = (runner, got, stats)
    (full, full_tokens, full_stats), (linear, linear_tokens, linear_stats) = runs["full"], runs["linear"]
    assert linear_tokens == full_tokens and linear_stats == full_stats and linear.reruns == full.reruns   # the same rounds, the same text
    assert linear.cache.tokens == full.cache.tokens
    assert_identical_states(full, linear)   # after the whole answer, bit for bit
    assert_same_states(plain_runner, linear)
    if full.reruns:
        assert linear.rerun_dispatches < full.rerun_dispatches


@pytest.mark.parametrize("wrong_at", [None, 0, 2, 5])
def test_a_rejection_at_a_row_with_the_linear_rerun_gives_the_plain_tokens_and_the_dispatches_of_the_rerun(wrong_at):
    tokens = prompts()["random"]
    plain_runner = package_runner()
    plain, _ = plain_runner.generate(tokens, 40)
    runner = package_runner(rerun="linear")
    rounds = counting(runner)
    got, stats = runner.generate_speculative(tokens, 40, drafter=oracle(len(tokens), plain, wrong_at))
    assert got == plain and stats["rounds"] > 3
    assert runner.reruns == sum(1 for fed, kept in rounds if kept < fed)
    assert runner.rerun_dispatches == runner.reruns * LINEAR_RERUN and runner.passes == stats["rounds"] + runner.reruns
    assert_same_states(plain_runner, runner)


def test_a_picture_in_the_prompt_with_the_linear_rerun():
    """the rope delta of the picture positions: the saved inputs of the linear blocks are those of rows with decode's positions"""
    patches = image(0)
    plain_runner = package_runner()
    plain, _ = plain_runner.generate(IMAGE_PROMPT, 36, images=[patches])
    for wrong_at in (None, 0, 2, 5):
        runner = package_runner(rerun="linear")
        got, stats = runner.generate_speculative(IMAGE_PROMPT, 36, drafter=oracle(len(IMAGE_PROMPT), plain, wrong_at), images=[patches])
        assert runner.rope_delta == -2 and stats["rounds"] > 3 and got == plain, wrong_at
        assert_same_states(plain_runner, runner)


def test_the_next_turn_regenerate_and_edit_after_a_speculative_turn_with_the_linear_rerun():
    """KV reuse after a turn whose rejected rounds were re-run over the linear layers only: the states the turn leaves are the ones the next turn continues from, the snapshots are those of a plain turn"""
    turn1 = prompts()["long"]
    plain_runner, runner = package_runner(), package_runner(rerun="linear")
    plain, _ = plain_runner.generate(turn1, 12)
    got, stats = runner.generate_speculative(turn1, 12, drafter=oracle(len(turn1), plain, 2))
    assert got == plain and stats["rounds"] > 1 and runner.reruns > 0
    assert snapshot_positions(runner) == snapshot_positions(plain_runner)
    assert_same_states(plain_runner, runner)
    follow_up = turn1 + got[:-1] + [31, 32, 33]
    fresh, fresh_logits = package_runner().generate(follow_up, 10)
    again, _ = runner.generate_speculative(follow_up, 10, drafter=oracle(len(follow_up), fresh, 1))
    assert_same_up_to_ties(fresh, fresh_logits, again)
    assert runner.reused == len(turn1) + len(got) - 1
    regenerated, want = runner.prefill(follow_up), plain_runner.prefill(follow_up, reuse=False)
    assert runner.reused > 0
    np.testing.assert_allclose(regenerated, want, atol=2e-2, rtol=2e-2)
    edited = turn1 + got[:-1] + [(31 + 5) % 250 + 3, 32, 33] + again[:2]
    np.testing.assert_allclose(runner.prefill(edited), package_runner().prefill(edited, reuse=False), atol=2e-2, rtol=2e-2)


def run_linear_rerun_equivalence(rows=8, valid=6, n=2, tamper=None):
    """two rounds in the mode linear (the second keeps n of `valid` rows): the states after them are those of the sequential decode steps. `tamper(saved, previous)` may change what the second pass saved
    (`previous` = what the first round saved) before the commit"""
    tokens = prompts()["random"]
    first_round, seq = [5, 6, 7, 8], [11, 22, 33, 44, 55, 66, 77, 88][:valid]
    runner = package_runner(rows=rows, rerun="linear")
    runner.prefill(tokens)
    runner.verify(first_round[0], first_round[1:])
    previous = dict(runner._pending["saved"])
    runner.commit(first_round)
    runner.verify(seq[0], seq[1:])
    if tamper:
        tamper(runner._pending["saved"], previous)
    runner.commit(seq[:n])
    want = sequential_states(tokens, first_round + seq + [99], len(first_round) + n, rows)
    assert_same_states(want, runner)
    np.testing.assert_allclose(runner.step(seq[n]), want.step(seq[n]), atol=2e-2, rtol=2e-2)


def test_the_linear_rerun_check_passes_on_the_real_runner():
    run_linear_rerun_equivalence()
    run_linear_rerun_equivalence(rows=4, valid=4, n=1)


def test_mutant_a_linear_block_re_run_with_the_inputs_of_the_previous_round_is_caught():
    def previous_round(saved, previous):
        saved[3] = previous[3]   # the block of layer 3 sees what it was fed one round earlier

    with pytest.raises(AssertionError):
        run_linear_rerun_equivalence(tamper=previous_round)


def test_mutant_a_linear_block_with_the_inputs_of_another_block_is_caught():
    def swapped(saved, _previous):
        saved[3], saved[4] = saved[4], saved[3]

    with pytest.raises(AssertionError):
        run_linear_rerun_equivalence(tamper=swapped)


def test_mutant_a_linear_rerun_that_forgets_a_linear_block_is_caught():
    def forgotten(saved, _previous):
        del saved[4]   # the runner has no inputs for the block of layer 4: it cannot rewrite that state

    with pytest.raises((AssertionError, KeyError)):
        run_linear_rerun_equivalence(tamper=forgotten)
