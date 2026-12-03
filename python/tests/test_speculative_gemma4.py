"""Speculative decoding for Gemma 4 (docs/superpowers/specs/2026-12-03-speculative-decoding-gemma4-design.md), compiler and reference side: the verify graphs the compiler writes (plan.speculative, graphs.<variant>.verify,
`m2w rebuild-graphs --spec-verify`), what it refuses, the default graphs that must not change, and the reference runner (Gemma4Runner: verify / commit / partial flush / generate_speculative) whose speculative
greedy generation must equal the plain greedy one: across flushes of the staging buffer, with the shared-KV kinds, drafts that hit and drafts that miss at every row, stop tokens and max_new_tokens inside a run,
and the cache of the next turn."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from m2w import cli
from m2w import compile as C
from m2w.frontends.hf_llm import arch
from m2w.frontends.hf_llm.builders import decoder as D
from m2w.frontends.hf_llm.builders import gemma4 as G
from m2w.ir import serialize
from m2w.reference import protocol
from m2w.reference.gemma4_runner import Gemma4Runner

REPO = Path(__file__).resolve().parents[2]
GOLDEN = REPO / "tests" / "golden" / "tiny-gemma4-package"
SPEC = arch.ModelSpec.from_dict(json.loads((GOLDEN / "model.json").read_text(encoding="utf-8")))
PLAN = json.loads((GOLDEN / "plan.json").read_text(encoding="utf-8"))
MAX_LENGTH = 128
STAGED = ["staged-r8-float32", "staged-r8-float16"]


# ---------------------------------------------------------------------------------------------------- the compiler
def test_the_tiny_package_has_verify_graphs_for_its_staged_variants():
    spec = PLAN["speculative"]
    assert spec["method"] == "lookup" and spec["verify_rows"] == [4, 8] and spec["variants"] == STAGED
    assert "speculative" not in PLAN.get("recommended", {})   # off unless the caller asks
    for variant, table in PLAN["graphs"].items():
        assert ("verify" in table) == (variant in STAGED), variant
    kinds = sorted(PLAN["graphs"]["staged-r8-float32"]["decode"][str(MAX_LENGTH)]["blocks"])
    assert kinds == ["full_attention_own", "full_attention_shared", "sliding_attention_own", "sliding_attention_shared"]
    for variant in STAGED:
        by_rows = PLAN["graphs"][variant]["verify"][str(MAX_LENGTH)]
        assert sorted(by_rows) == ["4", "8"]
        for C_, entry in by_rows.items():
            assert set(entry) == {"head", "blocks", "tail", "lm_head"}   # blocks (kind -> graph) in place of block / block_groups; no lm_head_input experiment
            assert sorted(entry["blocks"]) == kinds   # the kinds exactly as the decode plan names them
            assert all((GOLDEN / path).exists() for path in [entry["head"], entry["tail"], entry["lm_head"], *entry["blocks"].values()])
            assert entry["lm_head"] == f"graphs/{variant}/verify_lm_head_C{C_}.json"   # per variant and C, the same file for every cache length


def test_verify_graph_shapes_and_interfaces():
    entry = PLAN["graphs"]["staged-r8-float32"]["verify"][str(MAX_LENGTH)]["4"]
    decode = PLAN["graphs"]["staged-r8-float32"]["decode"][str(MAX_LENGTH)]
    P, R, C_ = MAX_LENGTH - 1, 8, 4
    head, tail, lm = (serialize.load(GOLDEN / entry[k]) for k in ("head", "tail", "lm_head"))
    assert head.inputs["hidden_states"].shape == (1, C_, SPEC.hidden) and head.inputs["ple_token"].shape == (1, C_, SPEC.num_layers * SPEC.ple_dim)
    assert tail.values[tail.outputs["final_hidden_states"]].shape == (1, C_, SPEC.hidden)
    assert lm.inputs["final_hidden_states"].shape == (1, C_, SPEC.hidden) and lm.values[lm.outputs["logits"]].shape == (1, C_, SPEC.vocab_padded)
    for kind, path in entry["blocks"].items():
        block, one = serialize.load(GOLDEN / path), serialize.load(GOLDEN / decode["blocks"][kind])
        assert block.inputs["attention_mask"].shape == (1, 1, C_, P + R) and block.inputs["staging_key"].shape[2] == R   # a shared kind: its producer's main cache + staging buffer
        assert set(block.inputs) == set(one.inputs) and list(block.outputs) == list(one.outputs)   # the decode block with C rows
        assert ("staging_row_selector" in block.inputs) == (not G.kind_shared(kind))
        if not G.kind_shared(kind):
            assert block.inputs["staging_row_selector"].shape == (1, 1, R, C_) and block.values[block.outputs["updated_key"]].shape[2] == R   # the staging buffer comes back, the main cache is read-only


def test_the_verify_lm_head_binds_the_parts_of_the_decode_lm_head(tmp_path, monkeypatch):
    """a vocabulary whose table is cut into row blocks (the real one: 4): the verify lm_head has the same externals as the decode lm_head, lm_head_weight_<i> / lm_head_scale_<i>"""
    monkeypatch.setattr(G, "WEBNN_TENSOR_LIMIT", 131072)
    variants = [{"id": "staged-r8-float32", "kv_style": "staged", "staging_rows": 8, "compute_type": "float32"}]
    table = C.write_graphs_gemma4(SPEC, D.GraphOptions(), tmp_path, variants, (MAX_LENGTH,), (16,), (1,), spec_verify_rows=(4, 8))["staged-r8-float32"]
    externals = lambda path: sorted(c.external for c in serialize.load(tmp_path / path).constants.values() if c.external)   # noqa: E731
    decode_names = externals(table["lm_head"])
    assert len(decode_names) == 6 and "lm_head_weight_2" in decode_names and "lm_head_scale_0" in decode_names
    for C_ in ("4", "8"):
        assert externals(table["verify"][str(MAX_LENGTH)][C_]["lm_head"]) == decode_names


def test_real_e4b_shapes_default_graphs_are_unchanged_and_verify_graphs_fit_them():
    """the default graphs of the real E4B shapes (the config fixture) keep their bytes (pinned digests: an intentional change of a builder updates them); the verify graphs of C = 8 have the real shapes"""
    fixtures = Path(__file__).parent / "fixtures"
    spec = arch.spec_from_config(json.loads((fixtures / "gemma4_e4b_config.json").read_text()), json.loads((fixtures / "gemma4_e4b_generation_config.json").read_text()))
    opt, P = D.GraphOptions(kv_style="staged", compute_type="float32", staging_rows=64), 1023
    digest = lambda g: hashlib.sha256(serialize.dumps(g).encode("utf-8")).hexdigest()[:16]   # noqa: E731
    got = {"head": digest(G.build_head_graph(spec, opt, seq=1, past_len=P)), "tail": digest(G.build_tail_graph(spec, opt, seq=1)), "lm_head": digest(G.build_lm_head_graph(spec, opt)),
           "prefill_head": digest(G.build_head_graph(spec, opt, seq=64, past_len=P)), "prefill_tail": digest(G.build_tail_graph(spec, opt, seq=64))}
    for kind in G.KINDS:
        got["decode_" + kind] = digest(G.build_block_graph(spec, opt, kind, seq=1, past_len=P))
        got["prefill_" + kind] = digest(G.build_block_graph(spec, opt, kind, seq=64, past_len=P))
    assert got == {
        "head": "b788f6fe730e1aea", "tail": "2744dda8590364a5", "lm_head": "b374b267c690283c", "prefill_head": "6f7f8bc71ae5783e", "prefill_tail": "dbf81a5cc0f12f23",
        "decode_sliding_attention_own": "14189cfa3f6347a5", "prefill_sliding_attention_own": "86b64e7dd84ee66f", "decode_full_attention_own": "6ebbaca7df715967",
        "prefill_full_attention_own": "a71a67ec608b1ee6", "decode_sliding_attention_shared": "729f6415bba69f63", "prefill_sliding_attention_shared": "fc7023d0ab63fbe5",
        "decode_full_attention_shared": "93ab248cc4506dd8", "prefill_full_attention_shared": "80242fa03aebb710"}
    verify = D.with_options(opt, staged_verify=True)
    lm = G.build_lm_head_graph(spec, verify, rows=8)
    assert G.lm_head_parts(spec, opt) == 4 and sorted(c.external for c in lm.constants.values() if c.external) == sorted(f"lm_head_{k}_{i}" for k in ("weight", "scale") for i in range(4))
    assert lm.values[lm.outputs["logits"]].shape == (1, 8, spec.vocab_padded)
    for kind in G.KINDS:
        block = G.build_block_graph(spec, verify, kind, seq=8, past_len=P)
        assert block.inputs["attention_mask"].shape == (1, 1, 8, P + 64)


def test_verify_rows_leave_the_default_graphs_byte_identical(tmp_path):
    """the compiler with and without verify rows writes the same default graphs, and they are the committed ones of the golden package"""
    variants = [v for v in PLAN["variants"] if v["id"] in STAGED]
    opt = D.GraphOptions(**{k: v for k, v in PLAN["profile"].items() if k in D.GraphOptions.__dataclass_fields__})
    args = (SPEC, opt)
    plain = C.write_graphs_gemma4(*args, tmp_path / "plain", variants, (MAX_LENGTH,), (8, 16), (1, 3))
    with_verify = C.write_graphs_gemma4(*args, tmp_path / "verify", variants, (MAX_LENGTH,), (8, 16), (1, 3), spec_verify_rows=(4, 8))
    for variant in STAGED:
        assert "verify" not in plain[variant] and set(with_verify[variant]) == set(plain[variant]) | {"verify"}
        assert {k: v for k, v in with_verify[variant].items() if k != "verify"} == plain[variant]
    default_files = sorted(p.relative_to(tmp_path / "plain") for p in (tmp_path / "plain").rglob("*.json"))
    assert default_files and all(not p.name.startswith("verify_") for p in default_files)
    for rel in default_files:
        written = (tmp_path / "plain" / rel).read_bytes()
        assert written == (tmp_path / "verify" / rel).read_bytes()
        if (GOLDEN / rel).exists():   # the golden package has more block groups than this test builds
            assert written == (GOLDEN / rel).read_bytes(), rel


def test_the_compiler_accepts_gemma4_and_refuses_what_has_no_verify_graphs():
    opt = D.GraphOptions()
    staged = [{"id": "s", "kv_style": "staged", "staging_rows": 8, "compute_type": "float32"}]
    assert SPEC.builder == "gemma4" and C.check_spec_verify(SPEC, opt, staged, (128,), [8, 4, 8]) == (4, 8)
    assert C.check_spec_verify(SPEC, opt, staged, (128,), []) == ()
    with pytest.raises(ValueError, match="staging_rows >= 16"):
        C.check_spec_verify(SPEC, opt, staged, (128,), [16])
    with pytest.raises(ValueError, match="no staged variant"):
        C.check_spec_verify(SPEC, opt, [{"id": "o", "kv_style": "onehot", "compute_type": "float32"}], (128,), [4])
    with pytest.raises(ValueError, match="at least 2 rows"):
        C.check_spec_verify(SPEC, opt, staged, (128,), [1])
    with pytest.raises(ValueError, match="window"):
        C.check_spec_verify(SPEC, D.with_options(opt, sliding_cache="window"), staged, (128,), [4])
    qwen35 = arch.ModelSpec.from_dict(json.loads((REPO / "tests" / "golden" / "tiny-qwen35-package" / "model.json").read_text(encoding="utf-8")))
    with pytest.raises(ValueError, match="qwen35 packages"):
        C.check_spec_verify(qwen35, opt, staged, (128,), [4])


def test_a_window_package_is_refused_before_anything_is_written(tmp_path):
    """the sliding-window Gemma package: refused with a clear message (the staged verify graphs need the full caches)"""
    window = REPO / "tests" / "golden" / "tiny-gemma4-window-package"
    copy = tmp_path / "pkg"
    shutil.copytree(window, copy, ignore=shutil.ignore_patterns("graphs"))
    with pytest.raises(ValueError, match="sliding window caches"):
        C.rebuild_graphs(copy, spec_verify_rows=(4,), progress=lambda m: None)


@pytest.fixture(scope="module")
def rebuildable(tmp_path_factory):
    """a copy of the golden Gemma package without its verify graphs (weights shared by copy, only the small tiny weights)"""
    copy = tmp_path_factory.mktemp("gemma_rebuild") / "pkg"
    shutil.copytree(GOLDEN, copy)
    return copy


def weight_digests(package: Path) -> dict:
    return {str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((package / "weights").rglob("*")) if p.is_file()}


def test_rebuild_graphs_adds_keeps_and_removes_the_verify_graphs_without_touching_the_weights(rebuildable, capsys):
    weights = weight_digests(rebuildable)
    assert cli.main(["rebuild-graphs", str(rebuildable), "--spec-verify"]) == 0   # no rows: remove
    plan = json.loads((rebuildable / "plan.json").read_text(encoding="utf-8"))
    assert "speculative" not in plan and all("verify" not in t for t in plan["graphs"].values())
    assert not list((rebuildable / "graphs").rglob("verify_*"))
    assert cli.main(["rebuild-graphs", str(rebuildable), "--spec-verify", "4", "8"]) == 0   # add
    plan = json.loads((rebuildable / "plan.json").read_text(encoding="utf-8"))
    assert plan["speculative"]["verify_rows"] == [4, 8] and plan["speculative"]["variants"] == STAGED
    assert plan == PLAN   # the same plan (and so the same files) as the committed golden package
    assert len(list((rebuildable / "graphs").rglob("verify_*"))) == 2 * 2 * (1 + 4 + 1 + 1)   # per staged variant and C: head, 4 kinds, tail, lm_head
    assert cli.main(["rebuild-graphs", str(rebuildable), "--blocks-per-graph", "1", "2"]) == 0   # not given: keep the verify graphs the package has
    assert json.loads((rebuildable / "plan.json").read_text(encoding="utf-8"))["speculative"]["verify_rows"] == [4, 8]
    assert weight_digests(rebuildable) == weights
    capsys.readouterr()


def test_the_cli_help_says_gemma_is_supported(capsys):
    with pytest.raises(SystemExit):
        cli.main(["rebuild-graphs", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    verify_help = text[text.index("--spec-verify [ROWS ...] also write"):].replace("- ", "-")   # argparse wraps at hyphens
    assert "Qwen3-like models and Gemma 4" in verify_help and "Qwen3-like models only" not in verify_help


# ---------------------------------------------------------------------------------------------------- the reference runner
def package_runner(variant="staged-r8-float32", rows=8, group=1):
    return Gemma4Runner.from_package(GOLDEN, SPEC, variant=variant, max_length=MAX_LENGTH, chunk_sizes=[16], decode_group=group, spec_rows=rows)


def staged_runner(staging_rows, rows=8, compute="float32"):
    """graphs built from the options with a staging buffer that the package does not have (r16 / r32)"""
    opt = D.GraphOptions(**{k: v for k, v in PLAN["profile"].items() if k in D.GraphOptions.__dataclass_fields__})
    opt = D.with_options(opt, kv_style="staged", compute_type=compute, staging_rows=staging_rows)
    return Gemma4Runner(SPEC, GOLDEN / "weights", max_length=MAX_LENGTH, chunk_sizes=(16,), opt=opt, spec_rows=rows)


def prompts():
    rng = np.random.default_rng(5)
    random_prompt = [int(t) for t in rng.integers(3, 300, 30)]   # no repetition: drafts only appear once the answer repeats
    repeated = [int(t) for t in rng.integers(3, 300, 12)]
    return {"random": random_prompt, "repeated": repeated * 3 + repeated[:5], "short": [7, 8, 9, 7, 8, 9, 7, 8]}


def test_the_tiny_model_has_shared_kv_layers_of_both_types():
    assert {SPEC.layer_kind(i) for i in range(SPEC.num_layers)} == set(G.KINDS)


def test_the_runner_refuses_what_has_no_verify_graphs():
    with pytest.raises(ValueError, match="staging buffer of at least"):
        staged_runner(8, rows=16)
    opt = D.GraphOptions(kv_style="staged", staging_rows=8)
    with pytest.raises(ValueError, match="no window caches"):
        Gemma4Runner(SPEC, GOLDEN / "weights", max_length=MAX_LENGTH, chunk_sizes=(16,), opt=D.with_options(opt, sliding_cache="window", sliding_ring=64), spec_rows=4)
    with pytest.raises(ValueError, match="staged KV protocol"):
        Gemma4Runner(SPEC, GOLDEN / "weights", max_length=MAX_LENGTH, chunk_sizes=(16,), opt=D.GraphOptions(kv_style="onehot"), spec_rows=4)
    with pytest.raises(ValueError, match="no verify graphs of 16 rows"):
        package_runner(rows=16)
    with pytest.raises(ValueError, match="needs verify graphs"):
        Gemma4Runner.from_package(GOLDEN, SPEC, variant="staged-r8-float32", max_length=MAX_LENGTH, chunk_sizes=[16]).verify(5, [6])


@pytest.mark.parametrize("rows,filled_before", [(8, 0), (4, 3), (8, 5)])
def test_verify_rows_equal_sequential_decode_steps_and_stage_the_same_rows(rows, filled_before):
    """the C rows of a verify pass give the logits of C sequential decode steps and write the same K / V rows into the staging buffers (own layers; the shared layers read their producers')"""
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
        assert int(np.argmax(got[i])) == int(np.argmax(want[i])), i
        np.testing.assert_allclose(got[i], want[i], atol=2e-2, rtol=2e-2)
    b.commit(seq)
    assert b.base + b.filled == a.base + a.filled and b.position == a.position and b.cache.tokens == a.cache.tokens   # (a verify pass that does not fit flushes the real rows first: base / filled can differ)

    def logical(runner, layer, cache):   # the rows of the sequence: the main cache up to base, then the staging rows that are filled
        main, staging = (runner.k, runner.sk) if cache == "k" else (runner.v, runner.sv)
        return np.concatenate([main[layer][:, :, : runner.base], staging[layer][:, :, : runner.filled]], 2).astype(np.float32)

    for layer in a.k:
        for cache in ("k", "v"):
            np.testing.assert_allclose(logical(b, layer, cache)[:, :, len(tokens):], logical(a, layer, cache)[:, :, len(tokens):], atol=2e-2)
        if b.base == a.base:
            assert np.array_equal(a.k[layer], b.k[layer])   # no flush: the main cache was not touched


def test_a_verify_pass_without_room_flushes_only_the_real_rows():
    tokens = prompts()["random"]
    runner = package_runner(rows=4)
    runner.prefill(tokens)
    for t in range(6):
        runner.step(100 + t)
    base, staged = runner.base, {i: runner.sk[i][:, :, :6].copy() for i in runner.k}
    assert (runner.filled, base) == (6, len(tokens))
    runner.verify(7, [8, 9])   # 6 + 3 > 8: a partial flush of the 6 real rows
    assert (runner.base, runner.filled) == (base + 6, 0)
    for i in runner.k:
        np.testing.assert_allclose(runner.k[i][:, :, base:base + 6].astype(np.float32), staged[i].astype(np.float32), atol=1e-3)
        assert not np.any(runner.k[i][:, :, base + 6:base + 14])   # the rows behind the real ones stayed out of the main cache (still the zeros of reset)


@pytest.mark.parametrize("count", [1, 3, 8])
def test_partial_flush_moves_only_the_first_rows_of_every_cache(count):
    tokens = prompts()["short"]
    runner = package_runner(rows=4)
    runner.prefill(tokens)
    for t in range(8):
        runner.step(50 + t)
    base = runner.base
    before = {i: runner.k[i].copy() for i in runner.k}
    staged = {i: runner.sk[i].copy() for i in runner.k}
    runner._flush(count)
    assert runner.base == base + count and runner.filled == 0
    for i in runner.k:
        np.testing.assert_allclose(runner.k[i][:, :, base:base + count].astype(np.float32), staged[i][:, :, :count].astype(np.float32), atol=1e-3)
        assert np.array_equal(runner.k[i][:, :, : base], before[i][:, :, : base])
        assert np.array_equal(runner.k[i][:, :, base + count:], before[i][:, :, base + count:])   # nothing behind the moved rows changes


@pytest.mark.parametrize("make", [package_runner, lambda: package_runner(group=3), lambda: package_runner(rows=4), lambda: staged_runner(32), lambda: staged_runner(16, rows=4)],
                         ids=["r8", "r8-groups", "r8-rows4", "r32", "r16-rows4"])
@pytest.mark.parametrize("name", ["random", "repeated", "short"])
def test_speculative_greedy_equals_plain_greedy(make, name):
    tokens = prompts()[name]
    plain, _ = make().generate(tokens, 48)
    runner = make()
    got, stats = runner.generate_speculative(tokens, 48)
    assert got == plain
    assert stats["rounds"] + stats["plain_steps"] > 0 and runner.cache.tokens == (tokens + plain)[: len(runner.cache.tokens)]   # only fed tokens are in the cache
    assert len(runner.cache.tokens) == len(tokens) + len(got) - 1                                                          # the last token was never fed


def test_natural_runs_propose_accept_and_cross_flushes():
    """the lookup finds drafts in the answers of the tiny model (it repeats itself) and the staging buffer (8 rows) is flushed in between"""
    totals = {"rounds": 0, "drafted": 0, "accepted": 0}
    for name in ("random", "repeated", "short"):
        runner = package_runner()
        _, stats = runner.generate_speculative(prompts()[name], 48)
        for k in totals:
            totals[k] += stats[k]
        assert runner.base > len(prompts()[name])   # at least one flush
    assert totals["rounds"] > 3 and totals["accepted"] > 0, totals


def oracle(prompt_length, answer, wrong_at, length=None):
    """a drafter that knows the plain greedy answer: it proposes the next tokens of it, but the token at index `wrong_at` of every draft is wrong (None: a perfect draft)"""
    def drafter(history, _ngram, max_draft):
        done = len(history) - prompt_length
        draft = list(answer[done:done + min(max_draft, length or max_draft)])
        if wrong_at is not None and wrong_at < len(draft):
            draft[wrong_at] = (draft[wrong_at] + 1) % SPEC.vocab
        return draft
    return drafter


@pytest.mark.parametrize("make", [package_runner, lambda: staged_runner(32)], ids=["r8", "r32"])
@pytest.mark.parametrize("wrong_at", [None, 0, 1, 2, 3, 4, 5, 6])
def test_a_rejection_at_every_row_position_gives_the_plain_tokens(make, wrong_at):
    tokens = prompts()["random"]
    plain, _ = make().generate(tokens, 40)
    runner = make()
    got, stats = runner.generate_speculative(tokens, 40, drafter=oracle(len(tokens), plain, wrong_at))
    assert got == plain
    assert stats["rounds"] > 3
    if wrong_at is None:
        assert stats["accepted"] == stats["drafted"]   # every round accepts everything: tokens per round = rows
    else:
        assert stats["accepted"] < stats["drafted"] and stats["accepted"] >= wrong_at * (stats["rounds"] - 1)   # each round accepts exactly the rows before the wrong one (but the last)


@pytest.mark.parametrize("length", [1, 2, 5])
def test_short_drafts_use_padded_rows_and_partial_flushes(length):
    """drafts of 1 / 2 / 5 tokens (2 / 3 / 6 real rows of 8): the staging buffer fills in odd steps and is flushed partially (3 + 3 + 3 > 8, 2 + 2 ...), the shared-KV layers keep reading the right rows"""
    tokens = prompts()["random"]
    plain, _ = package_runner().generate(tokens, 40)
    runner = package_runner()
    got, stats = runner.generate_speculative(tokens, 40, drafter=oracle(len(tokens), plain, None, length))
    assert got == plain and stats["rounds"] > 3 and runner.base > len(tokens)


@pytest.mark.parametrize("max_new", [1, 2, 3, 5, 9, 17])
def test_max_new_tokens_cuts_exactly_inside_a_run(max_new):
    tokens = prompts()["repeated"]
    plain, _ = package_runner().generate(tokens, max_new)
    got, _ = package_runner().generate_speculative(tokens, max_new)
    assert got == plain and len(got) == max_new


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


def test_the_cache_after_a_speculative_answer_is_reused_by_the_next_turn():
    tokens = prompts()["repeated"]
    runner = package_runner()
    got, _ = runner.generate_speculative(tokens, 20)
    follow_up = tokens + got[:-1] + [11, 12, 13]
    assert runner.reusable(follow_up) == len(tokens) + len(got) - 1   # everything that was fed, nothing that was only drafted
    again, _ = runner.generate_speculative(follow_up, 12)
    fresh, _ = package_runner().generate(follow_up, 12)
    assert again == fresh and runner.reused == len(tokens) + len(got) - 1


def test_the_next_turn_after_a_speculative_answer_that_ended_mid_flush_of_a_rejected_draft():
    """the staging buffer holds rejected draft rows when the answer ends (a wrong draft in the last round): the next turn's roll-back flush must not let them leak into the answer"""
    tokens = prompts()["random"]
    plain, _ = package_runner().generate(tokens, 14)
    runner = package_runner()
    got, stats = runner.generate_speculative(tokens, 14, drafter=oracle(len(tokens), plain, 1))
    assert got == plain and stats["accepted"] < stats["drafted"]
    follow_up = tokens + got[:-1] + [21, 22]
    again, _ = runner.generate_speculative(follow_up, 16, drafter=oracle(len(follow_up), package_runner().generate(follow_up, 16)[0], 2))
    assert again == package_runner().generate(follow_up, 16)[0]


def test_float16_graphs_work_too():
    tokens = prompts()["repeated"]
    plain, _ = package_runner("staged-r8-float16").generate(tokens, 24)
    got, _ = package_runner("staged-r8-float16").generate_speculative(tokens, 24)
    assert got == plain
    plain, _ = staged_runner(16, rows=8, compute="float16").generate(tokens, 24)
    assert staged_runner(16, rows=8, compute="float16").generate_speculative(tokens, 24)[0] == plain


def test_verify_logits_do_not_depend_on_the_padding_rows():
    """a short draft in graphs of 8 rows: the logits of the real rows are the ones of a pass with a different padding (the unused rows only repeat the last real row)"""
    tokens = prompts()["random"]
    a, b = package_runner(rows=8), package_runner(rows=4)
    a.prefill(tokens), b.prefill(tokens)
    np.testing.assert_allclose(a.verify(9, [10, 11]), b.verify(9, [10, 11]), atol=2e-2, rtol=2e-2)
