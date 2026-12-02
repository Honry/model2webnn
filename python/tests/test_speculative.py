"""Speculative decoding by prompt lookup (docs/models/speculative-decoding.md): the host protocol of the verify pass (masks / selectors / partial flush / lookup), the verify graphs written by the compiler
(plan.speculative), and the reference loop of PackageRunner (generate_speculative) that must give EXACTLY the tokens of plain greedy decoding, across flushes of the staging buffer, with drafts that hit and
drafts that miss, stop tokens and max_new_tokens inside an accepted run."""
import json
from pathlib import Path

import numpy as np
import pytest

from m2w.frontends.hf_llm import arch
from m2w.frontends.hf_llm.builders import decoder as D
from m2w.reference import protocol
from m2w.reference.graph_runner import PackageRunner

GOLDEN = Path(__file__).resolve().parents[2] / "tests" / "golden" / "tiny-package"
SPEC = arch.ModelSpec.from_dict(json.loads((GOLDEN / "model.json").read_text(encoding="utf-8")))
PLAN = json.loads((GOLDEN / "plan.json").read_text(encoding="utf-8"))
MAX_LENGTH = 128


# ---------------------------------------------------------------------------------------------------- protocol functions
def test_lookup_draft_takes_the_most_recent_earlier_occurrence():
    h = [1, 2, 3, 9, 1, 2, 3, 7, 8, 5, 1, 2, 3]
    assert protocol.lookup_draft(h, 3, 4) == [7, 8, 5, 1]              # the occurrence at 4 (most recent), not the one at 0 (9 ...)
    assert protocol.lookup_draft(h, 3, 2) == [7, 8]
    assert protocol.lookup_draft(h, 3, 0) == []
    assert protocol.lookup_draft([1, 2, 3, 4], 3, 4) == []             # the suffix itself is no earlier occurrence
    assert protocol.lookup_draft([5, 6, 7, 5, 6, 7], 3, 8) == [5, 6, 7]  # the draft may run to the end of the history
    assert protocol.lookup_draft([4, 4, 4, 4, 4], 3, 8) == [4]         # overlapping occurrences: the most recent earlier one (start 1) is followed by one token
    assert protocol.lookup_draft([1, 2], 3, 4) == []


def test_verify_masks_row_i_is_the_decode_mask_of_its_position():
    P, R, C, base, filled, valid = 100, 16, 8, 40, 5, 6
    verify = protocol.verify_masks(SPEC, P, R, C, base, filled, valid)
    for t, mask in verify.items():
        assert mask.shape == (1, 1, C, P + R)
        for i in range(valid):
            want = protocol.decode_masks(SPEC, P, R, base + filled + i, base, filled + i)[t].reshape(-1)
            assert np.array_equal(mask[0, 0, i], want), (t, i)
        for i in range(valid, C):   # unused rows: finite copy of the last real row
            assert np.array_equal(mask[0, 0, i], mask[0, 0, valid - 1])


def test_verify_selectors_write_only_the_real_rows_and_need_room():
    keep, selector = protocol.verify_selectors(8, 4, 2, 3)
    assert keep.reshape(-1).tolist() == [1, 1, 0, 0, 0, 1, 1, 1]
    assert np.argwhere(selector.reshape(8, 4) == 1).tolist() == [[2, 0], [3, 1], [4, 2]]
    with pytest.raises(ValueError):
        protocol.verify_selectors(8, 4, 6, 3)


def test_partial_flush_selectors_move_only_the_first_rows():
    keep, selector = protocol.flush_selectors(32, 8, 10, count=3)
    assert np.flatnonzero(keep.reshape(-1) == 0).tolist() == [10, 11, 12]
    assert np.argwhere(selector.reshape(32, 8) == 1).tolist() == [[10, 0], [11, 1], [12, 2]]
    full = protocol.flush_selectors(32, 8, 10)
    assert np.array_equal(protocol.flush_selectors(32, 8, 10, count=8)[1], full[1])


def test_verify_rope_pads_with_the_last_position():
    cos, sin = protocol.verify_rope_tables(SPEC, 20, 3, 6)["full_attention"]
    assert cos.shape == (1, 1, 6, SPEC.head_dim)
    assert np.array_equal(cos[0, 0, 3], cos[0, 0, 2]) and np.array_equal(cos[0, 0, 5], cos[0, 0, 2]) and not np.array_equal(cos[0, 0, 1], cos[0, 0, 2])


# ---------------------------------------------------------------------------------------------------- the compiler
def test_the_tiny_package_has_verify_graphs_for_its_staged_variants():
    assert PLAN["speculative"]["method"] == "lookup" and PLAN["speculative"]["verify_rows"] == [4, 8]
    assert PLAN["speculative"]["variants"] == ["staged-r8-float32", "staged-r8-float16"]
    assert "speculative" not in PLAN.get("recommended", {})   # off unless the caller asks
    for variant, table in PLAN["graphs"].items():
        assert ("verify" in table) == (variant in PLAN["speculative"]["variants"]), variant
    entry = PLAN["graphs"]["staged-r8-float32"]["verify"][str(MAX_LENGTH)]["8"]
    assert set(entry) == {"head", "block", "tail", "lm_head", "lm_head_input", "block_groups"} and (GOLDEN / entry["tail"]).exists()


def test_verify_graph_shapes():
    from m2w.ir import serialize

    entry = PLAN["graphs"]["staged-r8-float32"]["verify"][str(MAX_LENGTH)]["4"]
    block, tail, lm = (serialize.load(GOLDEN / entry[k]) for k in ("block", "tail", "lm_head"))
    assert block.inputs["staging_row_selector"].shape == (1, 1, 8, 4) and block.inputs["attention_mask"].shape == (1, 1, 4, MAX_LENGTH - 1 + 8)
    assert block.inputs["past_key"].shape[2] == MAX_LENGTH - 1 and block.values[block.outputs["updated_key"]].shape[2] == 8   # the staging buffer comes back, the main cache is read-only
    assert tail.values[tail.outputs["final_hidden_states"]].shape == (1, 4, SPEC.hidden)
    table = serialize.load(GOLDEN / entry["lm_head_input"])   # the experiment: the embedding table as graph inputs instead of baked constants
    assert {"lm_head_weight", "lm_head_scale"} <= set(table.inputs) and "lm_head_weight" not in lm.inputs
    assert lm.inputs["final_hidden_states"].shape == (1, 4, SPEC.hidden) and lm.values[lm.outputs["logits"]].shape == (1, 4, SPEC.vocab_padded)


def test_the_compiler_refuses_what_has_no_verify_graphs():
    from m2w import compile as C

    opt = D.GraphOptions()
    staged = [{"id": "s", "kv_style": "staged", "staging_rows": 8, "compute_type": "float32"}]
    assert C.check_spec_verify(SPEC, opt, staged, (128,), [8, 4, 8]) == (4, 8)
    assert C.check_spec_verify(SPEC, opt, staged, (128,), []) == ()
    with pytest.raises(ValueError, match="staging_rows >= 16"):
        C.check_spec_verify(SPEC, opt, staged, (128,), [16])
    with pytest.raises(ValueError, match="no staged variant"):
        C.check_spec_verify(SPEC, opt, [{"id": "o", "kv_style": "onehot", "compute_type": "float32"}], (128,), [4])
    with pytest.raises(ValueError, match="at least 2 rows"):
        C.check_spec_verify(SPEC, opt, staged, (128,), [1])
    with pytest.raises(ValueError, match="window"):
        C.check_spec_verify(SPEC, D.with_options(opt, sliding_cache="window"), staged, (128,), [4])


# ---------------------------------------------------------------------------------------------------- the reference loop
def package_runner(variant="staged-r8-float32", rows=8, group=1):
    return PackageRunner.from_package(GOLDEN, SPEC, variant=variant, max_length=MAX_LENGTH, chunk_sizes=[16], decode_group=group, spec_rows=rows)


def staged_runner(staging_rows, rows=8, group=1):
    """graphs built from the options with a staging buffer that the package does not have (r32 / r64)"""
    opt = D.GraphOptions(**{k: v for k, v in PLAN["profile"].items() if k in D.GraphOptions.__dataclass_fields__})
    opt = D.with_options(opt, kv_style="staged", compute_type="float32", staging_rows=staging_rows)
    return PackageRunner(SPEC, GOLDEN / "weights", max_length=MAX_LENGTH, chunk_sizes=[16], opt=opt, spec_rows=rows, decode_group=group)


def prompts():
    rng = np.random.default_rng(5)
    random_prompt = [int(t) for t in rng.integers(3, 300, 30)]                                                       # no repetition: drafts only appear once the answer repeats
    repeated = [int(t) for t in rng.integers(3, 300, 12)]
    return {"random": random_prompt, "repeated": repeated * 3 + repeated[:5], "short": [7, 8, 9, 7, 8, 9, 7, 8]}


@pytest.mark.parametrize("make", [package_runner, lambda: package_runner(group=2), lambda: staged_runner(32), lambda: staged_runner(64, rows=4)], ids=["r8", "r8-groups", "r32", "r64-rows4"])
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
        assert stats["accepted"] == stats["drafted"]                       # every round accepts everything: tokens per round = rows
    else:
        assert stats["accepted"] < stats["drafted"] and stats["accepted"] >= wrong_at * (stats["rounds"] - 1)   # each round accepts exactly the rows before the wrong one (but the last)


@pytest.mark.parametrize("length", [1, 2, 5])
def test_short_drafts_use_padded_rows(length):
    tokens = prompts()["random"]
    plain, _ = package_runner().generate(tokens, 30)
    got, stats = package_runner().generate_speculative(tokens, 30, drafter=oracle(len(tokens), plain, None, length))
    assert got == plain and stats["rounds"] > 3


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
        got, _ = runner.generate_speculative(tokens, 40, eos={stop})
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


def test_float16_graphs_work_too():
    tokens = prompts()["repeated"]
    plain, _ = package_runner("staged-r8-float16").generate(tokens, 24)
    got, _ = package_runner("staged-r8-float16").generate_speculative(tokens, 24)
    assert got == plain
