"""KV cache reuse across turns (docs/superpowers/specs/2026-11-30-kv-reuse-design.md) in the reference runners of every family: the logits and the greedy tokens of "turn 1 + decode + reuse + suffix
prefill" equal a FULL prefill of the turn-2 prompt, for continuation, regenerate, edit of the last message, an abort in the middle of the decode, chunk sizes, prompts across the staging flush boundary and,
for Qwen3.5, pictures / videos of an earlier turn. tensorScatter (the prompt is padded in front) and window rings are not reusable: a full prefill, nothing reused."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from m2w import compile as C
from m2w.frontends.hf_llm import arch
from m2w.reference import protocol
from m2w.reference.gemma4_runner import Gemma4Runner
from m2w.reference.graph_runner import PackageRunner
from m2w.reference.kv_reuse import PromptCache, common_prefix, vision_key, vision_runs
from m2w.reference.qwen35_runner import Qwen35Runner

from tiny_model import write_tiny_model
from test_kv_styles import gemma_package, qwen_package, STYLES   # noqa: F401  (the compiled tiny Gemma 4 / Qwen3.5 packages with every KV style)

sys.path.insert(0, str(Path(__file__).parent))
REUSABLE = ("staged", "onehot", "scatterND")


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def tokens_of(n, seed, low=3, high=250):
    return [int(t) for t in np.random.default_rng(seed).integers(low, high, n)]


def same_logits(a, b, where):
    assert cosine(a, b) > 0.9999, (where, cosine(a, b))
    top = np.sort(a)[-2:]
    if top[1] - top[0] > 0.1:   # a clear winner: both pick it (a near tie may flip with f16 rounding of another chunking)
        assert int(np.argmax(a)) == int(np.argmax(b)), where


@pytest.fixture(scope="module")
def generic_package(tmp_path_factory):
    root = tmp_path_factory.mktemp("kv_reuse_generic")
    write_tiny_model(root / "hf", dtype="BF16")
    out = C.compile_model(str(root / "hf"), root / "pkg", max_lengths=(128,), chunks=(16, 8), kv_styles=STYLES, staging_rows=(8,), compute_types=("float32",), blocks_per_graph=(1,), workers=2,
                          progress=lambda m: None)
    return out, arch.ModelSpec.from_dict(json.loads((out / "model.json").read_text()))


FAMILIES = ("generic", "gemma4", "qwen35")


@pytest.fixture(scope="module")
def make(request, generic_package, gemma_package, qwen_package):
    """make(family, style, chunks) -> a fresh runner"""
    def build(family, style, chunks=(16,)):
        variant = "staged-r8-float32" if style == "staged" else f"{style}-float32"
        if family == "generic":
            out, spec = generic_package
            return PackageRunner.from_package(out, spec, variant=variant, chunk_sizes=list(chunks))
        if family == "gemma4":
            out, _, spec = gemma_package
            return Gemma4Runner.from_package(out, spec, variant=variant, chunk_sizes=list(chunks))
        out, _, spec, _ = qwen_package
        return Qwen35Runner.from_package(out, spec, variant=variant, chunk_sizes=list(chunks if chunks != (16,) else (16, 32)))
    return build


def generate(runner, tokens, steps, reuse=True):
    """greedy: prefill, `steps` decode steps; returns (logits of the prefill, the sampled tokens, the logits after each step)"""
    logits = runner.prefill(tokens, reuse=reuse)
    first, sampled, after = logits, [], []
    for _ in range(steps):
        token = int(np.argmax(logits))
        sampled.append(token)
        logits = runner.step(token)
        after.append(logits)
    sampled.append(int(np.argmax(logits)))   # the token the next step would feed: sampled, NOT in the cache
    return first, sampled, after


def check_turn(make, family, style, turn1, steps, turn2, expect, chunks=(16,), more=4, label=""):
    """turn 1 on a runner, then turn 2 on the same runner with reuse and on a fresh runner without: same logits, same decode; `expect` = the reused tokens (None: do not check)"""
    runner = make(family, style, chunks)
    generate(runner, turn1, steps)
    reused_logits = runner.prefill(turn2)
    if expect is not None:
        assert runner.reused == expect, (label, runner.reused, expect)
    full = make(family, style, chunks)
    full_logits = full.prefill(turn2, reuse=False)
    assert full.reused == 0
    same_logits(reused_logits, full_logits, (label, "prefill"))
    for k in range(more):   # decode on both: the same tokens (teacher forced by the full prefill's)
        token = int(np.argmax(full_logits))
        reused_logits, full_logits = runner.step(token), full.step(token)
        same_logits(reused_logits, full_logits, (label, "decode", k))
    return runner


# ---------------------------------------------------------------------------------------------------------------------
# the bookkeeping
# ---------------------------------------------------------------------------------------------------------------------
def test_prompt_cache_match():
    cache = PromptCache()
    assert cache.match([1, 2, 3]) == 0
    cache.commit([1, 2, 3, 4, 5])
    cache.feed(6)
    assert cache.tokens == [1, 2, 3, 4, 5, 6]
    assert common_prefix([1, 2, 3], [1, 2, 4]) == 2
    assert cache.match([1, 2, 3, 4, 5, 6, 7, 8]) == 6        # a continuation
    assert cache.match([1, 2, 3, 4, 5, 6]) == 5               # the same prompt: at least one token is prefilled
    assert cache.match([1, 2, 9, 9]) == 2 and cache.match([9, 2]) == 0 and cache.match([1]) == 0
    # vision runs: a picture whose key differs cuts the prefix back to the start of its run
    runs = vision_runs([1, 7, 7, 7, 7, 2], {7: "image"}, {"image": ["aa"]})
    assert runs == [(1, 4, "aa", "image", 0)]
    cache.commit([1, 7, 7, 7, 7, 2, 3], runs)
    assert cache.match([1, 7, 7, 7, 7, 2, 3, 4], vision_runs([1, 7, 7, 7, 7, 2, 3, 4], {7: "image"}, {"image": ["aa"]})) == 7
    assert cache.match([1, 7, 7, 7, 7, 2, 3, 4], vision_runs([1, 7, 7, 7, 7, 2, 3, 4], {7: "image"}, {"image": ["bb"]})) == 1
    with pytest.raises(ValueError):   # no pixels, no key: no identity (two such pictures must not match)
        vision_key(None)
    assert vision_key(np.ones((2, 3))) == vision_key(np.ones((2, 3))) != vision_key(np.zeros((2, 3)))
    # text that holds the same token ids as a cached picture is not that picture (the check runs both ways)
    assert cache.match([1, 7, 7, 7, 7, 2, 3, 4], []) == 1


# ---------------------------------------------------------------------------------------------------------------------
# every family, every reusable style
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("style", REUSABLE)
@pytest.mark.parametrize("steps", [1, 4, 7, 8, 9, 12])   # the staging buffer (8 rows) holds 1, 4, 7, 8, 1 (after a flush) and 4 rows when the next turn starts: the flush boundary
def test_continuation_after_decode(make, family, style, steps):
    turn1 = tokens_of(37, steps)
    probe = make(family, style)
    _, sampled, _ = generate(probe, turn1, steps)
    turn2 = turn1 + sampled + tokens_of(9, 100 + steps)   # the history as it was fed, the sampled token that was not fed, a new user turn
    check_turn(make, family, style, turn1, steps, turn2, expect=len(turn1) + steps, label=f"{family}/{style}/{steps}")


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("style", REUSABLE)
def test_regenerate_and_edit_the_last_message(make, family, style):
    turn1 = tokens_of(45, 1)   # chunks of 16: [16, 16, 16], the last holds 13 real rows
    runner = make(family, style)
    _, sampled, _ = generate(runner, turn1, 6)
    # regenerate: the same prompt again. KV: all but the last token are reused. Qwen3.5: the linear states are those before the last chunk (snapshot): the tokens before it
    before_last = len(turn1) - 13
    check_turn(make, family, style, turn1, 6, turn1, expect=before_last if family == "qwen35" else len(turn1) - 1, chunks=(16,) if family != "qwen35" else (16, 32), label="regenerate")
    # edit the last user message: turn 2 = turn 1 + answer + a user message; the edit changes its first token (turn 3)
    user = tokens_of(7, 2)
    turn2 = turn1 + sampled + user
    runner = make(family, style)
    generate(runner, turn1, 6)
    _, sampled2, _ = generate(runner, turn2, 5)
    fed_turn1 = len(turn1) + 6   # the cache after turn 1 (prompt + 6 fed tokens): turn 2 starts its suffix there
    edited = turn1 + sampled + [(user[0] + 5) % 250 + 3] + user[1:] + sampled2[:2]
    lcp = len(turn1) + len(sampled)   # the first different token
    got = runner.prefill(edited)
    expect = lcp if family != "qwen35" else max(p for p in (fed_turn1, len(turn2) - 13 + 0) if p <= lcp)   # snapshots: the start of turn 2's suffix, before its last chunk
    if family == "qwen35":
        plan = runner.plan(len(turn2) - fed_turn1)
        valid_last = (len(turn2) - fed_turn1) - sum(plan[:-1])
        expect = max(p for p in (fed_turn1, len(turn2) - valid_last) if p <= lcp)
    assert runner.reused == expect, (runner.reused, expect)
    full = make(family, style, (16,) if family != "qwen35" else (16, 32))
    same_logits(got, full.prefill(edited, reuse=False), "edit")


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("chunks", [(8,), (16,), (8, 16)])
def test_chunk_sizes(make, family, chunks):
    if family == "qwen35" and 8 in chunks:
        pytest.skip("the chunks of a Gated DeltaNet model are multiples of 16")
    turn1 = tokens_of(50, 7)
    probe = make(family, "staged", chunks)
    _, sampled, _ = generate(probe, turn1, 5)
    turn2 = turn1 + sampled + tokens_of(21, 8)
    check_turn(make, family, "staged", turn1, 5, turn2, expect=len(turn1) + 5, chunks=chunks, label=f"chunks {chunks}")


@pytest.mark.parametrize("family", FAMILIES)
def test_tensor_scatter_has_no_reuse(make, family):
    turn1 = tokens_of(37, 3)
    runner = make(family, "tensorScatter")
    _, sampled, _ = generate(runner, turn1, 4)
    turn2 = turn1 + sampled + tokens_of(9, 4)
    check_turn(make, family, "tensorScatter", turn1, 4, turn2, expect=0, label="tensorScatter")


@pytest.mark.parametrize("family", FAMILIES)
def test_reuse_can_be_switched_off_and_a_reset_forgets(make, family):
    turn1 = tokens_of(37, 3)
    runner = make(family, "staged")
    _, sampled, _ = generate(runner, turn1, 3)
    turn2 = turn1 + sampled + tokens_of(5, 4)
    runner.prefill(turn2, reuse=False)
    assert runner.reused == 0
    generate(runner, turn1, 2)
    runner.reset()
    runner.prefill(turn2)
    assert runner.reused == 0


def test_window_cache_has_no_reuse(tmp_path):
    from tiny_gemma4 import write_tiny_gemma4

    write_tiny_gemma4(tmp_path / "hf", dtype="BF16")
    out = C.compile_model(str(tmp_path / "hf"), tmp_path / "pkg", max_lengths=(128,), chunks=(16,), staging_rows=(8,), sliding_cache="window", workers=2, progress=lambda m: None)
    spec = arch.ModelSpec.from_dict(json.loads((out / "model.json").read_text()))
    runner = Gemma4Runner.from_package(out, spec, chunk_sizes=[16])
    turn1 = tokens_of(37, 9, 3, 250)
    _, sampled, _ = generate(runner, turn1, 3)
    runner.prefill(turn1 + sampled + [5, 6, 7])
    assert runner.reused == 0 and runner.ring > 0


# ---------------------------------------------------------------------------------------------------------------------
# Qwen3.5: pictures and videos of an earlier turn
# ---------------------------------------------------------------------------------------------------------------------
def counting(runner):
    """the tower of the runner, counting its encodes"""
    calls = []
    encode = runner.vision.encode
    runner.vision.encode = lambda patches, grid: (calls.append(grid), encode(patches, grid))[1]
    return calls


@pytest.mark.parametrize("style", REUSABLE)
def test_a_picture_of_turn_one_is_not_encoded_again(qwen_package, style):
    from test_qwen35_images import image

    out, _, spec, T = qwen_package
    START, END, PAD = T.TOKENS["vision_start_token_id"], T.TOKENS["vision_end_token_id"], T.TOKENS["image_token_id"]
    variant = "staged-r8-float32" if style == "staged" else f"{style}-float32"
    make_runner = lambda: Qwen35Runner.from_package(out, spec, variant=variant, chunk_sizes=[16, 32])   # noqa: E731
    patches, grid = image(T.GRIDS[1], 0)
    key = vision_key(patches)
    turn1 = tokens_of(5, 1, 3, 250) + [START, PAD, END] + tokens_of(4, 2, 3, 250)
    runner = make_runner()
    calls = counting(runner)
    _, sampled, _ = generate_images(runner, turn1, 5, [(patches, grid)])
    assert len(calls) == 1
    # turn 2: the whole history (the picture's tokens stay put) + new text; the picture is passed WITHOUT pixel data: only its key and grid
    n1 = len(runner.prompt)   # the expanded prompt of turn 1
    turn2 = turn1 + sampled + tokens_of(9, 3, 3, 250)
    got = runner.prefill(turn2, images=[(None, grid, key)])
    assert len(calls) == 1, "the tower must not run again"
    assert runner.reused == n1 + 5
    full = make_runner()
    want = full.prefill(turn2, images=[(patches, grid)], reuse=False)
    same_logits(got, want, "picture reuse")
    for k in range(4):
        token = int(np.argmax(want))
        got, want = runner.step(token), full.step(token)
        same_logits(got, want, ("decode", k))
    assert runner.rope_delta == full.rope_delta
    # a different picture under the same pad tokens: the prefix is cut back to the start of the run, which needs pixel data
    other, _ = image(T.GRIDS[1], 5)
    again = make_runner()
    generate_images(again, turn1, 3, [(patches, grid)])
    again.prefill(turn2[:len(turn1) + 3] + [9], images=[(other, grid)])
    assert again.reused == 0   # the cut is at the start of the picture's run (6), but the linear states of Qwen3.5 exist only at snapshots (none that early): a full prefill
    with pytest.raises(ValueError, match="no pixel data"):
        again.prefill(turn2[:len(turn1) + 3] + [9, 8], images=[(None, grid, "unknown-key")])
    # regenerate a longer prompt with the picture: the states before the last chunk are after the picture, so no pixel data is needed and the tower does not run
    long1 = turn1 + tokens_of(30, 4, 3, 250)
    regen = make_runner()
    regen_calls = counting(regen)
    generate_images(regen, long1, 3, [(patches, grid)])
    n = len(regen.prompt)
    plan = regen.plan(n)
    assert len(plan) == 2 and len(regen_calls) == 1
    got = regen.prefill(long1, images=[(None, grid, key)])
    assert len(regen_calls) == 1 and regen.reused == sum(plan[:-1]) + (n - sum(plan)) * 0 - 0 or regen.reused == n - (n - sum(plan[:-1]))
    same_logits(got, make_runner().prefill(long1, images=[(patches, grid)], reuse=False), "regenerate with a picture")


def generate_images(runner, tokens, steps, images):
    logits = runner.prefill(tokens, images=images)
    sampled = []
    for _ in range(steps):
        token = int(np.argmax(logits))
        sampled.append(token)
        logits = runner.step(token)
    sampled.append(int(np.argmax(logits)))
    return logits, sampled, None


@pytest.mark.parametrize("style", REUSABLE)
def test_a_video_of_turn_one_is_not_encoded_again(qwen_package, style):
    from test_qwen35_video import frames_of, video_tokens

    out, _, spec, T = qwen_package
    variant = "staged-r8-float32" if style == "staged" else f"{style}-float32"
    make_runner = lambda: Qwen35Runner.from_package(out, spec, variant=variant, chunk_sizes=[16, 32])   # noqa: E731
    video = protocol.prepare_video(frames_of(4, 3), spec, T.GRIDS, fps=2.0, grid=T.GRIDS[0])
    keys = [vision_key(p) for p, _ in video["groups"]]
    turn1 = [5, 6] + video_tokens(spec, video) + [7, 8, 9]
    runner = make_runner()
    calls = counting(runner)
    logits = runner.prefill(turn1, videos=[video["groups"]])
    sampled = []
    for _ in range(4):
        token = int(np.argmax(logits))
        sampled.append(token)
        logits = runner.step(token)
    sampled.append(int(np.argmax(logits)))
    assert len(calls) == 2   # two temporal groups
    turn2 = turn1 + sampled + tokens_of(11, 5, 3, 250)
    got = runner.prefill(turn2, videos=[[(None, g, k) for (_, g), k in zip(video["groups"], keys)]])
    assert len(calls) == 2 and runner.reused == len(turn1) + 4
    full = make_runner()
    want = full.prefill(turn2, videos=[video["groups"]], reuse=False)
    same_logits(got, want, "video reuse")
    for k in range(3):
        token = int(np.argmax(want))
        got, want = runner.step(token), full.step(token)
        same_logits(got, want, ("decode", k))


# ---------------------------------------------------------------------------------------------------------------------
# a prefill that raises changes nothing (the linear states were rewound to a snapshot before the checks: a retry took the "continuation" path on rewound states)
# ---------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("family", FAMILIES)
def test_a_prefill_that_raises_leaves_the_runner_as_it_was(make, family):
    runner = make(family, "staged", (16, 32) if family == "qwen35" else (16,))
    turn1 = tokens_of(45, 1)
    _, sampled, _ = generate(runner, turn1, 6)
    cached = list(runner.cache.tokens)
    too_long = turn1[:40] + tokens_of(300, 5)   # the common prefix is inside the cache (an edit: Qwen3.5 rewinds to a snapshot) but the prompt does not fit
    with pytest.raises(ValueError):
        runner.prefill(too_long)
    assert runner.cache.tokens == cached
    nxt = cached + tokens_of(6, 9)   # the continuation of what the runner really holds
    got = runner.prefill(nxt)
    assert runner.reused == len(cached)
    full = make(family, "staged", (16, 32) if family == "qwen35" else (16,))
    same_logits(got, full.prefill(nxt, reuse=False), family)


# ---------------------------------------------------------------------------------------------------------------------
# the default chunk plan: plan.recommended.prefill_chunks, in the compiler default, the runners and verify (what the browser runs)
# ---------------------------------------------------------------------------------------------------------------------
def test_default_chunks_of_a_build(generic_package, gemma_package, qwen_package):
    assert C.default_chunks(generic_package[1], (1024, 2048)) == (64, 256)
    assert C.default_chunks(gemma_package[2], (1024,)) == (64, 256)
    assert C.default_chunks(qwen_package[2], (1024,)) == (64, 128)
    assert C.default_chunks(generic_package[1], (128,)) == (64,)   # 256 does not fit a cache of 128 rows
    assert C.default_chunks(generic_package[1], (64,)) == (64,)
    assert C.default_chunks(gemma_package[2], (1024,), "window") == (64,)   # a window ring holds window + the largest chunk rows


@pytest.mark.parametrize("family", FAMILIES)
def test_runners_and_verify_use_the_recommended_chunks(tmp_path, generic_package, gemma_package, qwen_package, family):
    import shutil

    from m2w.verify import verify_package

    if family == "generic":
        src, spec, hf, cls = generic_package[0], generic_package[1], generic_package[0].parent / "hf", PackageRunner
    elif family == "gemma4":
        src, hf, spec, cls = gemma_package[0], gemma_package[1], gemma_package[2], Gemma4Runner
    else:
        src, hf, spec, cls = qwen_package[0], qwen_package[1], qwen_package[2], Qwen35Runner
    pkg = tmp_path / "pkg"
    shutil.copytree(src, pkg)
    plan = json.loads((pkg / "plan.json").read_text())
    sizes = sorted(plan["prefill_chunks"])
    assert "prefill_chunks" not in plan["recommended"]
    runner = cls.from_package(pkg, spec, variant="staged-r8-float32")
    assert runner.sizes == [sizes[0]]   # no recommendation: the smallest chunk
    plan["recommended"]["prefill_chunks"] = sizes + [4096]   # sizes the package lacks are ignored
    (pkg / "plan.json").write_text(json.dumps(plan))
    runner = cls.from_package(pkg, spec, variant="staged-r8-float32")
    assert runner.sizes == sizes
    assert cls.from_package(pkg, spec, variant="staged-r8-float32", chunk_sizes=[sizes[-1]]).sizes == [sizes[-1]]   # an explicit choice wins
    ids = tokens_of(40, 3)
    assert verify_package(pkg, str(hf), prompt="", steps=3, token_ids=ids, variants=["staged-r8-float32"], skip_float_reference=True) == 0
    done = json.loads((pkg / "verification.json").read_text())
    assert done["chunks"] == sizes and done["chunk"] == sizes[0]   # verify ran the chunk plan of the browser: several chunks planned per prompt
