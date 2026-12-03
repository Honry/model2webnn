"""The KV protocols (staged / onehot / tensorScatter / scatterND) of the hybrid families: Gemma 4 (layers that share K / V read the UPDATED cache of their producer) and Qwen3.5 (the Gated DeltaNet layers
have a state instead of a cache: the pad rows of a chunk, in front of the last chunk or of the whole prompt with tensorScatter, must stay no-ops). Every style is compiled, run by the numpy interpreter
following the runtime protocol and compared with the independent reference (m2w verify) and with the staged variant."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from m2w import compile as C
from m2w.frontends.hf_llm import arch
from m2w.reference import protocol
from m2w.reference.gemma4_runner import Gemma4Runner
from m2w.reference.qwen35_runner import Qwen35Runner
from m2w.verify import verify_package

from tiny_gemma4 import write_tiny_gemma4

sys.path.insert(0, str(Path(__file__).parent))
STYLES = ("staged", "onehot", "tensorScatter", "scatterND")


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def tokens_of(n, seed, vocab=300):
    return [int(t) for t in np.random.default_rng(seed).integers(3, vocab, n)]


# ---------------------------------------------------------------------------------------------------------------------
# the host side of the styles
# ---------------------------------------------------------------------------------------------------------------------
def test_chunk_rows_and_prompt_padding():
    assert protocol.prompt_padding("staged", [16, 16, 16], 45) == 0 and protocol.prompt_padding("scatterND", [16, 16, 16], 45) == 0 and protocol.prompt_padding("tensorScatter", [16, 16, 16], 45) == 3
    # staged / onehot / scatterND: the last chunk is left-padded (start = tokens processed)
    assert protocol.chunk_rows("staged", 16, 32, 45, 0) == (13, 3, 32) and protocol.chunk_rows("scatterND", 16, 0, 45, 0) == (16, 0, 0)
    # tensorScatter: the prompt is padded in front (start = the first cache row of the chunk): chunk 0 holds the pad rows, a pad that is longer than a chunk spans several
    assert protocol.chunk_rows("tensorScatter", 16, 0, 45, 3) == (13, 3, 0) and protocol.chunk_rows("tensorScatter", 16, 16, 45, 3) == (16, 0, 13)
    assert protocol.chunk_rows("tensorScatter", 8, 0, 20, 20) == (0, 8, 0) and protocol.chunk_rows("tensorScatter", 8, 8, 20, 20) == (0, 8, 0) and protocol.chunk_rows("tensorScatter", 8, 16, 20, 20) == (4, 4, 0) and protocol.chunk_rows("tensorScatter", 8, 24, 20, 20) == (8, 0, 4)


def test_the_styles_see_the_same_window(tmp_path):
    """every style gives a query the same positions: a window of the sliding layers, everything up to it for the full layers; in the styles that read the updated cache the visible columns are
    the cache rows of those positions"""
    from tiny_model import CONFIG

    spec = arch.spec_from_config(CONFIG)
    P = 63
    for pos in (3, 20, 40):
        want = {t: [j for j in range(pos + 1) if protocol.visible(spec, t, pos, j)] for t in spec.mask_types()}
        host = protocol.decode_host_inputs(spec, "scatterND", P, 8, pos, 0, 0, 0, 2)
        for t, mask in host["masks"].items():
            assert np.flatnonzero(mask.reshape(-1) == 0).tolist() == want[t]
        host = protocol.decode_host_inputs(spec, "tensorScatter", P, 8, pos, 0, 0, 5, 2)   # the prompt starts at cache row 5
        for t, mask in host["masks"].items():
            assert np.flatnonzero(mask.reshape(-1) == 0).tolist() == [5 + j for j in want[t]]
        host = protocol.decode_host_inputs(spec, "onehot", P, 8, pos, 0, 0, 0, 2)   # own layers: cache rows < pos + the new row (the last column); shared layers: the updated cache, rows <= pos
        for t in spec.mask_types():
            assert np.flatnonzero(host["masks"][t].reshape(-1) == 0).tolist() == [j for j in want[t] if j < pos] + [P]
            assert np.flatnonzero(host["shared_masks"][t].reshape(-1) == 0).tolist() == want[t]


# ---------------------------------------------------------------------------------------------------------------------
# Gemma 4
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def gemma_package(tmp_path_factory):
    root = tmp_path_factory.mktemp("kv_gemma4")
    write_tiny_gemma4(root / "hf", dtype="BF16")
    out = C.compile_model(str(root / "hf"), root / "pkg", max_lengths=(128,), chunks=(16, 8), kv_styles=STYLES, staging_rows=(8,), compute_types=("float32", "float16"), blocks_per_graph=(1, 3),
                          workers=2, progress=lambda m: None)
    return out, root / "hf", arch.ModelSpec.from_dict(json.loads((out / "model.json").read_text()))


def test_gemma4_plan_lists_every_style(gemma_package):
    out, _, _ = gemma_package
    plan = json.loads((out / "plan.json").read_text())
    ids = [v["id"] for v in plan["variants"]]
    assert ids == ["staged-r8-float32", "staged-r8-float16", "onehot-float32", "onehot-float16", "tensorScatter-float32", "tensorScatter-float16", "scatterND-float32", "scatterND-float16"]
    assert plan["default_variant"] == "staged-r8-float32" and plan["recommended"]["kv_style"] == "staged"
    assert all(v.get("value_layout", "natural") == "natural" for v in plan["variants"])   # the hybrids have the natural value layout in every style
    for style in STYLES:
        decode = plan["graphs"][f"{style}-float32" if style != "staged" else "staged-r8-float32"]["decode"]["128"]
        assert ("flush" in decode) == (style == "staged") and "block_groups" in decode
    for key in STYLES:
        assert key in plan["kv_protocols"]
    index = json.loads((out / "m2w.json").read_text())
    assert {"tensorScatter", "scatterND"} <= set(index["requires"]["webnn"]["ops"])
    # the graphs of the scatter styles take the selectors of the protocol: kv_indices / kv_write_index (shared by all layers), the one-hot style rows_to_keep / row_selector in decode too
    from m2w.ir import serialize

    names = lambda variant, path: set(serialize.load(out / plan["graphs"][variant]["decode"]["128"][path]).inputs)   # noqa: E731
    assert "kv_indices" in names("scatterND-float32", "head") and "kv_write_index" in names("tensorScatter-float32", "head")
    assert {"rows_to_keep", "row_selector"} <= names("onehot-float32", "head") and "staging_key" not in names("onehot-float32", "head") and "staging_key" in names("staged-r8-float32", "head")


@pytest.mark.parametrize("group", [1, 3])
def test_gemma4_every_style_agrees_with_the_independent_reference(gemma_package, capsys, group):
    out, hf, _ = gemma_package
    ids = tokens_of(45, 0)
    assert verify_package(out, str(hf), prompt="", steps=12, token_ids=ids, variants=["all"], chunks=[16, 8], decode_group=group, skip_float_reference=True) == 0
    assert capsys.readouterr().out.count("RESULT: pipeline OK") == 1


@pytest.mark.parametrize("n", [3, 16, 17, 33, 45])
@pytest.mark.parametrize("chunks", [(16,), (16, 8)])
def test_gemma4_styles_equal_staged(gemma_package, n, chunks):
    """prefill chunks (the last one padded behind / in front), decode steps across the window, with and without block groups: the same logits in every style"""
    out, _, spec = gemma_package
    tokens = tokens_of(n, n)
    runners = {style: Gemma4Runner.from_package(out, spec, variant="staged-r8-float32" if style == "staged" else f"{style}-float32", chunk_sizes=list(chunks), decode_group=3 if n % 2 else 1) for style in STYLES}
    logits = {style: r.prefill(tokens) for style, r in runners.items()}
    for step in range(14):
        for style in STYLES[1:]:
            assert cosine(logits[style], logits["staged"]) > 0.99999, (style, n, step)
            assert int(np.argmax(logits[style])) == int(np.argmax(logits["staged"])), (style, n, step)
        token = int(np.argmax(logits["staged"]))
        logits = {style: r.step(token) for style, r in runners.items()}
    assert runners["tensorScatter"].pad == protocol.prompt_padding("tensorScatter", runners["tensorScatter"].plan(n), n)


def test_gemma4_scatter_styles_refuse_the_window_cache(tmp_path):
    write_tiny_gemma4(tmp_path / "hf", dtype="BF16")
    with pytest.raises(ValueError, match="staged KV protocol only"):
        C.compile_model(str(tmp_path / "hf"), tmp_path / "pkg", max_lengths=(64,), chunks=(8,), kv_styles=("staged", "scatterND"), sliding_cache="window", workers=2, progress=lambda m: None)


# ---------------------------------------------------------------------------------------------------------------------
# Qwen3.5
# ---------------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def qwen_package(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("transformers", minversion="5.3")
    import tiny_qwen35 as T

    root = tmp_path_factory.mktemp("kv_qwen35")
    T.write_tiny_qwen35(root / "hf")
    out = C.compile_model(str(root / "hf"), root / "pkg", max_lengths=(128,), chunks=(16, 32), kv_styles=STYLES, staging_rows=(8,), compute_types=("float32",), blocks_per_graph=(1, 3), vision_grids=T.GRIDS,
                          progress=lambda m: None)
    return out, root / "hf", arch.ModelSpec.from_dict(json.loads((out / "model.json").read_text())), T


def test_qwen35_plan_lists_every_style(qwen_package):
    out, _, _, _ = qwen_package
    plan = json.loads((out / "plan.json").read_text())
    assert [v["id"] for v in plan["variants"]] == ["staged-r8-float32", "onehot-float32", "tensorScatter-float32", "scatterND-float32"]
    assert plan["default_variant"] == "staged-r8-float32" and plan["recommended"]["kv_style"] == "staged"
    for variant in plan["variants"]:
        assert ("flush" in plan["graphs"][variant["id"]]["decode"]["128"]) == (variant["kv_style"] == "staged")


@pytest.mark.parametrize("group", [1, 3])
def test_qwen35_every_style_agrees_with_the_transformers_reference(qwen_package, capsys, group):
    """the full attention layers write their cache in every style and the Gated DeltaNet layers see the same states: logits of the prefill (a padded last chunk, or the padding in front of the
    prompt with tensorScatter) and of the decode steps equal the transformers model's"""
    out, hf, _, _ = qwen_package
    ids = tokens_of(45, 1, 250)
    assert verify_package(out, str(hf), prompt="", steps=10, token_ids=ids, variants=["all"], chunks=[16, 32], decode_group=group, skip_float_reference=True) == 0
    assert capsys.readouterr().out.count("RESULT: pipeline OK") == 1


@pytest.mark.parametrize("n", [3, 16, 17, 33, 45])
@pytest.mark.parametrize("chunks", [(16,), (16, 32)])
def test_qwen35_styles_equal_staged(qwen_package, n, chunks):
    out, _, spec, _ = qwen_package
    tokens = tokens_of(n, n, 250)
    runners = {style: Qwen35Runner.from_package(out, spec, variant="staged-r8-float32" if style == "staged" else f"{style}-float32", chunk_sizes=list(chunks), decode_group=3 if n % 2 else 1) for style in STYLES}
    logits = {style: r.prefill(tokens) for style, r in runners.items()}
    for step in range(12):
        for style in STYLES[1:]:
            assert cosine(logits[style], logits["staged"]) > 0.99999, (style, n, step)
            assert int(np.argmax(logits[style])) == int(np.argmax(logits["staged"])), (style, n, step)
        token = int(np.argmax(logits["staged"]))
        logits = {style: r.step(token) for style, r in runners.items()}


def test_qwen35_pad_rows_in_front_of_the_prompt_are_no_ops_of_the_recurrence(qwen_package):
    """tensorScatter with a pad that spans more than a chunk (the whole first chunk is padding): the states of the linear layers after the prefill are the staged ones"""
    out, _, spec, _ = qwen_package
    tokens = tokens_of(35, 9, 250)   # chunks of 16 and 32: plan [16, 32] has no room for a pad, [32, 32] pads 29 rows: the first chunk is padding
    plan = [32, 32]
    staged = Qwen35Runner.from_package(out, spec, variant="staged-r8-float32", chunk_sizes=[16, 32])
    scatter = Qwen35Runner.from_package(out, spec, variant="tensorScatter-float32", chunk_sizes=[16, 32])
    a, b = staged.prefill(tokens, plan), scatter.prefill(tokens, plan)
    assert scatter.pad == 29 and cosine(a, b) > 0.99999
    for layer in staged.conv:
        assert np.abs(staged.conv[layer].astype(np.float32) - scatter.conv[layer].astype(np.float32)).max() < 5e-3
        assert np.abs(staged.rec[layer].astype(np.float32) - scatter.rec[layer].astype(np.float32)).max() < 5e-3


@pytest.mark.parametrize("style", STYLES[1:])
def test_qwen35_images_in_every_style(qwen_package, style):
    """an image prompt (MRoPE positions, image rows replacing the embeddings): the logits of a prefill and the decode steps after it equal the staged ones"""
    out, _, spec, T = qwen_package
    from test_qwen35_vision import PATCH, pixels

    from m2w.frontends.hf_llm import vision as V

    grid = T.GRIDS[1]
    patches = V.patchify(pixels(grid, 0), grid[0], grid[1], PATCH, 2, 2).astype(np.float16)
    pad = spec.vision["image_token_id"]
    tokens = [4, 5, spec.vision["vision_start_token_id"], pad, spec.vision["vision_end_token_id"], 6, 7, 8, 9]
    staged = Qwen35Runner.from_package(out, spec, variant="staged-r8-float32", chunk_sizes=[16, 32])
    other = Qwen35Runner.from_package(out, spec, variant=f"{style}-float32", chunk_sizes=[16, 32])
    a, b = staged.prefill(tokens, images=[(patches, grid)]), other.prefill(tokens, images=[(patches, grid)])
    for step in range(8):
        assert cosine(a, b) > 0.99999 and int(np.argmax(a)) == int(np.argmax(b)), (style, step)
        token = int(np.argmax(a))
        a, b = staged.step(token), other.step(token)


# ---------------------------------------------------------------------------------------------------------------------
# the one surface
# ---------------------------------------------------------------------------------------------------------------------
def test_rebuild_graphs_keeps_the_variants_the_package_has(gemma_package, tmp_path):
    import shutil

    out, _, _ = gemma_package
    copy = tmp_path / "pkg"
    shutil.copytree(out, copy)
    before = json.loads((copy / "plan.json").read_text())
    C.rebuild_graphs(copy, progress=lambda m: None)
    after = json.loads((copy / "plan.json").read_text())
    assert [v["id"] for v in after["variants"]] == [v["id"] for v in before["variants"]] and after["blocks_per_graph"] == before["blocks_per_graph"] and after["default_variant"] == before["default_variant"]
    assert after["max_lengths"] == before["max_lengths"] and after["prefill_chunks"] == before["prefill_chunks"]
    C.rebuild_graphs(copy, kv_styles=("scatterND",), compute_types=("float32",), progress=lambda m: None)   # told otherwise: only what is asked
    assert [v["id"] for v in json.loads((copy / "plan.json").read_text())["variants"]] == ["scatterND-float32"]


def test_committed_qwen35_package_is_what_the_compiler_writes_today(tmp_path):
    """tests/golden/tiny-qwen35-package is a fixture of the TS runtime tests (every KV style, groups, an image tower, the verify graphs of speculative decoding): regenerate with scripts/make-tiny-package.py"""
    pytest.importorskip("torch")
    pytest.importorskip("transformers", minversion="5.3")
    import tiny_qwen35 as T

    committed = Path(__file__).resolve().parents[2] / "tests" / "golden" / "tiny-qwen35-package"
    T.write_tiny_qwen35(tmp_path / "hf")
    out = C.compile_model(str(tmp_path / "hf"), tmp_path / "pkg", max_lengths=(128,), chunks=(16, 32), kv_styles=STYLES, staging_rows=(8,), compute_types=("float32", "float16"), blocks_per_graph=(1, 2, 3, 5),
                          vision_grids=T.GRIDS, vision_weights="int8", workers=2, spec_verify_rows=(4, 8), progress=lambda m: None)
    fresh = {f["path"]: f["sha256"] for f in json.loads((out / "m2w.json").read_text())["files"]}
    old = {f["path"]: f["sha256"] for f in json.loads((committed / "m2w.json").read_text())["files"]}
    assert fresh == old, "tests/golden/tiny-qwen35-package is stale: run `python scripts/make-tiny-package.py`"
