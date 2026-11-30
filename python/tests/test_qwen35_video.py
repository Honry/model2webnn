"""Qwen3.5 with a VIDEO in the prompt: frames -> temporal groups of 2 (an odd count repeats the last frame) -> the image tower once per group -> embeddings spliced into the runs of <|video_pad|>;
"<t seconds>" text before every group, MRoPE with the position continuing after every group (transformers' get_rope_index, one video_grid_thw row [1, h, w] per group). The Python reference runner
(compiled graphs on the numpy interpreter) against transformers' Qwen3_5ForConditionalGeneration fed with the SAME dequantized package weights: prefill logits and decode steps."""
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers", minversion="5.3")
sys.path.insert(0, str(Path(__file__).parent))
import tiny_qwen35 as T  # noqa: E402
from test_qwen35_images import image, package, reference  # noqa: E402,F401  (the fixtures: the compiled tiny package and the transformers model with its weights)

from m2w.reference import protocol  # noqa: E402
from m2w.reference.qwen35_runner import Qwen35Runner  # noqa: E402

START, END, IMAGE, VIDEO = T.TOKENS["vision_start_token_id"], T.TOKENS["vision_end_token_id"], T.TOKENS["image_token_id"], T.TOKENS["video_token_id"]
STAMP = [20, 21, 22]   # stands for the tokens of "<t seconds>" (the tiny model has no tokenizer: any ids do, both models get the same)


def frames_of(n, seed, size=(40, 56)):
    from PIL import Image

    rng = np.random.default_rng(seed)
    base = rng.integers(0, 255, (size[0] // 8 + 1, size[1] // 8 + 1, 3)).astype(np.uint8)
    return [Image.fromarray(np.kron(base, np.ones((8, 8, 1), np.uint8))[:size[0], :size[1]]).rotate(3 * k) for k in range(n)]   # every frame differs


def video_tokens(spec, video):
    """the tokens of a video as the processor writes them, with STAMP for the timestamp text of every group"""
    n = protocol.video_group_tokens(spec, video["grid"])
    out = []
    for _ in video["groups"]:
        out += STAMP + [START] + [VIDEO] * n + [END]
    return out


def hf_logits(model, tokens, images=(), videos=()):
    ids = torch.tensor([tokens])
    groups = [g for video in videos for g in video["groups"]]
    kwargs = {}
    if images:
        kwargs.update(pixel_values=torch.from_numpy(np.concatenate([p for p, _ in images]).astype(np.float32)), image_grid_thw=torch.tensor([[1, *g] for _, g in images]))
    if groups:   # one row per temporal group: [1, h, w] (every group is attended on its own, the position continues after each)
        kwargs.update(pixel_values_videos=torch.from_numpy(np.concatenate([p for p, _ in groups]).astype(np.float32)), video_grid_thw=torch.tensor([[1, *g] for _, g in groups]))
    types = (ids == IMAGE).int() + 2 * (ids == VIDEO).int()
    with torch.no_grad():
        return model(input_ids=ids, mm_token_type_ids=types, **kwargs).logits[0, -1].numpy()


def test_timestamps_equal_the_processor():
    from transformers import Qwen3VLProcessor

    for indices, fps in (([0, 1, 2, 3], 2.0), ([0, 1, 2], 2.0), ([0], 24.0), ([0, 12, 24, 36, 48, 60], 24.0), ([3, 5, 9, 14, 20], 2.5), (list(range(0, 90, 15)), 30.0)):
        want = Qwen3VLProcessor._calculate_timestamps(None, list(indices), fps, 2)
        assert protocol.video_timestamps(indices, fps, 2) == pytest.approx(want, abs=0)
    assert protocol.video_timestamps([0, 1, 2], 2.0) == [0.25, 1.0]   # the odd frame repeats: group 2 = frames 2, 2
    assert [protocol.format_seconds(t) for t in (0.25, 1.0, 12.34, 0.05)] == ["<0.2 seconds>", "<1.0 seconds>", "<12.3 seconds>", "<0.1 seconds>"]   # one decimal, like the processor's f"{t:.1f}"


def test_prompt_text_and_group_layout(package):
    out, spec = package
    video = protocol.prepare_video(frames_of(5, 0), spec, T.GRIDS, fps=2.0, grid=T.GRIDS[0])
    assert len(video["groups"]) == 3 and video["timestamps"] == [0.25, 1.25, 2.0]   # 5 frames: groups (0, 1) (2, 3) (4, 4)
    patches, grid = video["groups"][0]
    assert grid == T.GRIDS[0] and patches.shape == (16, 3 * 2 * 8 * 8)
    text = protocol.video_prompt_text(spec, video["timestamps"], grid)
    pad = "<|video_pad|>" * protocol.video_group_tokens(spec, grid)
    assert text == "<0.2 seconds><|vision_start|>" + pad + "<|vision_end|><1.2 seconds><|vision_start|>" + pad + "<|vision_end|><2.0 seconds><|vision_start|>" + pad + "<|vision_end|>"
    assert protocol.video_group_tokens(spec, grid) == 4
    # a group's two frames are the temporal axis of the patch: the same frame twice is what an image gives
    from m2w.frontends.hf_llm import vision as V

    flat = np.random.default_rng(1).standard_normal((3, 32, 32)).astype(np.float32)
    np.testing.assert_array_equal(V.patchify(np.stack([flat, flat]), 4, 4, 8, 2, 2), V.patchify(flat, 4, 4, 8, 2, 2))
    assert not np.array_equal(V.patchify(np.stack([flat, flat * 0.5]), 4, 4, 8, 2, 2), V.patchify(flat, 4, 4, 8, 2, 2))


@pytest.mark.parametrize("frames,grid,sizes,before,after", [
    (4, T.GRIDS[0], [16, 32], 3, 4),        # two groups, one padded chunk
    (3, T.GRIDS[1], [16], 2, 3),            # an odd count: the last frame repeats; the groups straddle the chunks
    (1, T.GRIDS[2], [16, 32], 5, 2),        # a single frame = one group (frame repeated)
    (6, T.GRIDS[0], [16, 32], 1, 6),        # three groups
])
def test_video_prefill_and_decode_match_transformers(package, reference, frames, grid, sizes, before, after):
    out, spec = package
    runner = Qwen35Runner.from_package(out, spec, chunk_sizes=sizes)
    rng = np.random.default_rng(frames * 10 + before)
    video = protocol.prepare_video(frames_of(frames, frames), spec, T.GRIDS, fps=2.0, grid=grid)
    tokens = [int(t) for t in rng.integers(2, 280, before)] + video_tokens(spec, video) + [int(t) for t in rng.integers(2, 280, after)]
    logits = runner.prefill(tokens, videos=[video["groups"]])
    sequence = list(runner.prompt)
    assert sequence == tokens   # nothing to expand: the prompt of a video is written out
    want = hf_logits(reference, sequence, videos=[video])
    assert np.abs(logits - want).max() < 0.1 and int(logits.argmax()) == int(want.argmax()), np.abs(logits - want).max()
    assert runner.rope_delta != 0
    for _ in range(10):   # decode (the staging buffer flushes): positions = index + rope_delta
        token = int(want.argmax())
        sequence.append(token)
        logits = runner.step(token)
        want = hf_logits(reference, sequence, videos=[video])
        assert np.abs(logits - want).max() < 0.15 and int(logits.argmax()) == int(want.argmax()), np.abs(logits - want).max()


def test_an_image_and_a_video_in_one_prompt_and_two_videos(package, reference):
    out, spec = package
    runner = Qwen35Runner.from_package(out, spec, chunk_sizes=[16, 32])
    first = protocol.prepare_video(frames_of(4, 1), spec, T.GRIDS, fps=2.0, grid=T.GRIDS[0])
    second = protocol.prepare_video(frames_of(2, 2, (48, 32)), spec, T.GRIDS, fps=1.0, grid=T.GRIDS[2])
    picture = image(T.GRIDS[1], 3)
    tokens = [5, 6, START, IMAGE, END, 7] + video_tokens(spec, first) + [8, 9] + video_tokens(spec, second) + [10]
    logits = runner.prefill(tokens, images=[picture], videos=[first["groups"], second["groups"]])
    sequence = list(runner.prompt)
    want = hf_logits(reference, sequence, images=[picture], videos=[first, second])
    assert np.abs(logits - want).max() < 0.1 and int(logits.argmax()) == int(want.argmax()), np.abs(logits - want).max()
    for _ in range(3):
        token = int(want.argmax())
        sequence.append(token)
        logits = runner.step(token)
        want = hf_logits(reference, sequence, images=[picture], videos=[first, second])
        assert int(logits.argmax()) == int(want.argmax())


def test_positions_of_a_video_follow_get_rope_index(package, reference):
    """the position continues after every group (the time is in the text between the groups), h / w as for an image: against transformers"""
    out, spec = package
    video = protocol.prepare_video(frames_of(6, 4), spec, T.GRIDS, fps=2.0, grid=T.GRIDS[1])
    tokens = [3, 4] + video_tokens(spec, video) + [5]
    ordered = protocol.ordered_grids(spec, tokens, [], [g for _, g in video["groups"]])
    mine, delta = protocol.mrope_positions(spec, tokens, ordered)
    ids = torch.tensor([tokens])
    want, want_delta = reference.model.get_rope_index(ids, mm_token_type_ids=(ids == VIDEO).int() * 2, video_grid_thw=torch.tensor([[1, *g] for _, g in video["groups"]]))
    np.testing.assert_array_equal(mine, want[:, 0].numpy())
    assert delta == int(want_delta[0, 0])
    assert len(ordered) == 3 and mine[0, 2 + 3 + 1] == mine[0, 2 + 3 + 1 + 5]   # t is constant inside a group


def test_video_errors_are_clear(package):
    out, spec = package
    runner = Qwen35Runner.from_package(out, spec, chunk_sizes=[16])
    video = protocol.prepare_video(frames_of(4, 5), spec, T.GRIDS, fps=2.0, grid=T.GRIDS[0])
    with pytest.raises(ValueError, match="more video group runs|more images / video groups"):
        runner.prefill([5, START, VIDEO, VIDEO, VIDEO, VIDEO, END, 6], videos=[video["groups"]])   # one run of pads for two groups
    with pytest.raises(ValueError, match="more video group runs"):
        runner.prefill([5, 6] + video_tokens(spec, video), videos=[video["groups"][:1]])
    runner.vision = None
    with pytest.raises(ValueError, match="no image tower"):
        runner.prefill([5, 6] + video_tokens(spec, video), videos=[video["groups"]])


def test_refresh_vision_adds_the_video_tokens_to_an_older_package(package, tmp_path):
    import json
    import shutil

    from m2w import compile as C

    out, _ = package
    copy = tmp_path / "pkg"
    shutil.copytree(out, copy)
    model = json.loads((copy / "model.json").read_text())
    want = {k: model["vision"].pop(k) for k in ("video_token_id", "video_prompt")}
    (copy / "model.json").write_text(json.dumps(model, indent=1))
    T.write_tiny_qwen35(tmp_path / "hf")
    assert C.refresh_vision_spec(copy, str(tmp_path / "hf"), progress=lambda m: None) is True
    assert {k: json.loads((copy / "model.json").read_text())["vision"][k] for k in want} == want == {"video_token_id": 291, "video_prompt": "<|vision_start|><|video_pad|><|vision_end|>"}
    assert any(f["path"] == "model.json" and f["bytes"] == (copy / "model.json").stat().st_size for f in json.loads((copy / "m2w.json").read_text())["files"])
    said = []
    assert C.refresh_vision_spec(copy, str(tmp_path / "hf"), progress=said.append) is False
    assert said and "already" in said[0]   # the package has the fields
    # a source config without video_token_id: another message (nothing to add from it)
    import shutil as _sh
    _sh.copytree(tmp_path / "hf", tmp_path / "hf_novideo")
    config = json.loads((tmp_path / "hf_novideo" / "config.json").read_text())
    config.pop("video_token_id", None)
    (tmp_path / "hf_novideo" / "config.json").write_text(json.dumps(config))
    model = json.loads((copy / "model.json").read_text())
    for k in want:
        model["vision"].pop(k)
    (copy / "model.json").write_text(json.dumps(model, indent=1))
    said = []
    assert C.refresh_vision_spec(copy, str(tmp_path / "hf_novideo"), progress=said.append) is False
    assert said and "no video_token_id" in said[0] and "already" not in said[0]
