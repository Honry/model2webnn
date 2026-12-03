"""The host side of the runtime protocol as pure functions: everything a runtime has to write into the graph inputs of one dispatch chain.
The TS runtime (src/runtime/protocol.ts) implements the same functions; tests/golden/protocol_vectors.json (generated from here) keeps the two identical.

Conventions:
  * the KV cache has P = max_length - 1 rows, cache row j holds the key / value of position j; the staging buffer has R rows;
  * masks are additive, float16: 0 = visible, -65504 = hidden; one mask and one rope table per LAYER TYPE (sliding vs full attention);
  * prefill chunk of C rows, the last chunk is LEFT-padded: [pad rows | real rows]; pad rows see only themselves, their RoPE position is the first real position;
    prefill mask columns = [cache rows 0..P-1 | chunk rows 0..C-1];
  * decode (staged KV): mask columns = [main cache rows 0..P-1 | staging rows 0..R-1]; the new token goes into staging row `filled`, which holds position base+filled;
  * decode (onehot KV): no staging buffer, the new token is written into cache row `pos` by the graph; mask columns = [cache rows 0..P-1 | the new row];
  * scatterND KV (prefill and decode): the graph scatters the new rows into the cache at the rows of `kv_indices` and attends over the updated cache (mask columns = cache rows 0..P-1);
    row j holds position j as in the one-hot protocol; the left-padded last chunk parks its pad rows in the cache rows behind the real rows (clamped to P-1), where they are masked;
  * tensorScatter KV (prefill and decode): the graph scatters the new rows into the cache at `kv_write_index` (the rows go in contiguously) and attends over the
    updated cache (mask columns = cache rows 0..P-1). Every prefill chunk is full: the padding of the prompt is in FRONT of it (`pad` rows, cache rows 0..pad-1),
    token i sits in cache row pad + i, and the decode step of position pos writes row pad + pos.
  * sliding window caches (the staged protocol only; plan.profile.sliding_cache = "window"): the sliding layers hold a RING of `ring` rows, position p lives in slot p mod ring, and
    the functions that take `ring` (prefill_masks, prefill_selectors, decode_masks, flush_selectors, incache_prefill_masks) give those layers masks / selectors with `ring` instead of
    P cache rows. P is still max_length - 1; cache_rows() tells which layer type has how many rows. Nothing else changes (RoPE, staging buffer, chunk rows).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from ..frontends.hf_llm import rope as rope_lib, vision
from ..frontends.hf_llm.arch import ModelSpec

NEG = np.float16(-65504)


def cache_rows(layer_type: str, P: int, ring: int = 0) -> int:
    """Rows of the cache of a layer type: the ring for sliding layers of a window package (ring < P), else all P."""
    return ring if ring and ring < P and layer_type == "sliding_attention" else P


def slot_positions(rows: int, written: int) -> np.ndarray:
    """The position that every slot of a ring of `rows` rows holds after the positions 0..written-1 were written (position p goes to slot p mod rows): the newest one, -1 = empty.
    With rows = P (the full cache; written <= P) slot j holds position j."""
    slots = np.arange(rows)
    held = slots + ((written - 1 - slots) // rows) * rows
    return np.where(slots < written, held, -1)


def visible(spec: ModelSpec, layer_type: str, q_pos: int, k_pos: int) -> bool:
    if k_pos > q_pos:
        return False
    return layer_type != "sliding_attention" or q_pos - k_pos < spec.sliding_window


def rope_tables(spec: ModelSpec, positions: list, rows: int, pad: int) -> dict:
    """layer type -> (cos, sin) float16 [1,1,rows,head_dim]; the first `pad` rows reuse the first real position."""
    out = {}
    for ltype, entry in spec.rope.items():
        inv, factor = rope_lib.inv_freq_for(entry, spec.decoder_dims(ltype).head_dim)   # the head dim can differ per layer type (Gemma 4)
        cos, sin = rope_lib.cos_sin(positions, inv, factor)
        index = np.maximum(0, np.arange(rows) - pad)
        out[ltype] = (cos[index][None, None].astype(np.float16), sin[index][None, None].astype(np.float16))
    return out


def prefill_masks(spec: ModelSpec, P: int, C: int, start: int, valid: int, ring: int = 0) -> dict:
    """layer type -> mask float16 [1,1,C,rows+C] of the chunk that holds `valid` real tokens (positions start..start+valid-1); rows = cache_rows(). The cache columns are the cache rows
    (row j holds position j) or, for a ring layer, its slots, which hold the positions slot_positions(ring, start)."""
    pad = C - valid
    masks = {}
    for ltype in spec.mask_types():
        rows = cache_rows(ltype, P, ring)
        held = slot_positions(rows, start)
        mask = np.full((C, rows + C), NEG, np.float16)
        for row in range(C):
            if row < pad:
                mask[row, rows + row] = 0        # pad row sees only itself
                continue
            q_pos = start + (row - pad)
            for j in range(rows):                 # cache rows of earlier chunks
                if held[j] >= 0 and visible(spec, ltype, q_pos, int(held[j])):
                    mask[row, j] = 0
            for c in range(pad, row + 1):         # real rows of this chunk up to the row itself
                if visible(spec, ltype, q_pos, start + (c - pad)):
                    mask[row, rows + c] = 0
        masks[ltype] = mask[None, None]
    return masks


def prefill_selectors(P: int, C: int, start: int, valid: int, wrap: bool = False):
    """(rows_to_keep [1,1,P,1], row_selector [1,1,P,C]) float16: chunk row pad+i writes cache row start+i (`wrap`: slot (start+i) mod P of a ring). P = the rows of THIS cache."""
    pad = C - valid
    keep = np.ones((1, 1, P, 1), np.float16)
    selector = np.zeros((1, 1, P, C), np.float16)
    for i in range(valid):
        slot = (start + i) % P if wrap else start + i
        keep[0, 0, slot, 0] = 0
        selector[0, 0, slot, pad + i] = 1
    return keep, selector


def decode_masks(spec: ModelSpec, P: int, R: int, pos: int, base: int, filled: int, ring: int = 0) -> dict:
    """layer type -> mask float16 [1,1,1,rows+R] for the token at position `pos` = base + filled; rows = cache_rows() (the slots of a ring hold slot_positions(ring, base))."""
    masks = {}
    for ltype in spec.mask_types():
        rows = cache_rows(ltype, P, ring)
        held = slot_positions(rows, base)
        mask = np.full((rows + R,), NEG, np.float16)
        for j in range(rows):
            if held[j] >= 0 and visible(spec, ltype, pos, int(held[j])):
                mask[j] = 0
        for i in range(filled + 1):
            if visible(spec, ltype, pos, base + i):
                mask[rows + i] = 0
        masks[ltype] = mask.reshape(1, 1, 1, -1)
    return masks


def decode_selectors(R: int, filled: int):
    """(staging_rows_to_keep [1,1,R,1], staging_row_selector [1,1,R,1]): the new token goes into staging row `filled`."""
    keep = np.ones((1, 1, R, 1), np.float16)
    selector = np.zeros((1, 1, R, 1), np.float16)
    keep[0, 0, filled, 0], selector[0, 0, filled, 0] = 0, 1
    return keep, selector


def flush_selectors(P: int, R: int, base: int, wrap: bool = False, count: Optional[int] = None):
    """(rows_to_keep [1,1,P,1], row_selector [1,1,P,R]): staging row i -> main cache row base+i (rows beyond the cache are dropped); `wrap`: slot (base+i) mod P of a ring
    (R <= P: the slots of one flush are different). P = the rows of THIS cache. `count` (speculative decoding: a partial flush when the staging buffer holds fewer than R valid rows): only the
    first `count` staging rows are moved, the others stay out of the cache."""
    keep = np.ones((1, 1, P, 1), np.float16)
    selector = np.zeros((1, 1, P, R), np.float16)
    for i in range(R if count is None else count):
        slot = (base + i) % P if wrap else base + i
        if slot < P:
            keep[0, 0, slot, 0] = 0
            selector[0, 0, slot, i] = 1
    return keep, selector


# ---------------------------------------------------------------------------------------------------------------------
# speculative decoding: the VERIFY pass (staged KV): C rows [last token, draft ...] in one dispatch
# ---------------------------------------------------------------------------------------------------------------------
def verify_rope_tables(spec: ModelSpec, first: int, valid: int, C: int) -> dict:
    """RoPE tables [1,1,C,head_dim] of a verify pass whose valid rows have the positions first .. first+valid-1; the unused rows after them repeat the last real position (their output is ignored)."""
    return rope_tables(spec, [first + min(i, valid - 1) for i in range(C)], C, 0)


def verify_masks(spec: ModelSpec, P: int, R: int, C: int, base: int, filled: int, valid: int, ring: int = 0) -> dict:
    """layer type -> mask float16 [1,1,C,rows+R] of a verify pass: row i (< valid) is the token at position base + filled + i, it sees the main cache like a decode step at that position and the staging rows
    0 .. filled + i (the rows of the draft up to itself: causal inside the chunk). The unused rows i >= valid are the mask of the last valid row (finite; their output is ignored and they write nothing)."""
    masks = {}
    for ltype in spec.mask_types():
        rows = cache_rows(ltype, P, ring)
        held = slot_positions(rows, base)
        mask = np.full((C, rows + R), NEG, np.float16)
        for i in range(valid):
            pos = base + filled + i
            for j in range(rows):
                if held[j] >= 0 and visible(spec, ltype, pos, int(held[j])):
                    mask[i, j] = 0
            for k in range(filled + i + 1):
                if visible(spec, ltype, pos, base + k):
                    mask[i, rows + k] = 0
        mask[valid:] = mask[valid - 1]
        masks[ltype] = mask.reshape(1, 1, C, rows + R)
    return masks


def verify_selectors(R: int, C: int, filled: int, valid: int):
    """(staging_rows_to_keep [1,1,R,1], staging_row_selector [1,1,R,C]): verify row i (< valid) is written into staging row filled + i; the unused rows write nothing (their selector column is zero).
    Needs filled + valid <= R."""
    if filled + valid > R:
        raise ValueError(f"the staging buffer ({R} rows, {filled} filled) has no room for {valid} rows")
    keep = np.ones((1, 1, R, 1), np.float16)
    selector = np.zeros((1, 1, R, C), np.float16)
    for i in range(valid):
        keep[0, 0, filled + i, 0] = 0
        selector[0, 0, filled + i, i] = 1
    return keep, selector


def verify_controls(C: int, valid: int) -> dict:
    """The controls of the Gated DeltaNet verify blocks (Qwen3.5 speculative decoding) of a pass of C rows whose first `valid` rows are fed: valid_mask [1,1,C,1] (1 for the fed rows, 0 for the rest: beta and g
    of the recurrence are zeroed, an unfed row does nothing to the state) and conv_select [1,3,C+3,1] (one-hot: element [0, j, valid + j, 0] = 1 picks the new conv state, the 3 rows `valid` .. `valid` + 2 of
    [3 state rows | C rows]; valid = C: the last three rows, what decode does). The same pass with a smaller `valid` leaves the states as if only those rows had been fed."""
    if not 1 <= valid <= C:
        raise ValueError(f"{valid} valid rows in a pass of {C}")
    mask = np.zeros((1, 1, C, 1), np.float16)
    mask[0, 0, :valid, 0] = 1
    select = np.zeros((1, 3, C + 3, 1), np.float16)
    for j in range(3):
        select[0, j, valid + j, 0] = 1
    return {"valid_mask": mask, "conv_select": select}


def lookup_draft(history: list, ngram: int, max_draft: int) -> list:
    """Prompt lookup: the draft of the end of `history` (prompt + answer so far): the up to `max_draft` tokens that followed the MOST RECENT earlier occurrence of its last `ngram` tokens ([] when there is
    none, or max_draft < 1). An occurrence is earlier when it starts before the suffix itself and is followed by at least one token; the draft may run up to the end of the history."""
    n = len(history)
    if max_draft < 1 or n <= ngram:
        return []
    key = history[n - ngram:]
    for start in range(n - ngram - 1, -1, -1):
        if history[start:start + ngram] == key:
            return history[start + ngram:start + ngram + max_draft]
    return []


# ---------------------------------------------------------------------------------------------------------------------
# prefill planning (several chunk sizes)
# ---------------------------------------------------------------------------------------------------------------------
def default_chunk_sizes(plan: dict, available) -> list:
    """The prefill chunk sizes used when the caller gives none: plan.recommended.prefill_chunks that exist in `available` (the chunk sizes of the graphs at the max length in use), else the smallest chunk.
    The same rule as the TypeScript runtimes (the chunk plan of the browser)."""
    have = sorted(int(c) for c in available)
    chosen = [int(c) for c in (plan.get("recommended") or {}).get("prefill_chunks", []) if int(c) in have]
    return sorted(set(chosen)) or [have[0]]


def plan_prefill(sizes, token_count: int, fixed_tokens: int = 200) -> list:
    """The chunk sizes to use for a prompt of `token_count` tokens: every chunk but the last is full, the last one is left-padded (tensorScatter: the first
    chunk holds the padding). A dispatch costs fixed_tokens + size 'token units' (the int4 weights are dequantized again by every dispatch); minimises the
    sum; ties: fewer chunks, bigger chunks first."""
    ordered = sorted(sizes, reverse=True)
    memo: dict = {}

    def best(remaining: int):
        if remaining in memo:
            return memo[remaining]
        result = None
        for size in ordered:
            cost = fixed_tokens + size
            if size >= remaining:
                candidate = (cost, [size])
            else:
                rest_cost, rest_plan = best(remaining - size)
                candidate = (cost + rest_cost, [size] + rest_plan)
            if result is None or candidate[0] < result[0] or (candidate[0] == result[0] and len(candidate[1]) < len(result[1])):
                result = candidate
        memo[remaining] = result
        return result

    return best(token_count)[1]


# ---------------------------------------------------------------------------------------------------------------------
# onehot KV (decode writes cache row `pos` itself)
# ---------------------------------------------------------------------------------------------------------------------
def decode_masks_onehot(spec: ModelSpec, P: int, pos: int) -> dict:
    """layer type -> mask float16 [1,1,1,P+1]: cache rows 0..pos-1 (that the layer type sees) and the new token (column P)."""
    masks = {}
    for ltype in spec.mask_types():
        mask = np.full((P + 1,), NEG, np.float16)
        for j in range(pos):
            if visible(spec, ltype, pos, j):
                mask[j] = 0
        mask[P] = 0
        masks[ltype] = mask.reshape(1, 1, 1, -1)
    return masks


def decode_selectors_onehot(P: int, pos: int):
    """(rows_to_keep [1,1,P,1], row_selector [1,1,P,1]): the new token goes to cache row `pos`."""
    keep = np.ones((1, 1, P, 1), np.float16)
    selector = np.zeros((1, 1, P, 1), np.float16)
    keep[0, 0, pos, 0], selector[0, 0, pos, 0] = 0, 1
    return keep, selector


# ---------------------------------------------------------------------------------------------------------------------
# tensorScatter KV
# ---------------------------------------------------------------------------------------------------------------------
def scatter_prefill_rope(spec: ModelSpec, C: int, start: int, pad: int) -> dict:
    """RoPE tables of the chunk that covers cache rows start..start+C-1 (token i is in row pad + i): the pad rows reuse the first real position."""
    first_real = max(0, pad - start)
    first_token = max(0, start - pad)
    return rope_tables(spec, list(range(first_token, first_token + C - first_real)), C, first_real)


def scatter_prefill_masks(spec: ModelSpec, P: int, C: int, start: int, pad: int) -> dict:
    """layer type -> mask float16 [1,1,C,P] of the chunk that covers cache rows start..start+C-1: columns are cache rows; a pad row sees only itself."""
    masks = {}
    for ltype in spec.mask_types():
        mask = np.full((C, P), NEG, np.float16)
        for row in range(C):
            cache_row = start + row
            token = cache_row - pad
            if token < 0:
                mask[row, cache_row] = 0
                continue
            for j in range(pad, cache_row + 1):
                if visible(spec, ltype, token, j - pad):
                    mask[row, j] = 0
        masks[ltype] = mask[None, None]
    return masks


def scatter_decode_masks(spec: ModelSpec, P: int, pos: int, pad: int) -> dict:
    """layer type -> mask float16 [1,1,1,P] for the token at position `pos` (cache row pad + pos, written by the graph before attention)."""
    masks = {}
    for ltype in spec.mask_types():
        mask = np.full((P,), NEG, np.float16)
        for j in range(pad, pad + pos + 1):
            if visible(spec, ltype, pos, j - pad):
                mask[j] = 0
        masks[ltype] = mask.reshape(1, 1, 1, -1)
    return masks


# ---------------------------------------------------------------------------------------------------------------------
# scatterND KV
# ---------------------------------------------------------------------------------------------------------------------
def scatternd_prefill_masks(spec: ModelSpec, P: int, C: int, start: int, valid: int) -> dict:
    """layer type -> mask float16 [1,1,C,P] of the chunk that holds `valid` real tokens at positions start..start+valid-1: columns are cache rows (the chunk's rows are scattered in
    before attention); a pad row sees only the cache row it is parked in."""
    pad = C - valid
    masks = {}
    for ltype in spec.mask_types():
        mask = np.full((C, P), NEG, np.float16)
        for row in range(C):
            if row < pad:
                mask[row, min(P - 1, start + valid + row)] = 0
                continue
            q_pos = start + (row - pad)
            for j in range(q_pos + 1):
                if visible(spec, ltype, q_pos, j):
                    mask[row, j] = 0
        masks[ltype] = mask[None, None]
    return masks


def scatternd_prefill_indices(num_kv_heads: int, P: int, C: int, start: int, valid: int) -> np.ndarray:
    """int32 [1,kvHeads,C,3] = (0, head, cache row) of every chunk row: real rows go to start.., pad rows are parked behind them (clamped to P-1)."""
    pad = C - valid
    out = np.zeros((1, num_kv_heads, C, 3), np.int32)
    for h in range(num_kv_heads):
        for row in range(C):
            out[0, h, row] = (0, h, min(P - 1, start + valid + row) if row < pad else start + (row - pad))
    return out


def scatternd_decode_masks(spec: ModelSpec, P: int, pos: int) -> dict:
    """layer type -> mask float16 [1,1,1,P] for the token at position `pos` (cache row pos, written by the graph before attention)."""
    masks = {}
    for ltype in spec.mask_types():
        mask = np.full((P,), NEG, np.float16)
        for j in range(pos + 1):
            if visible(spec, ltype, pos, j):
                mask[j] = 0
        masks[ltype] = mask.reshape(1, 1, 1, -1)
    return masks


def scatternd_decode_indices(num_kv_heads: int, pos: int) -> np.ndarray:
    """int32 [1,kvHeads,1,3]: the new token goes to cache row `pos` of every head."""
    out = np.zeros((1, num_kv_heads, 1, 3), np.int32)
    for h in range(num_kv_heads):
        out[0, h, 0] = (0, h, pos)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# attention that reads another layer's UPDATED cache in a prefill chunk (KV-shared layers, Gemma 4)
# ---------------------------------------------------------------------------------------------------------------------
def incache_prefill_masks(spec: ModelSpec, P: int, C: int, start: int, valid: int, ring: int = 0) -> dict:
    """layer type -> mask float16 [1,1,C,rows]: columns are the rows of the (already updated) cache. A real row sees the rows up to its position (window of its layer type); a pad row sees
    row 0 only (any visible column keeps the softmax finite; its output is never used). A ring layer: the slots hold slot_positions(ring, start + valid) after the update of the chunk."""
    pad = C - valid
    masks = {}
    for ltype in spec.mask_types():
        rows = cache_rows(ltype, P, ring)
        held = slot_positions(rows, start + valid)
        mask = np.full((C, rows), NEG, np.float16)
        for row in range(C):
            if row < pad:
                mask[row, 0] = 0
                continue
            q_pos = start + (row - pad)
            for j in range(rows):
                if held[j] >= 0 and visible(spec, ltype, q_pos, int(held[j])):
                    mask[row, j] = 0
        masks[ltype] = mask[None, None]
    return masks


# ---------------------------------------------------------------------------------------------------------------------
# Gated DeltaNet (linear attention) layers in a prefill chunk (Qwen3.5)
# ---------------------------------------------------------------------------------------------------------------------
def linear_prefill_controls(C: int, valid: int):
    """(valid_mask [1,1,C,1], conv_perm [1,C+3,C+3]) float16 of a chunk of C rows that holds `valid` real rows (the pad rows are in front).
    valid_mask: 1 for a real row, 0 for a pad row (the graph zeroes beta and g there: the pad rows do nothing to the recurrent state).
    conv_perm: a permutation matrix applied to [3 conv-state rows | C chunk rows]: the pad rows move in front of the state rows, so that the causal conv of the first real row sees the
    state rows and not the pad rows (row r of the result = row `source(r)` of the input); the identity when the chunk is full."""
    pad = C - valid
    mask = np.zeros((1, 1, C, 1), np.float16)
    mask[0, 0, pad:, 0] = 1
    perm = np.zeros((1, C + 3, C + 3), np.float16)
    for r in range(C + 3):
        source = 3 + r if r < pad else r - pad if r < pad + 3 else r
        perm[0, r, source] = 1
    return mask, perm


# ---------------------------------------------------------------------------------------------------------------------
# images (Qwen3.5 image tower, docs/models/qwen35-vision.md): preprocessing, the prompt, 3-position interleaved MRoPE
# ---------------------------------------------------------------------------------------------------------------------
def prepare_image(image, spec: ModelSpec, grids, grid=None, detail: str = "auto"):
    """image: a PIL image (RGB) -> (patches float32 [N, patch_vector], grid): the preset whose aspect ratio / size fit the image (`vision.choose_grid` with the `detail` level low | auto | high, or `grid`), the image resized to exactly
    grid * patch pixels (bicubic like the Hugging Face image processor), rescaled by 1 / 255, normalised with the mean / std of model.json and patchified in the order of the Conv3d kernel.
    The browser runtime does the same with a canvas (its resize differs a little from PIL's bicubic: the vision graphs are verified on the SAME pixels)."""
    from PIL import Image

    v = spec.vision
    grid = tuple(grid) if grid else vision.choose_grid(grids, image.width, image.height, v["patch_size"], detail)
    size = (grid[1] * v["patch_size"], grid[0] * v["patch_size"])
    pixels = np.asarray(image.convert("RGB").resize(size, Image.BICUBIC), np.float32).transpose(2, 0, 1)   # [3, H, W]
    mean, std = np.asarray(v["image_mean"], np.float32).reshape(3, 1, 1), np.asarray(v["image_std"], np.float32).reshape(3, 1, 1)
    pixels = (pixels * np.float32(v["rescale_factor"]) - mean) / std
    return vision.patchify(pixels, grid[0], grid[1], v["patch_size"], v["temporal_patch_size"], v["merge_size"]), grid


def image_token_count(spec: ModelSpec, grid) -> int:
    """the image tokens of a grid: one per merge block"""
    return grid[0] * grid[1] // spec.vision["merge_size"] ** 2


def video_timestamps(frame_indices, fps: float, temporal: int = 2) -> list:
    """The time of every temporal group of a video (transformers Qwen3VLProcessor._calculate_timestamps): the frame indices are padded to a multiple of `temporal` by repeating the last one
    (an odd frame count repeats the last frame), the second of each frame is index / fps, and a group is stamped with the mean of its first and last frame."""
    indices = [int(i) for i in frame_indices]
    indices += [indices[-1]] * (-len(indices) % temporal)
    seconds = [i / fps for i in indices]
    return [(seconds[i] + seconds[i + temporal - 1]) / 2 for i in range(0, len(seconds), temporal)]


def format_seconds(t: float) -> str:
    """The text written in front of the vision tokens of a temporal group: <12.5 seconds> (one decimal)"""
    return f"<{t:.1f} seconds>"


def video_group_tokens(spec: ModelSpec, grid) -> int:
    """the video tokens of one temporal group = the image tokens of its grid"""
    return image_token_count(spec, grid)


def video_prompt_text(spec: ModelSpec, timestamps: list, grid) -> str:
    """What the prompt holds for a video (the processor's expansion of <|vision_start|><|video_pad|><|vision_end|>): for every temporal group "<t seconds>" + start + one pad token per group
    token + end. The pad tokens become one run per group; their rows are replaced by the image tower's output for that group."""
    v = spec.vision
    placeholder = v["video_prompt"]
    return "".join(format_seconds(t) + placeholder.replace("<|video_pad|>", "<|video_pad|>" * video_group_tokens(spec, grid)) for t in timestamps)


def prepare_video(frames, spec: ModelSpec, grids, fps: float, frame_indices=None, grid=None, detail: str = "auto") -> dict:
    """frames: PIL images (RGB, in order, already sampled by the caller) -> {"groups": [(patches [N, patch_vector] float32, grid)], "timestamps", "grid", "fps"}: the preset is chosen from the first
    frame (`vision.choose_grid` with `detail`, or `grid`), every frame resized to exactly grid * patch pixels (bicubic like prepare_image), rescaled / normalised, consecutive frames paired into
    temporal groups of temporal_patch_size (an odd count repeats the last frame) and patchified (the two frames of a group are the temporal axis of the Conv3d kernel)."""
    from PIL import Image

    v = spec.vision
    first = frames[0]
    grid = tuple(grid) if grid else vision.choose_grid(grids, first.width, first.height, v["patch_size"], detail)
    size = (grid[1] * v["patch_size"], grid[0] * v["patch_size"])
    mean, std = np.asarray(v["image_mean"], np.float32).reshape(3, 1, 1), np.asarray(v["image_std"], np.float32).reshape(3, 1, 1)
    pixels = [(np.asarray(f.convert("RGB").resize(size, Image.BICUBIC), np.float32).transpose(2, 0, 1) * np.float32(v["rescale_factor"]) - mean) / std for f in frames]
    temporal = v["temporal_patch_size"]
    pixels += [pixels[-1]] * (-len(pixels) % temporal)
    indices = list(range(len(frames))) if frame_indices is None else [int(i) for i in frame_indices]
    groups = [(vision.patchify(np.stack(pixels[i:i + temporal]), grid[0], grid[1], v["patch_size"], temporal, v["merge_size"]), grid) for i in range(0, len(pixels), temporal)]
    return {"groups": groups, "timestamps": video_timestamps(indices, fps, temporal), "grid": grid, "fps": fps}


def ordered_grids(spec: ModelSpec, tokens: list, image_grids: list, video_groups: list) -> list:
    """The grid of every run of vision pad tokens of an (expanded) prompt, in prompt order: a run of <|image_pad|> takes the next image grid, a run of <|video_pad|> the next grid of
    `video_groups` (the grids of all temporal groups of all videos, in order). mrope_positions takes this list."""
    v = spec.vision
    image_id, video_id = v["image_token_id"], v.get("video_token_id")
    out, images, videos, i = [], iter(image_grids), iter(video_groups), 0
    while i < len(tokens):
        t = tokens[i]
        if t == image_id or (video_id is not None and t == video_id):
            source, name = (images, "image") if t == image_id else (videos, "video group")
            grid = next(source, None)
            if grid is None:
                raise ValueError(f"the prompt has more {name} runs of pad tokens than {name}s were given")
            out.append(tuple(grid))
            while i < len(tokens) and tokens[i] == t:
                i += 1
        else:
            i += 1
    if next(images, None) is not None or next(videos, None) is not None:
        raise ValueError("more images / video groups were given than the prompt has runs of pad tokens")
    return out


def expand_image_tokens(spec: ModelSpec, tokens: list, grids: list) -> list:
    """The prompt as the model sees it: every <|image_pad|> of `tokens` (one per image, in order) becomes image_token_count copies for the grid of its image; a run of pad tokens that already has
    exactly that length stays as it is."""
    pad, out, k, i = spec.vision["image_token_id"], [], 0, 0
    while i < len(tokens):
        if tokens[i] != pad:
            out.append(tokens[i])
            i += 1
            continue
        if k >= len(grids):
            raise ValueError("the prompt has more <|image_pad|> tokens than images")
        run = i
        while run < len(tokens) and tokens[run] == pad:
            run += 1
        want = image_token_count(spec, grids[k])
        if run - i not in (1, want):
            raise ValueError(f"image {k}: {run - i} <|image_pad|> tokens in the prompt, expected 1 or {want}")
        out += [pad] * want
        i, k = run, k + 1
    if k != len(grids):
        raise ValueError(f"{len(grids)} images but {k} <|image_pad|> tokens in the prompt")
    return out


def mrope_positions(spec: ModelSpec, tokens: list, grids: list):
    """(positions int64 [3, n], rope_delta): the (t, h, w) position of every token of the EXPANDED prompt (transformers' get_rope_index): text t = h = w = running position; the vision tokens of a
    run of grid (gh, gw) get t = start, h = start + row, w = start + column of their merge block (row-major), and the position continues at start + max(gh, gw) / merge afterwards.
    `grids`: the grid of every run of pad tokens in prompt order (ordered_grids). A run is one image, or ONE TEMPORAL GROUP of a video: the time of a video is carried by the text between its
    groups ("<t seconds>", start, end tokens advance the position), not by the t index. rope_delta = max position + 1 - n: the decode token at sequence index i has position i + rope_delta."""
    v = spec.vision
    pads, merge = {v["image_token_id"], v.get("video_token_id", v["image_token_id"])}, v["merge_size"]
    positions, current, i, k = [], 0, 0, 0
    while i < len(tokens):
        if tokens[i] not in pads:
            positions.append([current] * 3)
            current += 1
            i += 1
            continue
        pad = tokens[i]
        h, w = grids[k][0] // merge, grids[k][1] // merge
        if i + h * w > len(tokens) or any(t != pad for t in tokens[i:i + h * w]):
            raise ValueError(f"vision run {k}: the prompt does not have {h * w} consecutive pad tokens")
        positions += [[current, current + r, current + c] for r in range(h) for c in range(w)]
        current += max(h, w)
        i, k = i + h * w, k + 1
    out = np.asarray(positions, np.int64).T.reshape(3, -1)
    return out, int(out.max()) + 1 - len(tokens)


def mrope_axes(section, count: int) -> np.ndarray:
    """which of the 3 positions (0 t, 1 h, 2 w) drives each of the `count` rotary frequencies in the INTERLEAVED layout (transformers' apply_interleaved_mrope): t, h, w, t, h, w ...; h only up to
    3 * section[1], w only up to 3 * section[2], the frequencies after that are t."""
    axes = np.zeros(count, np.int64)
    for axis, offset in ((1, 1), (2, 2)):
        axes[offset:section[axis] * 3:3] = axis
    return axes


def rope_tables_mrope(spec: ModelSpec, positions: np.ndarray, rows: int, pad: int) -> dict:
    """The `rope_tables` of a chunk with 3 positions per token: positions int64 [3, valid] (t, h, w) -> layer type -> (cos, sin) float16 [1,1,rows,head_dim]; the first `pad` rows reuse the first real
    position. The rotating dims of the full attention layers sit at the front of the (permuted) head dim: frequency j of the first sum(section) takes its angle from position axes[j]."""
    out = {}
    for ltype, entry in spec.rope.items():
        inv, factor = rope_lib.inv_freq_for(entry, spec.decoder_dims(ltype).head_dim)
        axes = mrope_axes(spec.mrope["section"], sum(spec.mrope["section"]))
        angles = np.zeros((positions.shape[1], len(inv)), np.float32)
        for j, axis in enumerate(axes):
            angles[:, j] = positions[axis].astype(np.float32) * inv[j]
        emb = np.concatenate([angles, angles], axis=-1)
        cos, sin = np.cos(emb) * factor, np.sin(emb) * factor
        index = np.maximum(0, np.arange(rows) - pad)
        out[ltype] = (cos[index][None, None].astype(np.float16), sin[index][None, None].astype(np.float16))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the KV protocols of the hybrid families (Gemma 4, Qwen3.5): what a runner writes into the inputs of a prefill chunk / a decode step in each style (docs/models/kv-styles.md)
# ---------------------------------------------------------------------------------------------------------------------
KV_STYLES = ("staged", "onehot", "tensorScatter", "scatterND")


def prompt_padding(style: str, plan: list, n: int) -> int:
    """Pad rows IN FRONT of the whole prompt: only tensorScatter (every chunk is full: the padding of the last chunk moves to the front of the prompt, cache rows 0..pad-1); 0 otherwise."""
    return sum(plan) - n if style == "tensorScatter" else 0


def chunk_rows(style: str, C: int, start: int, n: int, pad_total: int) -> tuple:
    """(real rows, pad rows in front of the chunk, index of its first real token) of a prefill chunk of C rows. `start`: the number of tokens already processed (staged / onehot / scatterND: the last
    chunk is left-padded) or the first cache row of the chunk (tensorScatter: the prompt is padded in front: token i sits in cache row pad_total + i, a chunk may hold no real row at all)."""
    if style == "tensorScatter":
        pad = min(C, max(0, pad_total - start))
        return C - pad, pad, max(0, start - pad_total)
    valid = min(C, n - start)
    return valid, C - valid, start


def prefill_host_inputs(spec: ModelSpec, style: str, P: int, C: int, start: int, n: int, pad_total: int, kv_heads: int, scatter_index_dtype=np.int32) -> dict:
    """The host inputs of a prefill chunk in a style (no window ring): {"masks": layer type -> mask of a layer with K / V of its own, "shared_masks": the same for a layer that reads the cache of
    another layer after the update of the chunk, "selectors": {input name: array}, "valid", "pad", "first"}. Row r < pad of the chunk is a pad row."""
    valid, pad, first = chunk_rows(style, C, start, n, pad_total)
    if style == "tensorScatter":
        masks = scatter_prefill_masks(spec, P, C, start, pad_total)
        return {"masks": masks, "shared_masks": masks, "selectors": {"kv_write_index": np.array([start], scatter_index_dtype)}, "valid": valid, "pad": pad, "first": first}
    if style == "scatterND":
        masks = scatternd_prefill_masks(spec, P, C, start, valid)
        return {"masks": masks, "shared_masks": masks, "selectors": {"kv_indices": scatternd_prefill_indices(kv_heads, P, C, start, valid)}, "valid": valid, "pad": pad, "first": first}
    keep, selector = prefill_selectors(P, C, start, valid)
    return {"masks": prefill_masks(spec, P, C, start, valid), "shared_masks": incache_prefill_masks(spec, P, C, start, valid), "selectors": {"rows_to_keep": keep, "row_selector": selector},
            "valid": valid, "pad": pad, "first": first}


def decode_host_inputs(spec: ModelSpec, style: str, P: int, R: int, pos: int, base: int, filled: int, pad: int, kv_heads: int, scatter_index_dtype=np.int32, ring: int = 0) -> dict:
    """The host inputs of the decode step at position `pos` in a style: {"masks": own layers, "shared_masks": layers that read the cache of another layer, "selectors"}. staged: `base` / `filled`
    describe the staging buffer; tensorScatter: the token goes to cache row pad + pos. onehot: a layer with K / V of its own attends concat(cache, new row), a layer that shares K / V reads the
    UPDATED cache of its producer (the new row is in cache row pos): its mask has the columns of the cache."""
    if style == "staged":
        masks = decode_masks(spec, P, R, pos, base, filled, ring)
        keep, selector = decode_selectors(R, filled)
        return {"masks": masks, "shared_masks": masks, "selectors": {"staging_rows_to_keep": keep, "staging_row_selector": selector}}
    if style == "onehot":
        keep, selector = decode_selectors_onehot(P, pos)
        return {"masks": decode_masks_onehot(spec, P, pos), "shared_masks": scatternd_decode_masks(spec, P, pos), "selectors": {"rows_to_keep": keep, "row_selector": selector}}
    if style == "scatterND":
        masks = scatternd_decode_masks(spec, P, pos)
        return {"masks": masks, "shared_masks": masks, "selectors": {"kv_indices": scatternd_decode_indices(kv_heads, pos)}}
    masks = scatter_decode_masks(spec, P, pos, pad)
    return {"masks": masks, "shared_masks": masks, "selectors": {"kv_write_index": np.array([pad + pos], scatter_index_dtype)}}
