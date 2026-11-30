# KV cache reuse across turns

Today every `generate(tokens)` prefills the whole prompt, history included, although the KV cache still holds most of it from the last turn. Reuse prefills only the new suffix: TTFT of turn 2+ drops, and
Qwen3.5 does not run old pictures / videos through the image tower again. Decode speed does not change. All four families (Qwen3, Aion, Gemma 4, Qwen3.5), every style where it is sound.

## State the runtime keeps

* `cache.tokens`: the token ids whose K / V are in the cache (rows 0 .. length-1, row j = position j), exactly, end-of-turn tokens included. The last SAMPLED token is not in it: it is fed only by the next
  decode step. It is appended in `step(token)` after the dispatch, so the list is right at every `yield` and after an abort. A prefill that is aborted between chunks keeps the tokens of the finished chunks.
* `cache.runs`: the runs of vision pad tokens among them (Qwen3.5): start, length and the identity (`key`) of the image / temporal group that filled them.
* the family state: staged `base` / `filled` / `position`; Qwen3.5 the linear-attention states and their snapshots.
* Any error inside a prefill / step invalidates the cache (`tokens = []`): the next prompt is prefilled in full. `resetCache()`, `reconfigure()` and a new load empty it.

## Algorithm

`generate(tokens, { reuse })` (default `reuse: true`):

1. `lcp` = longest common prefix of `tokens` (after image / video pad expansion) and `cache.tokens`, capped at `n - 1` (at least one token is prefilled: its logits start the answer). A vision run that starts
   inside the prefix must have the same `key` and length as the cached run, else `lcp` is cut back to its start.
2. Not reusable, `lcp = 0`, automatic full prefill, no error: `reuse: false`; kvStyle `tensorScatter` (the prompt is padded in FRONT: the row of a token depends on the prompt length); window ring caches
   (opt-in, off by default); nothing in the cache.
3. Roll back to `lcp` (family specific, below), then prefill `tokens[lcp:]` as if it were a prompt that starts at position `lcp`: `plan = planFor(n - lcp)`, chunk masks / selectors / rope from the first row
   (`start = lcp`; they already take `start`), the last chunk left-padded as always. Afterwards `position = base = n`, `filled = 0`, `cache.tokens = tokens`.
4. Stats: `reusedTokens = lcp`, `cachedTokens` (in the cache before), `prefillTokens = n - lcp`; `promptTokens` stays `n`.

## Rolling back (KV)

Rows >= lcp are stale; the masks only show rows < `start` (prefill) / < `position` (decode) and the prefill writes overwrite them, so rolling back is setting the position back, in onehot and scatterND.
Staged: the newest rows may still sit in the staging buffer. If `filled > 0` and `lcp > base` the staging buffer is flushed into the main cache first (rows past `position` it carries are stale and masked);
if `lcp <= base` it is discarded. Gemma 4: shared-KV layers read the producer's cache (incache masks take `start`), the per-layer embedding rows are read for the suffix only.

## Qwen3.5: the linear-attention states

conv_state / recurrent_state advance with every token and cannot be rolled back by moving a position. A normal continuation (`lcp == cache.tokens.length`) needs nothing. Otherwise (regenerate, edit the last
message) the states AT `lcp` are needed. Per `generate` the runtime freezes two snapshots, without copying: the state tensors are double buffered (state + spare per layer), a snapshot just keeps the tensor handles and
never lets them be an output again (after a swap a held tensor in the spare slot is replaced by one of a small pool, preallocated before the dispatches are queued; the pool is two full sets):

* `S_a` at the start of the suffix (position `lcp`): editing the last user message resumes from it;
* `S_b` before the last prefill chunk (position `n - valid of the last chunk`): regenerating the same prompt resumes from it and prefills one chunk.

`lcp` is then lowered to the largest snapshot position <= `lcp` (a continuation needs none); no snapshot, full prefill with zeroed states. Snapshots of older turns are released. Memory: a few tens of MB per set
(24 layers x (conv 3 x 8192 + recurrent 32 x 128 x 128) float16).

Images / videos: `mropePositions` runs over the FULL token list with the grids of all images / videos (the page passes the full lists as today), the suffix rows are used, `ropeDelta` is recomputed. The tower is
skipped for a run entirely inside the reused prefix: its pixel data is then not needed. `PreparedImage.patches` / `PreparedVideo.groups[i]` may be `null` for such an image (`withoutPixels(x)` keeps its `key`,
grid and token count); `key` is a content hash that `prepareImage` / `prepareVideo` put on the object (computed from the patches when absent). A `null` whose tokens are NOT reused is an error that says which image.

## Keeping the prefix identical across turns

The templates of Qwen3 / Qwen3.5 write an empty `<think>\n\n</think>\n\n` after the assistant header of the generation prompt but drop it when an earlier assistant turn is re-rendered, so a re-rendered
history does not match the cache from that point on (reuse stops there: correct, but the answer and the new question are prefilled again). `Conversation` (chat.ts) builds the next prompt from the ids that were really
fed: previous prompt ids + generated ids + the rest of `assistant_suffix` after the stop token + the new user turn tokenized on its own (every piece starts at a special token, so the split is the one of the whole
text). The model therefore sees `<think>` blocks of earlier turns that the official template would remove (a small, documented deviation); `buildPrompt` stays the official re-render and the fallback.
`conversation.pop()` forgets the last turn (regenerate / edit), `clear()` starts over.

## Verification

Python reference runners implement the same policy (`prefill(tokens, reuse=True)`); for the tiny packages of every family and style (staged, onehot, scatterND; tensorScatter = no reuse) the logits and greedy
tokens of "turn 1 + decode + reuse + suffix prefill" equal a full prefill of the turn-2 prompt: continuation, regenerate, edit, abort mid-decode, an image / a video in turn 1, chunk sizes, prompts across the
staging flush boundary. The TS runtimes are checked on the validating mock (stats, dispatch counts, the host inputs of the suffix chunks, flush before prefill, tower skipped, snapshots) and the real packages
(zero weights) for 2 - 3 turns.
