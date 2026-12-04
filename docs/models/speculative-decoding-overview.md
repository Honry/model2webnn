# Speculative decoding: overview

For engineers who know how an LLM decodes (prefill, KV cache, decode step) but not this code base. This page explains the idea and how it is built; the options, the API and the per-family details are in [speculative-decoding.md](speculative-decoding.md), the design notes are
[phase 1](../superpowers/specs/2026-12-01-speculative-decoding-design.md) (Qwen3 / Aion), [phase 2](../superpowers/specs/2026-12-03-speculative-decoding-gemma4-design.md) (Gemma 4) and [phase 3](../superpowers/specs/2026-12-04-speculative-decoding-qwen35-design.md) (Qwen3.5).
It is an experimental option and OFF by default.

## The idea

A decode step feeds one token through the whole model and reads all the weights for it, so its cost is mostly fixed (the weights, the graph dispatches), not proportional to the number of tokens. Speculative decoding spends that fixed cost on several tokens:

1. After each accepted token the runtime looks up the last 3 tokens in prompt + answer so far. If they occurred before, the tokens that followed are the **draft** (no second model, "prompt lookup").
2. One **verify pass** feeds `[last token, draft...]` (C rows) through the model and returns the logits of every row.
3. The runtime draws row by row with the normal sampler and keeps the longest prefix that matches the draft, plus the first token that does not. A round yields between 1 and C tokens, never fewer than a plain step.

The answer is the same as without it (greedy: identical up to floating-point noise, because a position inside a batch of rows is computed slightly differently from a single row). With sampling, each draw is the draw plain decoding would make, so the distribution is unchanged.
It pays when a verify pass costs less than the tokens it yields, so it helps on copy-heavy answers (rewriting or proofreading text, code edits, quoting the prompt or a document) and does nothing for new text: without a draft the runtime takes ordinary decode steps and the only cost is the index lookup.

## When a round speculates

*The session can use the option* (otherwise plain decoding with the reason, never an error): the caller asked (page switch or `spec=lookup`); the package has verify graphs (`plan.speculative`); the KV update is `staged`; the cache is not a sliding-window ring; verify graphs exist for the loaded max length with `rows` not larger than the staging buffer. The first use builds the verify graphs.

*This step has a draft* (checked after every token): the last `ngram` tokens (default 3) occurred earlier in prompt + answer, followed by at least one token; none of them is a placeholder id (Qwen3.5 pictures / videos); the draft is limited by the rows, the tokens still allowed and the free cache rows.
Otherwise the step is an ordinary decode step. When a draft exists a verify pass always runs: there is no acceptance estimate and no back-off after rejected drafts. Details: [speculative-decoding.md](speculative-decoding.md), "When a round speculates".

The decision is repeated after every round, not once: while the answer keeps copying, the last `ngram` tokens keep matching and rounds follow one another; when the answer turns to new text there is no match and the runtime takes one token per step until a match appears again. After a rejected draft the last token is the model's own, so one or two ordinary steps usually follow. The index also contains the answer itself, so repetition inside the answer triggers a draft too.

## How it is built

**Verify graphs** (the compiler writes them, `m2w compile --spec-verify 4 8` or `m2w rebuild-graphs <package> --spec-verify 4 8`): the decode blocks with C rows in the *staged KV* form. The main cache is read-only in the pass, the C new K/V rows go into the existing staging buffer through a selector, and the mask is causal inside the staging rows.
Weights stay graph inputs, so a verify graph exists once per block kind (Qwen3 / Aion one, Gemma 4 four, Qwen3.5 two), plus a TAIL that keeps all rows and an lm_head of C rows. They are single blocks (no groups). The package plan lists them under `plan.speculative`.

**Rollback needs no copy.** Rows of a rejected suffix stay in the staging buffer, hidden by the mask, and are overwritten; a partial flush writes only the accepted rows into the main cache.

**One decode loop for every family.** `speculativeLoop` in `src/runtime/speculative.ts` runs rounds over a small host interface (plain step, verify pass, commit, sampler, an optional hook before a verify pass). The three runtimes implement it; the n-gram index and the drafting rule are shared. There is no back-off: a draft is proposed whenever the last `ngram` tokens occurred before (see "When a round speculates" in [speculative-decoding.md](speculative-decoding.md)).

**Family differences**
- Qwen3 / Aion: the base case.
- Gemma 4: four block kinds (sliding / full attention, own / shared KV: a shared layer reads the producer's cache plus its staging rows after the producer's update); the per-layer embedding rows of the draft tokens are prefetched before the pass; the lm_head over the 262k vocabulary is the largest graph of the pass.
- Qwen3.5: 24 of the 32 layers are Gated DeltaNet layers whose state cannot be rolled back by moving a position. A pass reads the current states and writes the spare buffers; if all fed rows are accepted the buffers are swapped, otherwise the pass runs a second time from the old states with only the accepted rows valid (`valid_mask`, `conv_select`) and then the buffers are swapped.
  By default (`rerun: 'linear'`) that second pass re-dispatches only HEAD and the linear blocks, from the inputs the first pass produced; `rerun: 'full'` (URL `specRerun=full`) is still available and dispatches the whole pass again. Pictures and videos are not in the text index, so their tokens are never drafted.

**Lifecycle.** The verify graphs are built the first time the option is used (or by `prepareSpeculative()`), with progress and abort; the first use takes a while and the page says so. Unsupported cases (other KV styles, window caches, a package without the graphs) fall back to plain decoding with a stated reason, never an error.

**Memory.** For Gemma 4 and Qwen3.5 the output table is uploaded once as device tensors and shared by the decode and the verify lm_head (session option `lmHead`, default `input`; URL `lmHead=constant` opts out and bakes a second copy as before), so speculative decoding adds no copy of the table there. Qwen3 and Aion keep the baked table: their verify lm_head has its own copy, and the page adds it to its per-max-length memory hint. Building the graphs needs working memory on top, so the peak during the preparation is higher than the steady state.

## On the page

One switch, "Speculative decoding (experimental)", in Advanced (greyed out with the reason when the loaded model or package cannot use it). URL parameters: `spec=lookup`, `specRows`, `specNgram`, `specRerun=linear|full` (Qwen3.5, default linear). The line under an answer and the Details table show tokens per round and how many drafted tokens were accepted
(for Qwen3.5 also how many rounds needed a second pass); scripted turns log a fingerprint of each answer so that an off / on A/B run can be compared without copying the text.

## What is where

| Piece | Where |
|---|---|
| verify blocks, all-rows tail, C-row lm_head | `python/m2w/frontends/hf_llm/builders/` (`decoder.py`, `gemma4.py`, `qwen35.py`) |
| graph writers, `plan.speculative`, CLI | `python/m2w/compile.py`, `python/m2w/cli.py`, `spec/plan.schema.json` |
| reference runners (the oracle of the tests) | `python/m2w/reference/` (`graph_runner.py`, `gemma4_runner.py`, `qwen35_runner.py`, `speculative.py`) |
| decode loop, n-gram index | `src/runtime/speculative.ts` |
| runtimes | `src/runtime/llm.ts`, `llm-gemma4.ts`, `llm-qwen35.ts` |
| page | `bench/raw/chat.js`, `chat-package.js`, `spec-text.js` |
| cost measurement pages (go / no-go before a family was built) | `bench/raw/specverify.html`, `specverifygemma.html`, `specverifyqwen35.html` |

## Tests

The Python reference runners check that a speculative greedy generation equals the plain greedy one (every accepted count, short drafts, stop tokens, the next turn with KV reuse, float16, a picture prompt with a non-zero rope offset for Qwen3.5), with mutants that break the rollback, the state swap or the valid mask and must fail. The TypeScript tests run the three runtimes on the validating mock
with scripted logits (accept / reject at every row, partial flush, abort, errors invalidating the cache, sampling, preparation, fallbacks). Default graphs are checked to be byte-identical with and without the verify graphs.
