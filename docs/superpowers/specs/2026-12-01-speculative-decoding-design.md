# Speculative decoding for the static-graph runtime: evaluation and design sketch

> **Status (2026-12-02): phase 1 is built, as an option that is OFF by default** (see [docs/models/speculative-decoding.md](../../models/speculative-decoding.md) for the user-facing description). What is real:
> the verify graphs (`GraphOptions.staged_verify`, `m2w compile / rebuild-graphs --spec-verify 4 8`, `plan.speculative`, `graphs.<variant>.verify`), the host protocol (`protocol.verify_masks / verify_selectors /
> verify_rope_tables`, partial `flush_selectors(count)`, `lookup_draft`; the TS twins checked by golden vectors), the Python reference loop (`PackageRunner.generate_speculative`) and the TS runtime
> (`LLM`, generate option `speculative`, greedy and sampling, staged KV, Qwen3 and Aion). Gemma 4 followed in phase 2 (see [the Gemma 4 note](2026-12-03-speculative-decoding-gemma4-design.md)) and Qwen3.5 in phase 3 (design in [the Qwen3.5 note](2026-12-04-speculative-decoding-qwen35-design.md): the compiler, the Python reference and the TS runtime are built; the device validation is the user's). Not built: other KV protocols, window caches (the option is ignored there), a draft model, device-side
> argMax. The cost model below stays the guide for whether it pays; the evaluation tools are `bench/raw/specverify.html` (cost of a verify pass), `python/tools/spec_lookup_study.py` (acceptance on real answers)
> and `python/tools/spec_speedup_tables.py`. Measured numbers are not kept in tracked files (they go to the git-ignored `docs/npu-local/spec-decoding-eval.md`).

## What became real in phase 1

* **Compiler:** `build_tail_graph(all_rows=True)` and `build_lm_head_graph(rows=C)` plus the staged verify block / head / block groups of C rows; per staged variant with `staging_rows >= C` and per max length, C in
  `plan.speculative.verify_rows` (`m2w ... --spec-verify 4 8`; `rebuild-graphs` keeps them, an empty `--spec-verify` removes them). Window packages: refused at compile time (Gemma 4: written since phase 2, see [the Gemma 4 note](2026-12-03-speculative-decoding-gemma4-design.md); Qwen3.5: written since phase 3, see [the Qwen3.5 note](2026-12-04-speculative-decoding-qwen35-design.md)).
* **Runtime:** `generate(tokens, { speculative: { method: 'lookup', rows?: 8, ngram?: 3 } | false })`. The verify graphs of a row count are built on first use (the lm_head of C rows bakes its own copy of the
  embedding table), the loop is `LLM.speculativeLoop`: index of prompt + answer (`NgramIndex`, O(1) per token), draft = up to `rows - 1` tokens after the most recent earlier occurrence of the last `ngram` tokens
  (never more than `maxNewTokens` or the cache allow), one verify pass (`verifyPass`), rows drawn lazily with the normal sampler until the first mismatch, `commitVerify` keeps the accepted rows, a partial flush
  makes room when `filled + rows > staging rows`. No draft: an ordinary `step()`.
* **Sampling:** the point-mass rule of this note, implemented as "draw with the normal sampler at each row, compare with the draft": one draw per generated token in order, so a seeded sampler gives the same
  sequence with and without speculation (tested), and the presence penalty set grows token by token.
* **Preparation:** the verify graphs are built on first use or earlier by `llm.prepareSpeculative({ rows, grouped, lmHead, concurrency, onProgress, signal })` (idempotent, every step timed, progress events of stage
  `speculative`). Only the graphs a pass dispatches are built. Default: the single block graph (`grouped: false`); the groups of blocks (`grouped: true`) are an opt-in because they compile for much longer while
  the pass is not dispatch-bound on the device tested. `lmHead: 'input'` (the embedding table as device tensors instead of a baked second copy) is an unverified experiment and stays off for the Qwen3-like runtime (Gemma 4 and Qwen3.5 have the session option `lmHead`, which is `'input'` by default there, see docs/models/speculative-decoding.md); `concurrency` > 1 does not
  help (the driver serialises builds).
* **Stats:** `specActive / specNote / specRows / specRounds / specDrafted / specAccepted / specPlainSteps / tokensPerRound`; `decodeSteps` = tokens produced by decode passes, `steps[i].tokens`.
* **Host cost of picking tokens:** a warm argmax over the float16 logits of one row is cheap in V8 (a plain loop over a `Float16Array`; reading the raw bits as integers was slower), so rows are drawn lazily
  but no special fast path exists; the large per-row times seen in a benchmark page that runs the loop only a few times are a cold JIT.
* **Device-side argMax** was not built: the IR has no `argMax` operator, the NPU backend may not build it (unknown), and with sampling as the default it would not remove the host work anyway.

## Why

A decode step feeds ONE token through ~10-17 dispatches. Its time is a fixed cost (all weights are read once per token, per-dispatch enqueue / sync, the KV update) plus a small term that grows with the cache
length; it does not depend on how many tokens the dispatch chain processes as long as the graphs are not compute-bound. Speculative decoding spends that fixed cost on several tokens: a cheap *draft* proposes K
tokens, ONE pass of the main model over `[last token, d1 .. dK]` (the *verify* pass, C = K + 1 rows) gives the logits of every position, the longest prefix of the draft that the model itself would have produced is
kept, plus one token of the model (a correction, or the bonus after a fully accepted draft). The output is exactly what plain decoding would give (greedy), or has exactly its distribution (sampling).

## The speed-up model

With `alpha` = probability that a draft token is accepted (per token, independent), K draft tokens:

```
tokens per round   E[T] = (1 - alpha^(K+1)) / (1 - alpha)
round cost         = K * d + r(C = K+1) + rho          (in units of one plain decode step)
speed-up           = E[T] / round cost
```

* `d`: one draft step as a fraction of a main step (0 for prompt lookup: a host-side n-gram search).
* `r(C)`: the verify pass of C rows as a fraction of a decode step: THE number of this design; `bench/raw/specverify.html` measures it (block graph at C = 1 .. 64, the lm_head for C rows, the readback and the
  argmax of C rows on the host). Dispatch count, enqueue and the host input writes are the same as in a decode step, so only the device part grows.
* `rho`: the part of a round that is not in the graphs: building the masks / selectors for C rows, the partial flush of the staging buffer, the accept loop.
* Prompt lookup does not give independent acceptances: an answer copies a span of the prompt (long accepted runs) or does not (no draft, or a rejected one at once); the speed-up of a real answer is the replay of
  `spec_lookup_study.py`, the formula is only the guide for what `alpha`, `K` and `r` have to look like.
* Break-even: the speed-up is 1 when `E[T] = K * d + r + rho`; with `r` around 2 and a free draft, `alpha` has to be about one half; with `r` of 4 about 0.8 and a long draft.

## What a verify pass is in this runtime

The prefill graphs already process C tokens against the whole static cache, but they are the wrong tool as they are:

1. they keep only the LAST row of the chunk (`build_tail_graph` slices `[seq-1]`; the lm_head graph takes `[1, 1, E]`): a verify pass needs the logits of all C rows;
2. the prefill block writes the new rows into the main cache with the one-hot update `past * rows_to_keep + selector @ new`: every dispatch produces a NEW copy of the whole cache (per layer): fine once per
   prompt, a large cost every round;
3. the chunk sizes are 64 and larger (Qwen3.5: multiples of 16); a draft of 4 to 16 tokens wants C = 4 .. 16.

The staged KV protocol of the decode graphs fits better: the main cache is READ-ONLY in a decode step, the new row goes to the staging buffer through a selector `[R, 1]`, the attention reads
`concat(main cache, staging buffer)`. The **staged verify block** is the same graph with `S = C` rows: selector `[R, C]`, mask `[C, P + R]` with a causal part inside the staging rows, `staging_rows >= C`.
It is `build_block_graph(..., seq=C)` with `GraphOptions.staged_verify = True`; C = 1 is exactly today's decode block. Its outputs are the usual staging buffers (the rows of the draft are in them).

### Compiler changes (if built)

* a **verify graph set** per C (e.g. 4, 8, 16): head (attention half of layer 0), block (single and block groups), tail for ALL rows (`build_tail_graph` without the slice), `lm_head_rows` ([1, C, E] to
  [1, C, V]; a gemm with M = C). Same weights, same plan entry style (`plan.graphs[variant].verify[maxLength][C]`), `plan.recommended.verify_rows`. Build time grows with every C (each is another graph per
  layer type): few sizes, built lazily when the option is switched on.
* tiny C (2 / 4 / 8): activation x activation matmuls with a dimension of 4 / 8 did not compile in other graphs on the NPU (HANDOFF A7). In the verify block the attention scores have M = C, and the
  staging selector product contracts over C. If they fail, 16 is the smallest C (the query rows are padded the way `gqa = "grouped16"` pads them). Every new shape has to be compared on the device with
  the interpreter (`specverify.html` does it against the decode graph, row by row, `check=1`).
* attention length: `P + R` is not a multiple of 64 for the decode graphs either, and works for Qwen3 / Aion / Gemma 4; Qwen3.5 needs a multiple of 64 (NaN otherwise): `staging_rows` and `P` as today.
* optional: device-side `argMax` over the rows of the lm_head output (WebNN `argMax`; not in the IR yet): greedy verification then reads C integers instead of C x vocab logits. Needed for sampling: top-k
  on the host.

## Runtime changes

A `SpecDecoder` beside `step()` in each runtime (`llm.ts` first), switched on by `generate(..., { speculate: { kind: 'lookup', draft: K, ngram: n } })`:

```
loop:  draft  = proposer.propose(history)                // [] -> an ordinary step()
       logits = verify(token_last, draft)                // C = 1 + draft.length rows, one chain of dispatches
       accept = longest prefix of the draft the sampler reproduces from logits[0..]
       emit   = draft[0..accept) + one more token sampled from logits[accept]
       commit(accept + 1 rows), the rest is dropped
```

* **Proposer, prompt lookup:** an incremental n-gram index of prompt + generated tokens (hash of the last n = 2..3 tokens to the positions that followed it); the most recent match, K tokens that followed it.
  No draft: a normal `step()`. Cost: microseconds per token on the host. Where it helps: answers that copy the prompt (summaries with quotes, Q&A over a document, RAG, code edits, rewriting).
* **verify():** pads the draft to the graph's C (rows beyond are masked, their output ignored), writes embeddings of C tokens (Gemma 4: also its per-layer embedding rows for C tokens), the RoPE rows for
  positions `position .. position + C - 1`, the mask `[C, P + R]` (every row sees the whole main cache and the staging rows up to its own), the staging selector for rows `filled .. filled + C - 1`; dispatches
  head, blocks, tail, lm_head_rows; reads back the logits row by row, lazily: row i is only needed if rows 0..i-1 were accepted.
* **accept / rollback with the staged KV (the default):** the rows of the draft are in the staging buffer after the pass; `filled += accept + 1` keeps the accepted ones, the others stay in the buffer but the
  mask hides them and the next selector overwrites them (`rows_to_keep = 0`): the rollback costs nothing, no flush, no copy. The staging buffer must have room for C more rows: when
  `filled + C > R` the buffer is flushed first, with a PARTIAL flush selector (only the `filled` rows; the flush graph is the same, the selector is a host input). `PromptCache` gets the accepted tokens
  with `feed()` as today; `rollBack(lcp)` for the next turn needs nothing new.
* onehot / scatterND: the verify pass writes C rows into the cache; a rejected suffix is rolled back by moving the position back (rows past it are stale, masked, overwritten): the same rule as KV reuse.
  Their verify pass is the prefill-style graph with the whole-cache update (expensive): not planned. tensorScatter: contiguous write at the write index, moving the index back rolls back; not planned.
* **Window (ring) packages:** only committed rows reach the ring (the flush writes accepted rows), so the staged verify works there too, unlike KV reuse.
* **Sampling:** the recommended sampling of the packages is temperature 0.7 / 0.8 .. 1.0 with top-k / top-p. For a draft without a distribution (prompt lookup: a point mass on the proposed token) exact
  speculative sampling is trivial: at every position draw a token from the processed distribution with the normal sampler; if it equals the draft token accept it and go on, else it IS the replacement token and
  the round ends. The acceptance probability is `p(d)`, so `alpha` is the model's confidence in the copied token (high on copied spans), lower than the greedy match rate. Presence penalty (Qwen3.5) must be
  applied with the tokens of the draft prefix added to `seen` for each row. For a draft MODEL the textbook rejection sampling is needed (accept with `min(1, p/q)`, on rejection draw from
  `normalize(max(0, p - q))`), which needs the draft logits of every draft step on the host; the effective `alpha` is `1 - TV(p, q)` averaged over positions.
* **Qwen3.5 (Gated DeltaNet):** the 24 linear layers carry a recurrent + conv state that CANNOT roll back by moving a position. The state after a pass of C rows is the state after the whole draft. Options: (a) keep the
  state before the pass (the double-buffered state tensors and the snapshot pool of KV reuse make this free, no copy) and, when the draft is not fully accepted, RUN THE PASS AGAIN with only the accepted rows valid
  (`valid_mask` = 1 for the first n rows and 0 for the rest, with a matching `conv_select`: the pad-row mechanism of the last prefill chunk, adapted to unfed rows at the END of the pass): a rejected round costs two passes; (b) output the state at every sub-chunk boundary and the conv inputs
  of the last rows, and commit the state at the boundary below the accepted length (needs `C` = several sub-chunks, costs state outputs per layer); (c) a small "state advance" graph over the accepted rows only.
  (a) is the only one that needs no new graph, and it roughly halves the speed-up whenever acceptance is not near 1: Qwen3.5 comes last. Phase 3 builds (a) (the note of that phase has the decision, the graphs and the go / no-go).
* **Gemma 4:** nothing recurrent. Per-layer embedding rows for the C tokens (host side, the row cache with read-ahead already exists), sliding layers: the verify mask takes the window per row, shared-KV layers
  read the producer's cache as in prefill. Vocabulary 262k: the lm_head for C rows is the largest single graph of the pass.

## Page

* Advanced option "Speculative decoding" (off | prompt lookup), URL `spec=lookup`, `specDraft=K`, `specNgram=n`; only offered when the package has the verify graphs; lazily compiled on first use.
* Metrics: accepted tokens per round (mean), the share of rounds that had a draft, rounds, tokens per second as today (the TPOT pill stays "time per token"); a Details row "Speculation: <tokens> tokens / pass,
  <share> of rounds had a draft"; the per-step timeline gets one entry per round with the number of tokens it emitted.
* Streaming: tokens of one round are yielded together; the "Stop" signal is checked between rounds.

## Risks

1. **r may be large.** The packages' prefill graphs are compute- / memory-heavy at C >= 64 in a way that decode graphs (M = 1, fused dequantization) are not; if the compiler also materialises the dequantized weights for M = 2 .. 16 the
   verify pass costs several decode steps and no acceptance rate pays for it. `specverify.html` is the go / no-go test.
2. **Tiny shapes** may not compile (M = 2 / 4 / 8) or may compile to something much slower than M = 16.
3. **Acceptance on chat is low** for answers that do not copy (no benefit; the cost is a round that wasted `r - 1` steps whenever a draft is proposed and rejected at once). A guard is needed: only draft when the
   match is long enough (n >= 3 or the match continues a previous accepted run), back off after rejected drafts, and fall back to plain steps. (Built: only the n-gram length, default 3, and the plain step when there is no match; no back-off after rejected drafts.)
4. **Host cost of logits for C rows** (readback of C x vocab half floats, JS top-k per row): lazily process rows, device argMax for greedy.
5. **Qwen3.5 state recomputation** (above); **Gemma 4** per-layer embeddings and 262k vocabulary.
6. **Numerical noise:** the verify pass computes a position in a batch of C rows, the decode step alone. Greedy output can differ from plain decoding where two top logits are within device noise (the same
   effect as chunk size 64 vs 256 in prefill): not exact, same quality class.
7. **Memory:** extra graphs per C (build time, device memory for the weights baked in constants: the lm_head_rows graphs hold their own copy of the table unless the weights are inputs; Gemma 4 / Qwen3.5 later got the input form, which is now their default).

## Staged plan

1. **Phase 1, prompt lookup, greedy, Qwen3 only, staged KV:** `staged_verify` blocks + all-rows tail + `lm_head_rows` for one C (the smallest that compiles and has a good `r`: 8 or 16) in the compiler;
   `SpecDecoder` in `llm.ts`; the page option and the pill; tests with the mock ML (accept / rollback / partial flush) and the python protocol functions for the verify masks / selectors (golden vectors shared with TS).
   Go / no-go before this phase: the micro-benchmark and the replay study.
2. **Phase 2:** sampling (point-mass rule above), Aion and Gemma 4 (per-layer embeddings, window masks), more C sizes, device argMax.
3. **Phase 3:** Qwen3.5 (state recomputation by a re-run of the pass, option (a); per-boundary states and a state-advance graph stay options), and a draft MODEL: a second runtime instance with its own KV (a small model of the same family: same tokenizer), the draft runs K steps per
   round on the same device. The Qwen3.5 checkpoint contains a one-layer MTP head (`mtp.*`) that is a draft with the main model's own tokenizer, embeddings and lm_head: a candidate that needs no second model.
   The fixed per-layer cost of this runtime makes a small separate model much slower than its parameter count suggests (`d` stays high), so a draft model is only worth it with a very high acceptance.
