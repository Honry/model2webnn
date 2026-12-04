# Speculative decoding for Qwen3.5 (phase 3)

Status: design, 2026-12-04. Builds on [phase 1](2026-12-01-speculative-decoding-design.md) (prompt lookup, verify pass, rollback through the staging buffer, exact sampling) and
[phase 2, Gemma 4](2026-12-03-speculative-decoding-gemma4-design.md) (verify graphs per block kind, the shared `speculativeLoop` host, PLE-free). User documentation:
[docs/models/speculative-decoding.md](../../models/speculative-decoding.md). Only the differences are written here.

> **Status (2026-12-04): staged plan steps 1 and 2 are built** (compiler: `check_spec_verify` accepts Qwen3.5, `write_graphs_qwen35(spec_verify_rows=)`, `plan.speculative` with `linear_core` and `controls`, `graphs.<variant>.verify`, `m2w rebuild-graphs --spec-verify`;
> Python reference: `Qwen35Runner.verify / commit / generate_speculative` with the re-run of the pass, tests in `python/tests/test_speculative_qwen35.py`; the golden tiny Qwen3.5 package has the verify graphs.
> Runtime: `Qwen35LLM` has `speculativeSupport / prepareSpeculative / verifyPass / commitVerify` (`llm-qwen35.ts`, tests `llm-qwen35.speculative.test.ts` on the validating mock and the real package), `stats.specReruns` counts the rounds whose pass ran a second time, the shared `NgramIndex` takes the placeholder guard,
> `protocol.ts verifyControls` has a golden vector shared with Python, the chat page offers the option for Qwen3.5 packages that report support (still off by default) and shows the second passes, the real 4B package is rebuilt with `--spec-verify 4 8`.
> What is left is the user's validation on the device (greedy A/B, speed, the re-run share on real prompts, memory and the preparation peak) and the decision about option (c).
>
> **Status (2026-12-04, later): option (a') is built behind an option and is now the default.** `Qwen35Runner(rerun="linear")` (Python oracle, counter `rerun_dispatches`) and `speculative: { method: 'lookup', rerun: 'linear' }` / URL `specRerun=linear` (TS runtime, `stats.specRerunDispatches`, `stats.specRerun`) re-dispatch only HEAD and the linear blocks (24 dispatches for the 4B instead of 32) from the inputs the first pass produced; the verify graphs are unchanged. The user's device A/B (tokens, fingerprints and second-pass cost) showed identical answers and no slowdown, so the default of `rerun` is now `'linear'`; `'full'` stays available (`rerun: 'full'`, URL `specRerun=full`). Details: [docs/models/speculative-decoding.md](../../models/speculative-decoding.md), "The two re-run modes".

## Go / no-go (done)

A micro-benchmark with the real Qwen3.5-4B shapes (`bench/raw/specverifyqwen35.html`, graphs from `python/tools/spec_verify_bench_graphs_qwen35.py`) showed on the NPU: every verify graph builds and computes
the same as the decode graph fed row by row, states included; a verify pass costs less than 2.1 decode steps at C = 4 and 8 (rule: GO below 2.5); the re-run with only the first k rows valid gives the states of k sequential steps;
groups of 4 verify blocks are only about 5 % cheaper than single blocks. Numbers (machine, Chromium build) are in the local notes, not here.

## The problem of Qwen3.5

Twenty-four of the 32 layers are Gated DeltaNet layers: their state (a conv state of 3 rows and a recurrent matrix per layer) is the state after ALL rows that were fed, and it cannot be rolled back by moving a position.
The other 8 layers are normal attention with a KV cache and behave like every other family (staging buffer, a rejected suffix is masked and overwritten).

## Decision: option (a), re-run with the accepted rows valid

* The pass writes its new states into the SPARE state buffers (the runtime already double-buffers the states for decode), so the states before the pass stay intact.
* All drafted rows accepted (the common case on copy-heavy answers): swap the buffers, done. One pass.
* Fewer rows accepted (n of the `1 + draft` fed rows): run the SAME pass again from the old states with `valid_mask` = the first n rows and the matching `conv_select`, then swap. The full-attention layers write the same staging rows again (identical values for the accepted rows; the rest is masked and overwritten later).
  A rejected round costs two passes. The re-run is skipped when n equals the number of fed rows.
* Options (a') (re-dispatch only HEAD + the linear blocks) and (c) (a small state-advance graph, exists in the builder as an experiment) are more efficient (about 10 to 35 % more speed-up at the same acceptance) and were NOT part of the first step; they need the
  per-layer inputs of the first pass to be kept. Build (a) first, count the re-run rate on real prompts, upgrade only if it matters. (a') has been added since as the `rerun: 'linear'` option (see the status above): the runtime already has one residual /
  attention-output tensor per layer in the verify chain, so the inputs are kept without a copy; the re-run's unused outputs go to a scratch pair.
* Drafting rule: the shared loop proposes a draft whenever the last `ngram` tokens (default 3) occurred before and always verifies it; there is NO back-off after rejected drafts (see "When a round speculates" in the user documentation). At low acceptance every option loses (a rejected round costs two passes under (a)), so a back-off is the first candidate if real prompts show many rejected drafts; it needs measurements first.
  any Qwen3.5 specific tuning needs measurements.

## Compiler

* `builders/qwen35.py` (done in the spike): verify blocks of both kinds (`staged_verify`), the linear block with the controls `valid_mask [1,1,C,1]` and `conv_select [1,3,C+3,1]`, HEAD (layer 0 is linear), all-rows TAIL, C-row lm_head; the two linear cores `GraphOptions.verify_linear`
  `unrolled` (C decode steps in one graph) and `chunk` (the prefill sub-chunk core on 16 padded rows). Default graphs are byte-identical.
* `compile.py`: `check_spec_verify` accepts qwen35 (still refuses window caches); the Qwen3.5 graph writer takes `spec_verify_rows` and, per staged variant with `staging_rows >= max(C)`, per cache length L and per C, writes `head`, `blocks` (kind -> graph: `linear_attention`, `full_attention`),
  `tail` (all rows), and per variant and C the `lm_head`. The linear core per C is the better one of the measurement: `chunk` for C = 8, `unrolled` for C = 4 (a field `linear_core` in the entry; the difference is small, one core could do for both).
  Verify graphs are single blocks (no groups). `plan.speculative` has the shape of the Gemma entry plus `linear_core` and the names of the two controls. `rebuild-graphs --spec-verify 4 8` works on existing packages without touching the weights; the vision graphs are not touched.
* `spec/plan.schema.json` and the docs stay in sync.

## Runtime (`llm-qwen35.ts`)

* `speculativeSupport()` / `prepareSpeculative()` / `resolveSpeculative` as in Gemma (support check with reasons, idempotent prepare with progress and abort, lazy build in the first `generate` that asks, `reconfigure` releases the graphs, fallbacks without error).
* `buildVerify`: HEAD, the two block kinds (single blocks), TAIL, lm_head of C rows with the decode lm_head's external resolver; C-row activations, the controls `valid_mask` and `conv_select` as tensors, the rope tables per layer type for C rows.
* `verifyPass(token, draft)`: embedding rows of `[token, draft...]` (padding rows copy the last valid row; `valid_mask` = 0 on them); the rope of the rows with the same function as decode (the text positions after images / videos include the rope delta of the multimodal positions: take the decode path's positions + i, not `verifyRopeTables`);
  masks and selectors of the full-attention layers as in the other families; the states are READ from the current buffers and WRITTEN to the spare ones; one readback of `[1,C,vocab_padded]`.
* `commitVerify(n)`: if n equals the rows fed, swap the state buffers; otherwise re-run the pass with the first n rows valid, then swap; advance `filled` / `position` and the prompt cache by the accepted tokens like decode does. The linear-state SNAPSHOTS of KV reuse (regenerate / edit) are taken at the same moments as without speculation (at the end of a turn from the committed buffers).
* `beforeVerify` hook: not needed (no per-layer embeddings), the shared loop's default no-op.
* **Placeholder tokens must never be drafted:** a prompt with pictures or videos contains runs of the same placeholder id (`image_token_id`, `video_token_id`); an n-gram of identical placeholder ids matches itself and proposes a draft of placeholders that is always rejected and wastes a pass.
  The n-gram index of this runtime ignores positions of the placeholder ids (the shared `NgramIndex` takes an optional set of ids that are never indexed or proposed; the Gemma / Qwen3 runtimes pass none).
* Image and video: nothing changes in the tower; reuse of earlier turns (including `withoutPixels`) is unchanged; the sampling (presence penalty of the recommended settings) goes through the shared loop's `sample`.
* **Memory:** with `lmHead: 'constant'` the verify lm_head bakes its own copy of the table (the page estimate derives it from the package's embedding files, `speculativeExtraBytes`); the extra peak while the graphs are prepared applies here too. The session option `lmHead: 'input'`, the DEFAULT (URL `lmHead=constant` opts out), shares ONE set of device tensors between the decode and the verify lm_head instead (packages carry `lm_head_input` graphs; docs/models/speculative-decoding.md "The output table as one set of device tensors").

## Page

The option becomes available when `speculativeSupport().supported` (spec-text.js refuses Qwen3.5 before load today: lift that, keep OFF by default). Texts and docs that say Qwen3.5 does not support the option are updated, the note that explains the limit
(multimodal content is not in the text index: pictures and videos give no drafts) goes into the user documentation.

## Tests

* Python (numpy interpreter, tiny Qwen3.5 package): the compiler writes the verify graphs and the plan lists them; `Qwen35Runner` gets `spec_rows`, `verify`, `commit` (with the re-run), `generate_speculative`; a speculative greedy generation equals the plain greedy one
  (several draft lengths, accepted counts 0 .. C, float32 / float16, a stop token and `max_new_tokens` inside a run, the next turn after a speculative one, regenerate / edit with state snapshots after a speculative turn, prompts with an image so that rope deltas are non-zero).
* TypeScript (validating mock with scripted logits): the structure of the Gemma tests: accept / reject at every row, the re-run happens exactly when n < rows fed (count the dispatches), states are swapped once per round, partial and full flush of the full-attention layers,
  abort / error invalidate the cache and the snapshots, `prepareSpeculative`, the placeholder guard, support reasons.
* Real package: the E4B-style real test for `qwen35-4b-vl-pkg` rebuilt with `--spec-verify 4 8` (skipped without it).
* NPU (the user): greedy A/B on a text copy and a code edit (identical text up to floating-point noise), speed, free chat unchanged, a picture / video turn followed by a text turn with the option on, the second turn with reuse, preparation time and memory (including the peak).

## Risks

1. **Re-run rate:** at moderate acceptance the (a) cost eats the gain; measure tokens per round and the share of re-run rounds on real prompts (the page's stats get a counter) before deciding on (a') / (c).
2. **State bookkeeping:** a wrong swap shows up as slowly drifting text, not as an error; the tests compare long greedy generations to plain decoding at every accepted count.
3. **Rope of multimodal positions:** the verify rows must use the same positions as decode would.
4. **Compile time of the preparation:** two block kinds, head, tail, lm_head per C (a Qwen3.5 linear block is the largest graph of the families); progress is shown, once per session.
5. **Numerics:** a position inside a batch of rows differs from the single-row decode by floating-point noise, as elsewhere.

## Staged plan

1. Compiler (`compile.py`, plan schema, `rebuild-graphs`), the Python reference runner and tests.
2. `llm-qwen35.ts` (verify path, state swap and re-run, placeholder guard in the shared index), mock tests, page and docs, rebuild of the real Qwen3.5 package, the user's NPU run.
