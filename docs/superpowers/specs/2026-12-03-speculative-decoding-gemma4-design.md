# Speculative decoding for Gemma 4 (phase 2)

Status: design, 2026-12-03. Builds on [the phase 1 design](2026-12-01-speculative-decoding-design.md) (prompt lookup, verify pass, rollback through the staging buffer, exact sampling) and on its
user documentation [docs/models/speculative-decoding.md](../../models/speculative-decoding.md). Everything that holds for Qwen3 / Aion holds here and is not repeated; this note is the difference.

> **Status (2026-12-03): staged plan step 1 is built** (compiler: `check_spec_verify` accepts Gemma 4, `write_graphs_gemma4(spec_verify_rows=)`, `plan.speculative` + `graphs.<variant>.verify`, `m2w rebuild-graphs --spec-verify`;
> Python reference: `Gemma4Runner.verify / commit / generate_speculative` and the partial flush, tests in `python/tests/test_speculative_gemma4.py`; the golden tiny Gemma package has the verify graphs). The loop extraction (step 2) and the Gemma 4 runtime (step 3: `llm-gemma4.ts` verify path, `flush(count)`, tests on the mock; step 4: the page option, the docs, the rebuilt real E4B package) are built; what only a device can say (speed, memory, preparation time, the floating point noise of the verify pass) is open.

## Go / no-go (done)

A micro-benchmark with the real Gemma 4 E4B shapes (`bench/raw/specverifygemma.html`, graphs from `python/tools/spec_verify_bench_graphs_gemma4.py`) answered the open questions of the phase 1 note:

* the verify blocks of all four kinds (sliding / full x own / shared KV) at C = 4 and 8, the all-rows tail and the C-row lm_head build on the NPU, and their rows equal the decode graph fed row by row;
* a verify pass as single blocks (HEAD + 41 blocks + TAIL + lm_head = 44 dispatches, against 17 for the grouped decode step) costs less than 2.5 decode steps at both C and both lengths tested (rule: GO below 2.5).
  A round therefore pays off when it yields about two tokens on average. The numbers (machine, Chromium build) are in the local notes, not here.

So no block groups for verify, no `lm_head` on the device with argmax: the host argmax of C x 262144 logits is a small part of the pass.

## Scope

In: greedy and sampling (the exact point-mass scheme of phase 1), prompt lookup, staged KV (the default), the Gemma 4 runtime (`llm-gemma4.ts`), compiler support (`--spec-verify`, `rebuild-graphs`),
the page (the existing option becomes available when the loaded session reports support), tests, docs.
Out: window (ring) caches, block groups of verify blocks, the lm_head `input` variant, a device argmax, Qwen3.5 (phase 3), a draft model.

## Compiler

* `builders/gemma4.py` (done in the spike): `staged_verify` for the own and shared kinds, `build_tail_graph(all_rows=True)`, `build_lm_head_graph(rows=C)` with the real `lm_head_parts` and the softcap. Default graphs are byte-identical to before.
* `compile.py`: `check_spec_verify` accepts `gemma4` (still refuses window caches); `write_graphs_gemma4` takes `spec_verify_rows` and, per staged variant with `staging_rows >= max(C)`, writes per cache length L and per C:
  `head`, `blocks` (a map kind -> graph: `sliding_attention_own`, `sliding_attention_shared`, `full_attention_own`, `full_attention_shared`), `tail`; and per variant (independent of L) the `lm_head` of C rows.
  The `plan.speculative` document gets the same shape as for Qwen3-like packages with `blocks` in place of `block`; the TS type `VerifyGraphs` allows both.
  `m2w rebuild-graphs <package> --spec-verify 4 8` adds the graphs to an existing package (weights are not touched).
* Size: about 5 L x 2 C x 6 graphs per variant; the existing packages have 12 variants of which the staged ones are used. The row counts stay 4 and 8 (the runtime default 8).

## Runtime (`llm-gemma4.ts`)

The decode path of this runtime already has the pieces; a verify pass is the decode chain with C-row activations, the verify graphs and a C-column selector pair.

* **Support and build:** `speculativeSupport()` / `prepareSpeculative()` / `resolveSpeculative` replace the "not available" stubs, with the same contract as `LLM` (support check with a reason, idempotent prepare with progress and abort,
  lazy build inside the first `generate` that asks, graphs released by `reconfigure`). `buildVerify` builds HEAD, the four block kinds (single blocks), TAIL and the lm_head for ONE C, allocates the C-row activations
  (hidden, `pleToken [1,C,layers*ple]`, `ple [1,C,ple]`, rope per layer type, mask per type `[1,1,C,P+R]`, selectors `[R,C]`, logits `[1,C,vocab_padded]` and the host buffer) and keeps them in a `verifySets` map.
* **Dispatch:** `compileVerify` is the analogue of `compileDecode` (same `Ref` bookkeeping for main / staging / spare K and V buffers, so shared-KV layers read the producer's main cache plus its staging buffer AFTER the producer's update in this pass).
* **Verify pass:** (1) a partial `flush(filled)` when `filled + valid > R`; (2) the embedding rows of `[pending token, draft...]` (embed scale as in decode), the PLE rows through `pleRows` (the draft tokens were prefetched with `pleAhead`
  before the pass: the draft is known in advance), padding rows copy the last valid row; (3) `verifyRopeTables`, `verifyMasks` per layer type, `verifySelectors` (protocol functions shared with Qwen3-like models, golden vectors exist);
  (4) enqueue, read the whole `[1,C,vocab_padded]` logits once.
* **`flush(count)`:** the Gemma flush gets the `count` parameter of `LLM.flush` (a partial flush writes `count` rows and advances the base by `count`); `rollBack` and the normal 64-token flush keep the default.
* **Loop:** `speculativeLoop` is moved out of `llm.ts` into `speculative.ts` as a function over a small host interface (`step`, `verifyPass`, `commitVerify`, `cacheFull`, positions, stats, sampler hooks) used by both runtimes
  (about 80 lines moved, a few lines changed in each runtime). The Gemma host additionally calls `pleAhead` for the draft before the pass. Sampling, the presence of the last token, stop tokens, `maxNewTokens`, abort and the error
  handling behave as in phase 1 (the tests of phase 1 are the specification).
* **Reuse of earlier turns:** unchanged: accepted tokens are committed to the prompt cache like decoded ones.
* **Memory:** with `lmHead: 'constant'` the C-row lm_head bakes a private copy of the int8 table (about the size of the decode lm_head); it is built on the first use of the option. The default is now the session option `lmHead: 'input'` (see the follow-up under the risks): one set of device tensors, no copy. The page memory hint (`weights + KV + 2 GiB`) gets the verify lm_head added only when the copy exists (`lmHead=constant`, or a package without the input graphs).

## Page

No new control: `Speculative decoding (experimental)` in Advanced is offered when `speculativeSupport()` says yes. The texts that say "Qwen3-like models only" are updated; the unsupported reason of a package without verify graphs
stays the explanation.

## Tests

* Python (numpy interpreter, tiny Gemma package): the compiler writes verify graphs for it and the plan lists them; the reference `Gemma4Runner` gets `verify` / `commit` / `generate_speculative` and a partial flush, and a speculative greedy
  generation equals the plain greedy one (several draft lengths, staging sizes, float32 / float16, the next turn after a speculative one, shared-KV kinds across a flush).
* TypeScript (validating mock ML with scripted logits, like `llm.speculative.test.ts`): accept / reject at every row, partial and full flush, `maxNewTokens` and a stop token inside a run, abort and error invalidating the cache, sampling stream consumption,
  `prepareSpeculative` (idempotent, abort and failure clean up, reconfigure releases), the ignored cases (non-staged, ring), PLE rows of C tokens (one read per draft token, cache hits, prefetch), loop sharing (the existing Qwen3 tests stay green).
* Real package (skipped without it): the E4B package rebuilt with `--spec-verify 4 8`.
* NPU (the user): greedy output of an A/B run equals the plain run up to floating point noise (`temperature: 0`); the speed on a copy-heavy prompt; free chat is not slower; memory and the preparation time.

## Risks

1. **Compile time of the preparation:** four block kinds + head + tail + lm_head per C (a few seconds each in the spike); shown with progress, done once per session.
2. **Shared-KV mistakes** show up as wrong tokens only after a flush: tests across flushes with random caches.
3. **PLE stalls:** a draft token whose PLE row left the LRU cache waits for a byte-range read; the prefetch hides it, long prompts can still miss.
4. **Numerics:** a position inside a batch of C rows differs from the single-row decode by floating point noise (as for chunk sizes in prefill); greedy output is not guaranteed bit-identical.
5. **Memory:** one more copy of the lm_head table while the option is on (first version). Follow-up, now the DEFAULT (opt out with `lmHead: 'constant'` / URL `lmHead=constant`): the session option `lmHead: 'input'` uploads the table once as device tensors and binds them to the decode AND the verify lm_head (packages carry `lm_head_input` graphs next to `lm_head`: per variant and, in the verify entries, per C), so no copy is baked anywhere; see docs/models/speculative-decoding.md "The output table as one set of device tensors".

## Staged plan

1. Compiler (`compile.py`, plan schema, `rebuild-graphs`), Python reference runner and tests.
2. Loop extraction into `speculative.ts` (no behaviour change; Qwen3 tests prove it).
3. `llm-gemma4.ts` verify path, `flush(count)`, mock tests.
4. Page texts, docs (`speculative-decoding.md` "Where it works", the phase 1 note's status), rebuild of the real E4B package, the user's NPU run.
