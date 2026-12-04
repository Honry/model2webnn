# Speculative decoding (prompt lookup)

Experimental, OFF by default. The runtime can produce several tokens per pass of the model when the answer repeats text that is already in the conversation: it guesses the next few tokens by looking the
text up (no second model), checks the guess with ONE pass of the model over all of them, and keeps the part that the model would have written itself. The answer is the same as without it; only the number of
passes changes. Design and the cost model: [docs/superpowers/specs/2026-12-01-speculative-decoding-design.md](../superpowers/specs/2026-12-01-speculative-decoding-design.md).

## What it does

A decode step feeds one token through the whole model and reads all the weights for it. Speculative decoding spends that fixed cost on several tokens:

1. After every accepted token the runtime takes the last `ngram` tokens (default 3) of prompt + answer so far and looks for the same tokens earlier in that text. If they occurred, the tokens that followed
   the MOST RECENT earlier occurrence are the **draft** (at most `rows - 1` of them). No match: an ordinary decode step.
2. One **verify pass** feeds `[last token, draft ...]` (`rows` rows, unused rows are padding) through the verify graphs and returns the logits of every row.
3. The tokens are drawn row by row with the normal sampler (greedy = argmax). A draw that equals the draft token at that row is accepted and the next row is looked at; the first draw that does not equal it
   (or the row after the whole draft) is the last token of the round. A round therefore yields between 1 and `rows` tokens, and always at least what a plain step would have.

Greedy decoding gives exactly the tokens of plain decoding (up to the floating point noise of computing a position inside a batch of rows, which is of the size of the noise between prefill chunk sizes).
With sampling (the packages recommend a temperature), the draw at each row is the draw plain decoding would make at that position, so the result has the same distribution and the sampler is used exactly like
before: one draw per generated token, in order, and the presence penalty sees the draft tokens one by one. A draft token is accepted with the probability the model gives it, which is lower than the greedy
match rate (the model is not always sure of the copied token), so sampling gains a little less than greedy.

## When a round speculates

Two levels, both automatic once the option is on.

**The session can use the option** (`speculativeSupport()`, evaluated at load / first use; otherwise plain decoding with the reason in `stats.specNote` and one console line, never an error):
the caller asked (`speculative: { method: 'lookup' }`, on the page the switch or `spec=lookup`); the package has `plan.speculative` (built with `--spec-verify`); the KV update is `staged`; the cache is not a sliding window ring; verify graphs exist for the loaded max length with
`rows` not larger than the staging buffer; Qwen3.5: also the verify graphs of its two block kinds. The first use builds the verify graphs (a preparation step with progress).

**This step has a draft** (checked after every token, `NgramIndex.propose`): the last `ngram` tokens (default 3) occurred earlier in prompt + answer, followed by at least one token; none of them is an excluded placeholder id (pictures / videos of Qwen3.5); the draft is cut before an excluded id and
limited to `min(rows - 1, tokens still allowed - 1, free cache rows - 1)`. If any of that fails the step is an ordinary decode step. Otherwise the runtime ALWAYS runs a verify pass for the draft: there is no estimate of how likely it is to be accepted and no back-off after rejected drafts.
A draft that is rejected at its first row costs one verify pass (about two decode steps) for one token, so a workload that matches often but rarely agrees would be slower than plain decoding; none of the tested prompts did that. A back-off (stop drafting for a while after rejections, or require longer matches after a rejection) is possible in the shared loop and would need measurements first.

## When it helps, when it does not

It helps when the answer copies earlier text in long stretches: code edits ("rewrite this file with ..."), rewriting or proofreading a text, answers that quote a document or retrieved passages, lists that
repeat a pattern. It does nothing for answers that say something new (summaries in the model's own words, free chat, creative text): there is no draft, the runtime takes plain decode steps and the only cost
is the index lookup. A draft that is rejected at its first row costs a verify pass that was not needed, so it can be slower than plain decoding when drafts are proposed often and rarely accepted:
the gain per round is `tokens per round / cost of a verify pass relative to a decode step`; see the design note for the cost model. Whether it pays on a
device depends on that cost ratio, which is why the option exists for A/B comparison and is off by default.

## Where it works

| | |
|---|---|
| Runtime | `LLM` (the Qwen3-like runtime: Qwen3, Aion), `Gemma4LLM` (Gemma 4: [phase 2 design](../superpowers/specs/2026-12-03-speculative-decoding-gemma4-design.md)) and `Qwen35LLM` (Qwen3.5, with a re-run of the pass for the Gated DeltaNet layers, see below: [phase 3 design](../superpowers/specs/2026-12-04-speculative-decoding-qwen35-design.md)). The page offers the option for every package that reports support |
| KV protocol | staged only (the default). onehot / scatterND / tensorScatter variants and sliding window caches ignore it |
| Package | built with verify graphs: `m2w compile ... --spec-verify 4 8` or `m2w rebuild-graphs <package> --spec-verify 4 8` (weights are not touched). `plan.speculative` says which row counts and variants have them: the staged variants whose staging buffer holds a whole pass (`staging_rows >=` the largest row count). The compiler writes them for Qwen3-like packages, for **Gemma 4** packages (there `graphs.<variant>.verify.<max length>.<rows>` has `head`, `blocks` (attention kind -> graph: `sliding_attention_own` / `sliding_attention_shared` / `full_attention_own` / `full_attention_shared`), `tail` and `lm_head` instead of `block` / `block_groups`) and for **Qwen3.5** packages (see below); it refuses sliding window caches |
| `plan.recommended` | does NOT turn it on: the caller asks |

### Gemma 4

Same option, same protocol, same stats. Differences: the verify pass dispatches HEAD, one block graph per attention kind (single blocks only: there are no block groups of verify blocks, so the `grouped` and `lmHead`
options of the Qwen3-like runtime are ignored), the TAIL that keeps all rows and the lm_head of `rows` rows (HEAD + N - 1 blocks + TAIL + lm_head = 44 dispatches for the 42 layers of E4B, against 17 for a decode step with
block groups of 3; plain steps keep using the groups). A layer that shares K / V reads the main cache of its producer and the producer's staging buffer after the producer's update in the same pass. The per-layer embedding
rows of the draft tokens are asked for before the pass (`stats.pleHits` / `pleReads` count the distinct tokens of a pass) and the row of every sampled token as soon as it is drawn, so the pass does not wait for a byte-range read of the table file.
Build the graphs for an existing Gemma 4 package without touching its weights (the staged variants of the package get them; the files are written next to the other graphs):

    python -m m2w.cli rebuild-graphs <package> --spec-verify 4 8

The memory cost is the extra lm_head: it bakes a private copy of the int8 embedding table (about the size of the decode lm_head's table, 0.7 GB for E4B) and is built on the first use of the option only. The session option `lmHead: 'input'` (below, "The output table as one set of device tensors") removes that copy. The page's memory estimate per max length adds it (derived from the package's embedding files) while the option is on and supported. While the verify graphs are being built (the preparation) the peak is higher than the steady state by more than the table copy, because the compiler needs its own working memory; on a machine with little free memory the preparation is where it fails first (the page then shows the error of the build).

### Qwen3.5

Twenty-four of the 32 layers of Qwen3.5-4B are Gated DeltaNet layers: their state (a conv state of 3 rows and a recurrent matrix) is the state after ALL rows that were fed, so a rejected draft cannot be undone by moving a position. The packages carry what the re-run scheme needs ([phase 3 design](../superpowers/specs/2026-12-04-speculative-decoding-qwen35-design.md)): `m2w rebuild-graphs <package> --spec-verify 4 8` (or `compile --spec-verify 4 8`) adds, per staged variant whose staging buffer holds a whole pass, per max length and per row count, `head` (layer 0 is a linear layer), `blocks` (`linear_attention` / `full_attention` -> graph, single blocks, no groups), `tail` (all rows) and `lm_head` (one file per variant and row count, the parts of the decode lm_head). The linear blocks and the head take two more inputs than the decode graphs, `valid_mask` `[1,1,rows,1]` (1 for the first k rows of the pass, 0 for the rest) and `conv_select` `[1,3,rows+3,1]` (one-hot rows that pick the new conv state out of the 3 old rows and the rows of the pass); with the first k rows valid the pass leaves both states as if k tokens had been fed. The recurrence inside a linear verify block has two forms (`plan.speculative.linear_core`, also `linear_core` of the entry): `chunk` (the prefill sub-chunk core on 16 padded rows) for 8 rows, `unrolled` (that many decode steps in the graph) for 4. `plan.speculative` has the shape of the Gemma 4 entry plus `linear_core` (rows -> core) and `controls` (the two control inputs: names, shapes, meaning), so that a runtime can build the control tensors. `rebuild-graphs` touches neither the weights nor the image tower graphs (the vision graphs are written again from the plan, byte for byte the same).

The scheme a runtime follows (implemented by `Qwen35Runner` in `python/m2w/reference/qwen35_runner.py`): a pass READS the states from the current state tensors and WRITES them to the spare ones; all rows that were fed accepted: swap, done; n of them accepted: run the SAME pass again from the unchanged states with `valid_mask` = the first n rows and the matching `conv_select`, then swap (the full attention layers write the same staging rows again). So a round with a rejection costs two passes, and no re-run happens when all rows fed are accepted. The text positions after pictures use the same rope positions as decode (the rope delta of the multimodal positions).

**The two re-run modes** (`speculative.rerun`, URL `specRerun=linear|full`; absent = `linear`):

| mode | what the second pass dispatches | dispatches (32 layers, 24 of them linear) |
|---|---|---|
| `linear` (option (a'), the default) | HEAD + the blocks whose attention half is a Gated DeltaNet layer, nothing else | 24 |
| `full` (option (a), kept for comparison: `rerun: 'full'` / `specRerun=full`) | the whole chain again: HEAD + every block (no TAIL, no lm_head) | 32 |

Only the states of the Gated DeltaNet layers depend on how many rows are valid. Everything else a re-run would recompute is already right after the first pass: the activations of the first n rows (every layer is causal: row i only sees rows up to i), the K / V rows of the full attention layers in the staging buffer (the rows of the kept part are what the re-run would write again; the rest is masked and overwritten later) and the logits (the re-run never needed them). A block graph is "the feed-forward half of layer i-1 + the attention half of layer i", and a linear layer writes its states only inside the dispatch of its own attention half (HEAD for layer 0), so the `linear` re-run dispatches exactly those graphs, each with the `residual` / `attention_output` it had in the first pass, the old states as inputs and the spare states as outputs, and the controls of n rows; the full attention blocks, the TAIL and the lm_head are skipped, and the states are swapped once. A linear block that contains the feed-forward half of a full attention layer works the same way: its inputs are what that full attention block produced in the first pass. The outputs of a re-run dispatch that nobody needs (the next residual / attention output) go to a scratch pair, so that no input a later re-run dispatch reads is ever overwritten; the first pass keeps every block's inputs without any copy because the verify chain has one residual / attention-output tensor per layer. The graphs are the same in both modes (nothing to rebuild). The Python reference runner (`Qwen35Runner(rerun="linear")`) keeps the arrays of the first pass the same way; both modes give bit-identical states, staging rows and logits, and the same tokens.

`Qwen35LLM` (`llm-qwen35.ts`) implements exactly that: `verifyPass` dispatches HEAD, one block graph per layer of its kind (`linear_attention` / `full_attention`, single blocks), the TAIL that keeps all rows and the lm_head of `rows` rows (HEAD + N - 1 blocks + TAIL + lm_head = 34 dispatches for the 32 layers), with C-row activations and the controls `valid_mask` / `conv_select` written for every pass (padding rows of a short draft repeat the last real row and are not valid). The rope of row i is decode's position of that token (`position + rope delta + i`). `commitVerify(fed)` swaps the state tensors once per round (all rows kept), or first dispatches the pass again with the first `fed.length` rows valid (mode `full`: HEAD and every block; mode `linear`: HEAD and the linear blocks, see above; never TAIL or lm_head) and then swaps. The full attention layers use the staging buffer exactly as Qwen3 / Gemma do (a pass that does not fit flushes only the filled rows). `stats.specReruns` counts the rounds that needed the second pass and `stats.specRerunDispatches` the graph dispatches spent on them (`specRerun` says which mode ran); the page shows them as "N rounds needed a second pass" (Details: "Rounds needing a second pass"; with the `linear` mode the text adds "(linear layers only)"). Read it together with `tokensPerRound`: with few accepted tokens per round the second passes eat the gain, which is what the `linear` mode reduces; option (c) of the design note (a small state-advance graph) is not built. The default of `rerun` flips to `linear` once the device runs of it are validated.

* **Multimodal content is not in the text index.** The history the lookup searches is the prompt as the KV cache holds it, and the rows of pictures and videos are image-tower outputs, not words: a picture or a video gives no drafts, and a prompt that is mostly pictures has little to copy. Text around and after a picture is copied as usual (the rope delta of the picture is part of every row's position).
* **Placeholders are never drafted.** A prompt with pictures or videos holds runs of the same placeholder id (`<|image_pad|>` / `<|video_pad|>`, one per image token) between the start / end markers. An n-gram of identical placeholders matches itself and its draft is always rejected, which would cost a pass for nothing. The runtime hands the shared `NgramIndex` the ids of the image, video, vision-start and vision-end tokens of the model: n-grams that contain one are never indexed or looked up, and a draft is cut before the first one. The other families pass no such set and behave as before.
* **Memory.** The verify lm_head bakes its own copy of the int8 output table (the page's estimate adds it while the option is on and supported, derived from the package's embedding files). The linear states are not duplicated beyond what decode already holds (every state already has a spare). While the graphs are being built (the first use, or `prepareSpeculative`) the peak is higher than the steady state by more than the table copy (the compiler's own working memory); see Gemma 4 above. With the session option `lmHead: 'input'` there is no copy at all, see "The output table as one set of device tensors".
* Snapshots of KV reuse (regenerate / edit) are taken during the prefill, from the committed state tensors, exactly as without the option; a pass never writes a tensor that a snapshot holds (the spare of a layer is never a frozen one).

Everything that cannot run the option falls back to plain decoding without an error. `llm.speculativeSupport()` says beforehand whether the loaded session can use it and why not.

## API

```ts
llm.generate(tokens, { speculative?: { method: 'lookup'; rows?: number; ngram?: number; rerun?: 'full' | 'linear' } | false, ... })   // default off
llm.speculativeSupport(): { supported: boolean; rows: number[]; reason?: string }                         // also on Gemma4LLM, Qwen35LLM and Model
```

* `rows` (default 8): rows of the verify pass = the last token + up to `rows - 1` draft tokens. The package's graphs have fixed row counts (`plan.speculative.verify_rows`); the largest one not above `rows`
  is used (else the smallest).
* `ngram` (default 3): how many tokens must match. Fewer = more drafts and more wrong ones.
* `rerun` (Qwen3.5 only, the other families ignore it; default `'linear'`): what a round that kept fewer rows than it fed dispatches again, see "The two re-run modes" above. The chat page takes it from the URL, `specRerun=linear|full` (not given: the runtime's default).
## Preparing the graphs (build time)

The verify graphs are not built at load. They are built the first time the option is used (inside that `generate`, before the prefill, with `onProgress` events) or earlier on request:

```ts
await llm.prepareSpeculative({ rows?: 8, grouped?: false, lmHead?: 'constant' | 'input', concurrency?: 1, onProgress?, signal? })
  : Promise<{ supported: boolean; reason?: string; rows?: number; grouped?: boolean; lmHead?: 'constant' | 'input'; cached: boolean; buildMs: number; graphs: { name: string; ms: number }[] }>
```

* It builds exactly the graphs a verify pass dispatches, for ONE row count: head, tail, the lm_head of that many rows and the single block graph (the default, `grouped: false`; Gemma 4 and Qwen3.5: one block graph per attention kind, always). `grouped: true` builds the blocks as
  the groups of this session's size instead (`blocksPerGraph`; a size that does not divide the blocks also needs the group of the remainder, e.g. Aion 5 and 2; the single block is then not built). `generate({ speculative })`
  after it builds nothing (the generate option takes the same build choices, `buildConcurrency` instead of `concurrency`; a set that exists is reused as it is).
* Idempotent: a second call returns `cached: true`, `buildMs: 0`, `graphs: []`. Not supported (no verify graphs, not staged, window package) returns `{ supported: false, reason }` and does
  nothing. It throws while a generation runs. An abort (`signal`) or a failure rejects and leaves nothing behind (graphs and tensors of the unfinished set are released).
* `onProgress` gets `{ stage: 'speculative', message, loaded, total }`: once at the start (`loaded` 0), after every finished step (`message` = `built verify c8 head (1.2 s)` ...) and at the end (`ready`,
  `loaded == total`). Steps: one per graph, the activations of a pass, and with `lmHead: 'input'` the table upload.
* `graphs` (and, for what `generate` had to build itself, `stats.specBuild`) lists every step with its time: `verify c8 head`, `verify c8 block x5`, `verify c8 tail`, `verify c8 lm_head`, `verify c8 tensors`
  (and `verify c8 lm_head table upload`; Gemma 4 / Qwen3.5 name their blocks by kind: `verify c8 block linear_attention`, `verify c8 block full_attention`). `buildMs` is the wall time of the call. That is where to look for what dominates; the graph builds are device compiler time.
* What costs what: every graph is a separate compile, and a group of several blocks compiles for much longer than the sum of its parts would suggest. Groups save dispatches per pass, but on the device tested the
  verify pass is not limited by dispatches, so single blocks (the default) give about the same speed for a fraction of the preparation time; `grouped: true` stays available. The lm_head of C rows is a graph of its own that bakes a PRIVATE COPY of the embedding table (~0.4 GB) as constants: WebNN constants cannot be shared
  between graphs, so this is device memory and compile time on top of the decode lm_head.
* Experiments (off by default, compare on the device before using): the BUILD option `lmHead: 'input'` of `prepareSpeculative` / the generate option (Qwen3-like runtime only, the page's `specLmHead=input`) binds the embedding table to the verify lm_head as device tensors uploaded once (the package's `lm_head_input` graph)
  instead of baking a copy into the graph; the decode lm_head still bakes its own, so nothing is saved there (Gemma 4 and Qwen3.5 have the SESSION option `lmHead`, below, which does save the copy). `concurrency` > 1 builds that many
  graphs at the same time; it does not help on the NPU tested (the driver serialises the builds; nothing hangs), so the default is one at a time.

* Stats, per generation (absent when the option was not given): `specActive`, `specNote` (why it was ignored), `specRows`, `specPrepared` (the graphs existed before this generation), `specBuildMs` / `specBuild` (what this generation had to build, see above), `specRounds` (verify passes), `specDrafted` / `specAccepted` (draft tokens
  proposed / accepted), `specPlainSteps` (decode steps because no draft was found), `tokensPerRound` (tokens produced by decode passes / passes), `specReruns` (Qwen3.5 only: rounds whose pass ran a second time because fewer rows were accepted than fed), `specRerunDispatches` (Qwen3.5 only: the graph dispatches spent on those second passes) and `specRerun` (the mode that ran, `'full'` or `'linear'`). With the option on, `decodeSteps` counts the tokens
  produced by decode passes (every token but the first, as before), `tpotMs = decodeMs / decodeSteps` stays the time per generated token, and `stats.steps` / `stats.stepMs` have one entry per PASS (a round
  or a plain step; `steps[i].tokens` = the tokens it produced).
* Tokens of a round are yielded together after the pass. `signal` is checked between rounds. A stop token inside an accepted run ends the answer at that token (the tokens after it are not yielded), and
  `maxNewTokens` cuts exactly.
* KV reuse across turns is unchanged: the cache holds exactly the tokens that were fed (the accepted ones; rejected draft rows never count), so the next turn reuses them like after a plain answer.

## The output table as one set of device tensors (session option `lmHead: 'input'`, Gemma 4 and Qwen3.5)

WebNN constants cannot be shared between graphs, so with the default (`lmHead: 'constant'`) the decode lm_head and the verify lm_head each bake their own copy of the output table (int8 weight + a float16 scale per row; split into row blocks `lm_head_weight_<i>` /
`lm_head_scale_<i>` below WebNN's tensor size limit): about 0.6 GB per copy for Gemma 4 and Qwen3.5. With `lmHead: 'input'` the table is **uploaded once as device tensors** and bound to BOTH graphs, which then have the table as graph inputs:

* A session option (`SessionOptions.lmHead`, with `maxLength`, `variant` ...; `reconfigure` takes it too), default `'constant'` = exactly the behaviour and the graphs of before. On the chat page it is URL only (`lmHead=input`, an experiment, not a control).
* The package carries the input form next to the constant one (additive, written by `m2w compile` / `rebuild-graphs`; the weights are not touched): `graphs.<variant>.lm_head_input` (the decode lm_head, 1 row, for every variant) and, with verify graphs,
  `graphs.<variant>.verify.<max length>.<rows>.lm_head_input` next to `lm_head`. Same parts, names (`lm_head_weight_<i>` / `lm_head_scale_<i>`, role `weight`), shapes and data types as the constants of the constant graph; the rest of the graph is identical. A package built before has none.
* At load the runtime uploads the table once (the host copy it keeps for the embedding of the prompt tokens stays), builds the DECODE lm_head from `lm_head_input` and binds the tensors at every dispatch; the constant decode lm_head is never built in this mode, so there is no baked copy at all, in the steady state and during the preparation.
  The upload counts as weights time (`stats.weightsMs`, `stats.lmHeadUploadMs`). When speculative decoding prepares its verify lm_head it builds the C-row graph from the verify `lm_head_input` and binds the SAME tensors: no second upload, no second copy, and the C-row lm_head compiles without the table
  (the preparation is shorter). `reconfigure` keeps the tensors while the next session reads the same split (the same variant family; another compute type can split the table differently and uploads its own set, releasing the old one), releases them when the next session is `'constant'`,
  and `destroy()` releases them once.
* Never an error: a package without the input graphs for the variant, or tensors that cannot be created, run `'constant'` with a `console.info` and `stats.lmHead: 'constant'` + `stats.lmHeadNote` (why). Input decode graph but no verify input graph: the verify lm_head bakes its own copy (note in `stats.lmHeadNote`).
  `stats.lmHead` is `'input'` or `'constant'` (what is in effect), `stats.lmHeadUploadMs` the time of the upload. `prepareSpeculative` reports `lmHead` for the set it built.
* The Qwen3-like runtime (Qwen3, Aion) ignores the option: its table is one part and the device check of the input form said no-go there; its `lmHead` BUILD option of the verify pass (above) is a separate experiment.
* Memory hint: `expectedMemory({ ..., speculative: true, lmHead: 'input' })` adds nothing for the table copy when the package shares the table (`speculativeExtraBytes(plan, manifest, 'input')` = 0, `tableShared: true`); the table is counted once, in the weights. The page's tooltip says so (URL `lmHead=input`).
* Same answers: the reference runners (`Gemma4Runner`, `Qwen35Runner`) are unchanged (the interpreter result is identical); `python/tests/test_lm_head_input_package.py` runs the input graphs of the package through the runners' own lm_head path and requires bit-identical logits.

## How the cache stays right

The verify graphs are decode graphs with `rows` rows: the main cache is read-only, the rows are written into the staging buffer (`staging_row_selector` has one column per row, unused rows write nothing) and
each row sees the main cache and the staging rows up to itself (`protocol.verify_masks`). After the pass only the accepted rows are committed (`filled += accepted rows`); the others stay in the staging
buffer, hidden by the mask until the next pass or step overwrites them, so a rejected draft costs no rollback work. When the staging buffer has no room for a pass, only its filled rows are flushed into the main
cache (a partial flush: the flush graph is the same, the selector moves fewer rows).

## Tests

Python reference (`python/m2w/reference/graph_runner.py`: `verify()`, `commit()`, `generate_speculative()`, tests in `python/tests/test_speculative.py` and `test_staged_verify.py`; Gemma 4: `Gemma4Runner` in `gemma4_runner.py` with the same methods and a partial flush, tests in `python/tests/test_speculative_gemma4.py` and `test_staged_verify_gemma4.py`; the loop is `reference/speculative.py`): the verify block equals
sequential decode steps; speculative greedy decoding equals plain greedy decoding token for token on the tiny package with 8 / 32 / 64 staging rows, with drafts that hit and miss at every row, across flushes, with
stop tokens and `maxNewTokens` inside a run, and the cache of the next turn. TypeScript (`src/runtime/llm.speculative.test.ts` and, for Gemma 4, `src/runtime/llm-gemma4.speculative.test.ts` and, for Qwen3.5, `src/runtime/llm-qwen35.speculative.test.ts` on the validating mock, `protocol.test.ts` against the Python vectors): the same
equalities for the runtime, sampling with a seeded generator consuming the random stream like plain decoding, abort, errors, the ignored cases, and the real Qwen3-4B / Aion / Gemma 4 E4B packages (when built with verify graphs) over
hundreds of steps; for Gemma 4 also the verify chain (dispatch order, the shared-KV bindings across a flush, every input of every verify graph), the inputs of every pass recomputed from the protocol functions and the weight files, and the per-layer embedding prefetch. Qwen3.5 (`Qwen35Runner`: `verify` / `commit` with the re-run / `generate_speculative`, tests in `python/tests/test_speculative_qwen35.py`, the verify blocks in `test_staged_verify_qwen35.py`; numpy interpreter on the tiny golden Qwen3.5 package): the compiler writes the verify graphs and `plan.speculative` lists them, `rebuild-graphs` adds / keeps / removes them without touching the weights or the image tower graphs, speculative greedy decoding equals the plain greedy one at every accepted count with the re-run exactly when fewer rows than were fed are accepted (the linear states after the answer equal those of plain decoding), with short drafts, stop tokens and `max_new_tokens` inside a run, the next turn, regenerate / edit with the state snapshots, float32 / float16 and a prompt with a picture (non-zero rope delta); mutants (a wrong state swap, `valid_mask` or `conv_select`) fail them. The Python tests also cover the mode `linear` (`Qwen35Runner(rerun="linear")`, `rerun_dispatches`): states, staging rows and logits identical to the full re-run and to sequential decode steps at every accepted count, greedy speculative generation equal to plain greedy and to the full mode, the dispatches of a re-run recorded (HEAD + the linear blocks, each with the arrays the first pass fed it; the count follows the layer types: 24 for the 4B mix), pictures, the next turn and regenerate / edit, and mutants (a linear block re-run with the previous round's inputs or another block's inputs, a block forgotten) that fail. The TS Qwen3.5 tests add: the re-run happens exactly when fewer rows were accepted than fed (mode `full`: its dispatches are HEAD + the blocks of the first pass, from the same states, into the same spares; mode `linear`: HEAD + the linear blocks only, the bound inputs are the tensors the first pass produced for that block, the outputs nobody reads go to the scratch pair, no full attention block / TAIL / lm_head, no second staging swap; the two modes give the same tokens, cache, stats, host writes and state tensors; an error in the re-run and an abort leave nothing behind) and the states are swapped exactly once per round, accepted counts 1 .. 8 rows, partial and full flushes, the controls of every pass and re-run recomputed from `protocol.ts verifyControls` (golden vectors shared with `protocol.py`), the rows' rope with a non-zero rope delta, the placeholder guard (with and without it), the snapshots of regenerate / edit after a speculative turn (the end state of a turn is the snapshot of the next continuation, no dispatch ever writes a snapshot tensor), `prepareSpeculative`, and the real 4B package over hundreds of steps. What no test can say is the speed on a device.
