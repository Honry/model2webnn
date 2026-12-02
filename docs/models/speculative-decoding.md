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

## When it helps, when it does not

It helps when the answer copies earlier text in long stretches: code edits ("rewrite this file with ..."), rewriting or proofreading a text, answers that quote a document or retrieved passages, lists that
repeat a pattern. It does nothing for answers that say something new (summaries in the model's own words, free chat, creative text): there is no draft, the runtime takes plain decode steps and the only cost
is the index lookup. A draft that is rejected at its first row costs a verify pass that was not needed, so it can be slower than plain decoding when drafts are proposed often and rarely accepted:
the gain per round is `tokens per round / cost of a verify pass relative to a decode step`; see the design note for the cost model. Whether it pays on a
device depends on that cost ratio, which is why the option exists for A/B comparison and is off by default.

## Where it works

| | |
|---|---|
| Runtime | `LLM` (the Qwen3-like runtime: Qwen3, Aion). Gemma 4 and Qwen3.5 ignore the option (a plain `console.info` line, `stats.specActive = false`, `stats.specNote`) |
| KV protocol | staged only (the default). onehot / scatterND / tensorScatter variants and sliding window caches ignore it |
| Package | built with verify graphs: `m2w compile ... --spec-verify 4 8` or `m2w rebuild-graphs <package> --spec-verify 4 8` (weights are not touched). `plan.speculative` says which row counts and variants have them: the staged variants whose staging buffer holds a whole pass (`staging_rows >=` the largest row count) |
| `plan.recommended` | does NOT turn it on: the caller asks |

Everything that cannot run the option falls back to plain decoding without an error. `llm.speculativeSupport()` says beforehand whether the loaded session can use it and why not.

## API

```ts
llm.generate(tokens, { speculative?: { method: 'lookup'; rows?: number; ngram?: number } | false, ... })   // default off
llm.speculativeSupport(): { supported: boolean; rows: number[]; reason?: string }                         // also on Gemma4LLM / Qwen35LLM / Model (always unsupported there)
```

* `rows` (default 8): rows of the verify pass = the last token + up to `rows - 1` draft tokens. The package's graphs have fixed row counts (`plan.speculative.verify_rows`); the largest one not above `rows`
  is used (else the smallest). The verify graphs of a row count are built the first time the option is used (build time, and device memory for the lm_head of that many rows: the embedding table is baked into
  that graph like into the decode lm_head) and kept until the session is reconfigured; nothing is built unless the option is used.
* `ngram` (default 3): how many tokens must match. Fewer = more drafts and more wrong ones.
* Stats, per generation (absent when the option was not given): `specActive`, `specNote` (why it was ignored), `specRows`, `specRounds` (verify passes), `specDrafted` / `specAccepted` (draft tokens
  proposed / accepted), `specPlainSteps` (decode steps because no draft was found), `tokensPerRound` (tokens produced by decode passes / passes). With the option on, `decodeSteps` counts the tokens
  produced by decode passes (every token but the first, as before), `tpotMs = decodeMs / decodeSteps` stays the time per generated token, and `stats.steps` / `stats.stepMs` have one entry per PASS (a round
  or a plain step; `steps[i].tokens` = the tokens it produced).
* Tokens of a round are yielded together after the pass. `signal` is checked between rounds. A stop token inside an accepted run ends the answer at that token (the tokens after it are not yielded), and
  `maxNewTokens` cuts exactly.
* KV reuse across turns is unchanged: the cache holds exactly the tokens that were fed (the accepted ones; rejected draft rows never count), so the next turn reuses them like after a plain answer.

## How the cache stays right

The verify graphs are decode graphs with `rows` rows: the main cache is read-only, the rows are written into the staging buffer (`staging_row_selector` has one column per row, unused rows write nothing) and
each row sees the main cache and the staging rows up to itself (`protocol.verify_masks`). After the pass only the accepted rows are committed (`filled += accepted rows`); the others stay in the staging
buffer, hidden by the mask until the next pass or step overwrites them, so a rejected draft costs no rollback work. When the staging buffer has no room for a pass, only its filled rows are flushed into the main
cache (a partial flush: the flush graph is the same, the selector moves fewer rows).

## Tests

Python reference (`python/m2w/reference/graph_runner.py`: `verify()`, `commit()`, `generate_speculative()`, tests in `python/tests/test_speculative.py` and `test_staged_verify.py`): the verify block equals
sequential decode steps; speculative greedy decoding equals plain greedy decoding token for token on the tiny package with 8 / 32 / 64 staging rows, with drafts that hit and miss at every row, across flushes, with
stop tokens and `maxNewTokens` inside a run, and the cache of the next turn. TypeScript (`src/runtime/llm.speculative.test.ts` on the validating mock, `protocol.test.ts` against the Python vectors): the same
equalities for the runtime, sampling with a seeded generator consuming the random stream like plain decoding, abort, errors, the ignored cases, and the real Qwen3-4B / Aion packages (when built with verify graphs) over
hundreds of steps. What no test can say is the speed on a device.
