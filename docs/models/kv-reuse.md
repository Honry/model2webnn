# KV cache reuse across turns

A chat turn normally starts with the whole conversation as one prompt. The runtime keeps the token ids whose K / V rows are in the KV cache and prefills only what is new: the second turn pays the prefill of the
new user message instead of the prefill of the whole history, and a Qwen3.5 picture or video of an earlier turn is not encoded again. Decode speed does not change. It works for all four families
(Qwen3, Aion, Gemma 4, Qwen3.5) and is ON by default. Design: [docs/superpowers/specs/2026-11-30-kv-reuse-design.md](../superpowers/specs/2026-11-30-kv-reuse-design.md). The idea in one page: [kv-reuse-explained.md](kv-reuse-explained.md).

## API

```ts
llm.generate(tokens, { reuse?: boolean /* default true */, images?, videos?, ... })   // `tokens`: the FULL prompt, as without reuse
llm.resetCache(): void                                                                // forget the cache: the next prompt is prefilled in full
llm.stats.promptTokens    // the full prompt length (after the image / video tokens are expanded)
llm.stats.cachedTokens    // tokens that were in the cache when the prompt arrived
llm.stats.reusedTokens    // leading tokens of the prompt that were found in it (not prefilled again)
llm.stats.prefillTokens   // tokens that were prefilled = promptTokens - reusedTokens (the prefill plan is the plan of these)
class Conversation(format, tokenizer, { system?, now?, imagePrompt? })               // chat.ts
  .prompt(user, { images?: number, videos?: string[] }): number[]   // the history as fed + the new user turn
  .commit(prompt, answer: number[])                                  // the turn was answered (answer = the generated ids, stop token last)
  .pop()                                                             // regenerate / edit the last message: forget the last answered turn
  .clear(); .length; .ids
withoutPixels(imageOrVideo)   // vision.ts: the same picture / video with `patches: null` (video: every group null) and its content `key`
imageKey(image), videoKeys(video)   // the identities used to recognise a picture / group of an earlier turn
PreparedImage { patches: Half | null; key?: string; ... }, PreparedVideo { groups: (Half | null)[]; keys?: string[]; ... }
```

`generate()` compares the new prompt with the cached ids, keeps the longest common prefix (at most all but the last token: its logits start the answer), rolls the cache back to it and prefills the rest from
that position. The ids the cache holds are exactly the prompt plus the tokens the decode steps FED: the last sampled token is not in it (the next decode step feeds it), and the stop token is never fed. A page
that wants the reuse to work passes the full history every turn; what is not reused is prefilled, never an error.

## What is reused, and when it is not

| situation | reused |
|---|---|
| next turn after an answer (continuation) | all of it: the prompt and the fed answer tokens |
| regenerate (same prompt) | all but the last token (Qwen3.5: up to the last prefill chunk, see below) |
| edit of the last user message | up to the first token that differs (Qwen3.5: down to the start of the last turn) |
| edit deeper in the history | up to the first difference (Qwen3.5: only if a state snapshot exists at or before it, else a full prefill) |
| a stopped generation | the prompt chunks that were finished, and the tokens the decode fed |
| `tensorScatter` KV style | never: the prompt is padded in FRONT, so row positions depend on the prompt length |
| window caches (`--sliding-cache window`) | never: the ring has overwritten old rows |
| `reuse: false`, an error in a prefill / decode step, `resetCache()`, `reconfigure()` / another model, another max length | the next prompt is prefilled in full |

Rollback per style: staged flushes the staging buffer into the main cache first when the cut is beyond the last flush (otherwise the staged rows are simply discarded); one-hot and scatterND only move the
position back (rows from the cut on are stale: masked, then overwritten). Gemma 4 shared-KV layers and the per-layer embedding rows only see the new suffix.

Qwen3.5 has Gated DeltaNet layers whose conv / recurrent state cannot be rolled back. A continuation needs nothing (the live state is the state at the end of the cache). For regenerate and edit the runtime
keeps two snapshots per generation: the state at the start of the suffix and the state before the last prefill chunk. A snapshot is a set of tensors that is not written again (the double-buffered state tensors
rotate through a small pool, no copy). The cut is lowered to the nearest snapshot at or before it; without one the prompt is prefilled in full from zero states.

## Pictures and videos (Qwen3.5)

Every picture / video group has a content key (`prepareImage`, `prepareVideo` set it). A run of vision tokens is reused only when its key is the cached one (and text that happens to hold the same pad ids is not
a match). The MRoPE positions are always computed over the FULL prompt with the grids of ALL pictures and groups, so the rope delta of the decode steps is the same as without reuse. The tower runs only for the
pictures / groups that have a token past the reused prefix; for the others the page may pass `withoutPixels(image)` (no pixel data kept). A picture without pixels whose tokens are NOT in the cache (it was edited
away, or the cache was reset) is an error that names it: pass its pixels. The progress events of a video (`stage: 'video'`) only cover the groups that run.

## What a page does

* Pass the full token list every turn, as before; keep the conversation as ids with `Conversation` (below) and pass every picture / video of the conversation (old ones `withoutPixels`).
* `llm.resetCache()` when the chat is cleared, the model or an option the graphs depend on changes (kvStyle, max length, chunk sizes, window), and for a "no reuse" setting use `generate(..., { reuse: false })`.
* Show `stats.reusedTokens` / `stats.prefillTokens` next to the time to first token.

### Conversation and the official chat template

`buildPrompt` re-renders the history from text with the official template. For Qwen3 / Qwen3.5 that differs from what the cache holds: the generation prompt ends with an empty think block, which the template
drops when the same turn is rendered again as history, so the cached ids stop matching at the end of the previous prompt and only the first part of the history would be reused. `Conversation` builds the next prompt from the ids
that were fed (previous prompt ids + generated ids + the rest of the end-of-turn text + the new user turn tokenized on its own), so the whole cache is reused. The deviation: the model sees the (empty) think block of
earlier turns, which the official template would remove. `buildPrompt` stays available as the official re-render; with it, reuse stops at the first token that differs and the rest is prefilled.
