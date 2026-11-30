# KV cache reuse across turns: the idea in one page

For readers who know how an LLM decodes (prefill, KV cache, decode) but not this code base. The API, the per-family details and the test list are in [kv-reuse.md](kv-reuse.md); the design note is [../superpowers/specs/2026-11-30-kv-reuse-design.md](../superpowers/specs/2026-11-30-kv-reuse-design.md).

## The idea

In a chat, turn 2 starts with everything of turn 1 plus the new message. Turn 1 already computed the K / V rows of all of that, and they are still on the device.

```
without reuse   turn 2:  position = 0      prefill [ history .................. | new ]   (history is computed again)
with reuse      turn 2:  position = P      prefill [                              | new ]   (rows 0..P-1 are kept as they are)
```

Reuse is therefore one comparison and one start position at the beginning of `generate`:

1. Compare the new prompt with the token ids that are really in the cache and take the longest common prefix, length P (capped at n - 1 so at least one token runs and gives the logits).
2. Prefill only `tokens[P:]`, starting at row P: the masks, rope tables and write indices are built for that start position.
3. Decode as before. Nothing about decode changes, so the gain is the time to first token of every turn after the first, not the decode speed.

## Why it is not just "keep the KV"

| Problem | What the runtime does |
| --- | --- |
| The rows are only valid if the prefix is token for token the same | The cache keeps the exact token ids it holds; the longest common prefix decides how many rows are used. |
| The last sampled token is never fed, so it has no K / V row | The end-of-turn token (and the newline that follows it in the chat format) are part of the next prefill. This, the role header, the new message and the generation prompt are the "new" tokens of a turn: a short follow-up prefills a dozen or two tokens, not zero. |
| Rendering the history again does not give the ids that were fed (Qwen3 / Qwen3.5 drop the empty think block of earlier assistant turns) | `Conversation` (chat.ts) builds each prompt from the ids that were really fed. The model sees the empty think block of earlier turns: a small, documented deviation from the official template. |
| Qwen3.5 linear layers carry a state, not one row per token; a state cannot be rolled back | Normal continuation needs nothing. Regenerate and edit need the state at an earlier position, so the runtime keeps snapshots of the states; without a matching snapshot it prefills from zero. |
| Old pictures / videos of Qwen3.5 are expensive to encode | Their tokens are inside the reused prefix, so the image tower is skipped for them. |
| Stopping an answer or an error leaves a half written cache | `cachedTokens` is cut to what was really written, or the cache is dropped (the next prompt is prefilled in full). |

## When it does not apply

The runtime then does a full prefill, without an error:

- KV update `tensorScatter`: the prompt is padded in front, so the row of a token depends on the prompt length.
- Sliding-window caches (the opt-in window packages): rows are overwritten in a ring.
- The prompt differs early (an earlier message was edited, the history was trimmed), or the model, max length, KV update or chunk sizes changed (a new load starts empty): only the common prefix is reused, possibly nothing.

## Shorter prefill chunks help the follow-up turns

A follow-up prefills a few dozen tokens. With only a 256-row chunk loaded, those tokens still run a whole 256-row chunk, so the packages recommend two sizes (64 and 256 for Qwen3 / Aion / Gemma 4, 64 and 128 for Qwen3.5): the planner picks the small chunk for the short suffix and the large one for a long first prompt. The price is a few more graphs to build at load.

## What the user sees

- The line under an answer: `98 reused · 18 new`. The 18 are the new message plus the chat-format markers, not a failure to reuse.
- Details: prompt tokens, reused from earlier turns, new this turn.
- Session > Advanced: the switch "Reuse earlier turns" (default on; `reuse=0` in the URL turns it off). It is greyed out for KV updates and packages that cannot reuse.
- Regenerate and Edit under the last turn use the same mechanism: the turn is removed from the history and the prompt is sent again, and only the part after the first difference runs.

## Where it lives

- Runtime: `src/runtime/llm.ts`, `llm-gemma4.ts`, `llm-qwen35.ts` (common prefix, start position, snapshots), `chat.ts` (`Conversation`).
- Reference implementations for the tests: `python/m2w/reference/` (`PromptCache`, suffix prefill, snapshots); the tests compare a full prefill with reuse plus suffix prefill for every family and KV style.
- Page: `bench/raw/chat.js` and `chat-package.js` (the conversation, regenerate / edit, the switch, the numbers), `turn-script.js` (`turns=`, `followups=`, `@regen`, `@edit:`).
