"""The greedy loop of speculative decoding by prompt lookup over a reference runner (PackageRunner, Gemma4Runner, Qwen35Runner): the executable specification of the TS loop (docs/models/speculative-decoding.md).
The runner provides prefill(), step(), verify(token, draft), commit(fed), cache_full, position, P and spec_rows."""
from __future__ import annotations

import numpy as np

from . import protocol


def generate_speculative(runner, tokens: list, max_new_tokens: int, eos=(), rows: int = 0, ngram: int = 3, drafter=None, prefill=None) -> tuple:
    """Greedy decoding with speculative decoding by prompt lookup. Returns (generated token ids, stats). Must give EXACTLY the tokens of runner.generate() (up to float noise of the verify pass); stats: rounds
    (verify passes), drafted / accepted draft tokens, plain steps. `drafter(history, ngram, max_draft)` replaces protocol.lookup_draft (tests: drafts that miss at chosen rows). `prefill`: keyword arguments of runner.prefill (Qwen3.5: images / videos)."""
    rows = rows or runner.spec_rows
    stats = {"rounds": 0, "drafted": 0, "accepted": 0, "plain_steps": 0}
    logits = runner.prefill(tokens, **(prefill or {}))
    history, out = list(tokens), []
    token = int(np.argmax(logits))
    out.append(token), history.append(token)
    while not (token in eos or len(out) == max_new_tokens or runner.cache_full):
        room, remaining = runner.P - runner.position, max_new_tokens - len(out)
        draft = (drafter or protocol.lookup_draft)(history, ngram, min(rows - 1, remaining - 1, room - 1))
        if not draft:   # a normal decode step
            token = int(np.argmax(runner.step(token)))
            stats["plain_steps"] += 1
            out.append(token), history.append(token)
            continue
        logits = runner.verify(token, draft)
        stats["rounds"] += 1
        stats["drafted"] += len(draft)
        emitted = []
        for i in range(len(draft) + 1):   # row i gives the token after the i-th row; it is a draft hit when it equals draft[i]
            t = int(np.argmax(logits[i]))
            emitted.append(t)
            if t in eos or len(out) + len(emitted) == max_new_tokens or i == len(draft) or t != draft[i]:
                break
        stats["accepted"] += sum(1 for i, t in enumerate(emitted) if i < len(draft) and t == draft[i])
        runner.commit([token, *emitted[:-1]])   # the pending token and the emitted ones except the last (which is the next pending token: not fed yet; a stop token is never fed)
        out.extend(emitted), history.extend(emitted)
        token = emitted[-1]
    return out, stats
