"""KV cache reuse across turns, the reference side (docs/superpowers/specs/2026-11-30-kv-reuse-design.md; the TS runtimes implement the same policy): the tokens whose K / V are in the cache, the longest
common prefix with the next prompt, and the identity of the pictures / video groups that filled runs of vision pad tokens."""
from __future__ import annotations

import hashlib

import numpy as np


def common_prefix(a: list, b: list) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def vision_key(patches) -> str:
    """the identity of an image / temporal group: a hash of its (float16) patches (a picture without pixel data has no identity of its own: pass its key)"""
    if patches is None:
        raise ValueError("a picture / group without pixel data needs its key (entry[2])")
    return hashlib.sha1(np.ascontiguousarray(patches, np.float16).tobytes()).hexdigest()


def vision_runs(tokens: list, pads: dict, keys: dict) -> list:
    """The runs of vision pad tokens of an (expanded) prompt as (start, length, key, kind, index), in order. pads: pad token id -> kind ('image' | 'video'); keys: kind -> the keys of the images / groups in order."""
    runs, used, i = [], {kind: 0 for kind in keys}, 0
    while i < len(tokens):
        kind = pads.get(tokens[i])
        if kind is None:
            i += 1
            continue
        j = i
        while j < len(tokens) and tokens[j] == tokens[i]:
            j += 1
        runs.append((i, j - i, keys[kind][used[kind]], kind, used[kind]))   # (start, length, key, kind, index among the images / groups of that kind)
        used[kind] += 1
        i = j
    return runs


class PromptCache:
    """The tokens fed into the KV cache (cache row j = position j), exactly: the prompt of the last generation plus the tokens its decode steps fed (the last sampled token is NOT in it), and the runs of
    vision pad tokens among them with the key of the picture / group."""

    def __init__(self):
        self.tokens: list = []
        self.runs: list = []

    def reset(self) -> None:
        self.tokens, self.runs = [], []

    def commit(self, tokens: list, runs=()) -> None:
        self.tokens, self.runs = list(tokens), [tuple(r[:3]) for r in runs]

    def feed(self, token: int) -> None:
        self.tokens.append(int(token))

    def match(self, tokens: list, runs=()) -> int:
        """How many leading tokens of the new prompt are in the cache: the common prefix, at most len - 1 (the last token is prefilled: its logits start the answer), cut back to the start of a vision run
        whose picture / group is not the cached one."""
        lcp = min(common_prefix(self.tokens, tokens), len(tokens) - 1)
        if lcp <= 0:
            return 0
        mine = {start: (length, key) for start, length, key in self.runs}
        for start, length, key, *_ in runs:
            if start >= lcp:
                break
            if mine.get(start) != (length, key):
                return start
        theirs = {start: (length, key) for start, length, key, *_ in runs}   # and the cached runs must be in the new prompt too (a picture of the cache against text with the same token ids)
        for start, length, key in self.runs:
            if start >= lcp:
                break
            if theirs.get(start) != (length, key):
                return start
        return lcp
