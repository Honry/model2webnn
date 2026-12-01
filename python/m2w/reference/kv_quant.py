"""EXPERIMENTAL int8 KV cache study (docs/superpowers/specs/2026-12-01-kv-int8-design.md): the rows of the K / V caches are stored as int8 with scales. The reference runners keep float16 caches; this hook
rounds every row that is written into the cache to the int8 grid of its scale (quantize + dequantize), which is exactly what a graph that reads `dequantizeLinear(int8 cache, scale)` would see. Not wired
into any package: a spike to measure what the quantization costs in accuracy.

Granularities (K and V are set independently):
  none        not quantized (to measure K and V separately)
  tok         one scale per row and head (max |x| over head_dim / 127), computed when the row is written. Scale tensor [kv_heads, rows].
  chan_first  one scale per head and channel, from the first prefill chunk, fixed afterwards (rows that exceed it are clamped). Scale tensor [kv_heads, head_dim].
  chan_oracle the same with the maximum over the whole prompt of an unquantized pass (what a two-pass prefill would know).
  chan_blk    one scale per head, channel and block of `block` rows: prompt blocks from their own rows, decode rows use the last prompt block. Scale tensor [kv_heads, head_dim, rows / block].
  head_first / head_oracle   one scale per head (a single number), from the first chunk / the whole prompt. Scale tensor [kv_heads].
"""
from __future__ import annotations

import numpy as np

MODES = ("none", "tok", "chan_first", "chan_oracle", "chan_blk", "head_first", "head_oracle")


def _scale(amax) -> np.ndarray:
    return (np.maximum(amax, 1e-6) / 127.0).astype(np.float16).astype(np.float32)   # the scale tensor is float16


def _round(x: np.ndarray, scale: np.ndarray, stats: dict) -> np.ndarray:
    q = np.rint(x.astype(np.float32) / scale)
    stats["rows"] += x.shape[2]
    stats["clamped"] += int(np.count_nonzero(np.abs(q) > 127))
    stats["values"] += q.size
    return (np.clip(q, -127, 127) * scale).astype(np.float16)


class KVQuant:
    def __init__(self, k_mode: str, v_mode: str, calib: dict | None = None, block: int = 64):
        for m in (k_mode, v_mode):
            if m not in MODES:
                raise ValueError(f"unknown mode {m}: {MODES}")
        self.modes, self.calib, self.block = {"k": k_mode, "v": v_mode}, calib, block
        self.scales: dict = {}   # (layer, kind) -> array, or {block: array}
        self.stats = {kind: {"rows": 0, "clamped": 0, "values": 0} for kind in "kv"}

    # a calibration run (unquantized pass over the same prompt) gives the oracle scales: {(layer, kind): amax over rows [kv_heads, head_dim]}
    @staticmethod
    def calibrate(runner, n: int) -> dict:
        out = {}
        for layer in range(runner.spec.num_layers):
            for kind, arr in (("k", runner.k[layer]), ("v", runner.v[layer])):
                out[(layer, kind)] = np.abs(arr[0, :, :n].astype(np.float32)).max(axis=1)
        return out

    def _quantize(self, layer: int, kind: str, x: np.ndarray, begin: int, first: bool) -> np.ndarray:
        """x: rows [1, kv_heads, r, head_dim] being written at rows begin ..; returns the rows as the int8 cache holds them"""
        mode, key, stats = self.modes[kind], (layer, kind), self.stats[kind]
        if mode == "none":
            return x
        if mode == "tok":
            return _round(x, _scale(np.abs(x.astype(np.float32)).max(axis=3, keepdims=True)), stats)
        if mode in ("chan_oracle", "head_oracle"):
            amax = (self.calib or {})[key]
            if mode == "head_oracle":
                amax = amax.max(axis=1, keepdims=True)
            return _round(x, _scale(amax)[None, :, None, :], stats)
        if mode in ("chan_first", "head_first"):
            if first or key not in self.scales:
                amax = np.abs(x.astype(np.float32)).max(axis=2)[0]   # [kv_heads, head_dim]
                if mode == "head_first":
                    amax = amax.max(axis=1, keepdims=True)
                self.scales[key] = _scale(amax)
            return _round(x, self.scales[key][None, :, None, :], stats)
        # chan_blk: a scale per head, channel and block of rows
        table = self.scales.setdefault(key, {})
        out = x.copy()
        rows, row = x.shape[2], 0
        while row < rows:
            at = begin + row
            blk, take = at // self.block, min(rows - row, (at // self.block + 1) * self.block - at)
            chunk = x[:, :, row:row + take]
            if at < self.prompt_end:   # a prompt block: from its own rows
                if blk not in table or at % self.block == 0:
                    table[blk] = _scale(np.abs(chunk.astype(np.float32)).max(axis=2)[0])
                scale = table[blk]
            else:   # a decode row: the scale of the last prompt block
                scale = table[max(table)]
            out[:, :, row:row + take] = _round(chunk, scale[None, :, None, :], stats)
            row += take
        return out

    prompt_end = 0

    # ---- hooks of PackageRunner
    def after_prefill(self, runner, begin: int, valid: int) -> None:
        self.prompt_end = begin + valid   # the rows of the prompt written so far (decode rows come after it)
        for layer in range(runner.spec.num_layers):
            for kind, arrays in (("k", runner.k), ("v", runner.v)):
                arr = arrays[layer].copy()
                arr[:, :, begin:begin + valid] = self._quantize(layer, kind, arr[:, :, begin:begin + valid], begin, begin == 0)
                arrays[layer] = arr

    def after_step(self, runner, where: str, row: int) -> None:
        for layer in range(runner.spec.num_layers):
            for kind, arrays in (("k", runner.k if where == "main" else runner.sk), ("v", runner.v if where == "main" else runner.sv)):
                arr = arrays[layer].copy()
                arr[:, :, row:row + 1] = self._quantize(layer, kind, arr[:, :, row:row + 1], runner.position, False)
                arrays[layer] = arr
