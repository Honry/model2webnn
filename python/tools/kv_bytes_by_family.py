"""Bytes of the KV cache per family against the weights a decode step reads (arithmetic from model.json / the weights manifest of a package; no device involved).
    python tools/kv_bytes_by_family.py <package> [<package> ...] [--lengths 1024 4096 16384]
Per decode step the runtime reads every layer's weights once (int4 projections + scales, the int8 lm_head table) and, per attention layer, the K / V rows of its cache: `rows` = L for a full cache,
min(L, window) for a window cache; a layer that shares K / V reads its producer's cache again. Qwen3.5: only the full-attention layers have a KV cache (the Gated DeltaNet layers keep a constant state)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def family_numbers(package: Path, lengths):
    m = json.loads((package / "model.json").read_text())
    manifest = json.loads((package / "weights" / "manifest.json").read_text())
    size = lambda f: f.get("bytes") or sum(t["bytes"] for t in f["tensors"])  # noqa: E731
    per_step = sum(size(f) for f in manifest["files"] if f.get("role") in ("layer", "embedding", "head_extra"))   # what a decode step reads (the per-layer embedding table of Gemma 4 is host side: one row per token)
    types, window, producers = m["layer_types"], m.get("sliding_window") or 0, m.get("kv_producer") or []
    dims = m.get("layer_dims") or {}

    def kv_row(layer):   # bytes of ONE row (K + V, float16) of the cache this layer reads
        d = dims.get(types[layer], {})
        return 2 * d.get("num_kv_heads", m["num_kv_heads"]) * d.get("head_dim", m["head_dim"]) * 2

    layers = [i for i in range(m["num_layers"]) if types[i] != "linear_attention"]
    own = [i for i in layers if not producers or producers[i] in (-1,) or i >= len(producers)]
    out = {"package": package.name, "weights_mib_per_step": per_step / 2**20, "attention_layers": len(layers), "layers_with_own_cache": len(own), "window": window, "rows": {}}
    out["kv_bytes_per_row_all_growing_layers"] = sum(kv_row(i) for i in own)   # full cache: every own-cache layer grows by this much per row
    for L in lengths:
        for kind in ("full cache", "window cache") if window else ("full cache",):
            rows = lambda i: min(L, window) if kind == "window cache" and types[i] == "sliding_attention" else L  # noqa: E731
            stored = sum(kv_row(i) * rows(i) for i in own)
            read = sum(kv_row(i) * rows(i) for i in layers)   # a sharing layer reads the producer's rows again
            out["rows"][f"{kind} L={L}"] = {"stored_mib": stored / 2**20, "read_mib_per_step": read / 2**20, "share_of_step_bytes": read / (read + per_step),
                                            "int8_saves_mib_stored": stored / 2 / 2**20, "int8_share_of_step_bytes": read / 2 / (read / 2 + per_step)}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("packages", nargs="+")
    ap.add_argument("--lengths", type=int, nargs="+", default=[1024, 4096, 16384])
    args = ap.parse_args()
    for p in args.packages:
        r = family_numbers(Path(p), args.lengths)
        print(f"{r['package']}: weights {r['weights_mib_per_step']:.0f} MiB per step, {r['attention_layers']} attention layers ({r['layers_with_own_cache']} with their own cache), "
              f"{r['kv_bytes_per_row_all_growing_layers']} bytes of K+V per row over the layers with a cache (float16), window {r['window'] or 'none'}")
        for k, v in r["rows"].items():
            print(f"   {k:20s} stored {v['stored_mib']:8.1f} MiB (int8 {v['stored_mib'] / 2:8.1f}) | read per step {v['read_mib_per_step']:8.1f} MiB = {v['share_of_step_bytes'] * 100:4.1f} % of the step's bytes "
                  f"(int8: {v['int8_share_of_step_bytes'] * 100:4.1f} %)")
