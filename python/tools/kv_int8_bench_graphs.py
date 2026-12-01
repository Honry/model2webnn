"""Graph files for the int8 KV micro-benchmark (bench/raw/kvint8.html): ONE staged decode BLOCK graph (attention half of a layer + the feed-forward half of the one before) of a package's model, at cache
lengths L, with the main KV cache as float16 (what the packages have now) and as int8 + scales read through dequantizeLinear (experimental, see docs/superpowers/specs/2026-12-01-kv-int8-design.md).
    python tools/kv_int8_bench_graphs.py <package> <out dir> [--lengths 1024 4096 16384] [--staging-rows 32] [--compute float32]
Writes <out>/graphs/<variant>_L<L>.json and <out>/kvint8.json (the variant table the page reads)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m2w.frontends.hf_llm import arch  # noqa: E402
from m2w.frontends.hf_llm.builders import decoder as D  # noqa: E402
from m2w.ir import serialize  # noqa: E402

# name -> kv_int8 option of the block builder (None: the float16 cache of today)
VARIANTS = {
    "f16": None,
    "int8-tok": {"k": "tok", "v": "tok", "zero_point": "const"},
    "int8-tok-nozp": {"k": "tok", "v": "tok", "zero_point": "none"},
    "int8-chan": {"k": "chan", "v": "tok", "zero_point": "const"},
    "int8-head": {"k": "head", "v": "head", "zero_point": "const"},
}


def build(package: Path, out: Path, lengths, staging_rows: int, compute: str) -> dict:
    spec = arch.ModelSpec.from_dict(json.loads((package / "model.json").read_text()))
    plan = json.loads((package / "plan.json").read_text())
    opt = D.GraphOptions(**{k: v for k, v in plan["profile"].items() if k in D.GraphOptions.__dataclass_fields__})
    opt = D.with_options(opt, kv_style="staged", compute_type=compute, staging_rows=staging_rows)
    dims = spec.decoder_dims()
    (out / "graphs").mkdir(parents=True, exist_ok=True)
    table = {"package": package.name, "layers": spec.num_layers, "kv_heads": spec.num_kv_heads, "head_dim": spec.head_dim, "heads": spec.num_heads, "staging_rows": staging_rows, "compute": compute,
             "variants": {name: dict(q8 or {}) for name, q8 in VARIANTS.items()}, "lengths": list(lengths), "files": {}}
    for L in lengths:
        for name, q8 in VARIANTS.items():
            graph = D.build_block_graph(dims, opt, seq=1, past_len=L - 1, name=f"decode_block_{name}_L{L}", kv_int8=q8)
            path = out / "graphs" / f"{name}_L{L}.json"
            serialize.dump(graph, path)
            table["files"][f"{name}_L{L}"] = f"graphs/{path.name}"
    (out / "kvint8.json").write_text(json.dumps(table, indent=1))
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("package")
    ap.add_argument("out")
    ap.add_argument("--lengths", type=int, nargs="+", default=[1024, 4096, 16384])
    ap.add_argument("--staging-rows", type=int, default=32)
    ap.add_argument("--compute", default="float32")
    args = ap.parse_args()
    t = build(Path(args.package), Path(args.out), args.lengths, args.staging_rows, args.compute)
    print(f"{len(t['files'])} graphs in {args.out}")
