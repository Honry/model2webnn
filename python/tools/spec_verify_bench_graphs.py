"""Graph files for the speculative-decoding cost micro-benchmark (bench/raw/specverify.html): what does a VERIFY pass cost, i.e. C tokens through one block in ONE dispatch against the existing cache?
    python tools/spec_verify_bench_graphs.py <package> <out dir> [--lengths 1024 4096] [--verify-rows 1 2 4 8 16 32 64] [--prefill-rows 16 32 64 128] [--lm-rows 1 2 4 8 16 32 64] [--staging-rows 32]
Writes <out>/graphs/*.json and <out>/specverify.json (the table the page reads). Three kinds of graphs, all of ONE block (attention half of a layer + the feed-forward half of the one before), P = L - 1 cache rows:
  verify   STAGED verify block (GraphOptions.staged_verify, an experiment): the main cache is read-only, the C rows of the draft are written into the staging buffer (selector [R, C]), the attention reads
           concat(main cache, staging buffer) with a causal mask inside the staging rows. C = 1 is the decode block of the packages (same graph). The rollback of a rejected suffix is free (rows past the
           accepted ones are masked, then overwritten), the cost is what this benchmark measures.
  prefill  the prefill block of the packages at chunk C (one-hot update of the WHOLE cache inside the graph: it writes a new copy of the cache every dispatch): what verification would cost if it reused
           the prefill graphs as they are.
  lm       the lm_head for C rows: final hidden [1, C, E] -> logits [1, C, V] (the packages have C = 1 only; the prefill tail keeps the last row only)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m2w.frontends.hf_llm import arch  # noqa: E402
from m2w.frontends.hf_llm.builders import decoder as D  # noqa: E402
from m2w.ir import GraphBuilder, serialize  # noqa: E402


def build_lm_head_rows(dims: D.DecoderDims, opt: D.GraphOptions, rows: int, name: str):
    """lm_head of `rows` rows: hidden f16 [1,rows,E] -> logits f16 [1,rows,V]; the weights are external constants named as in the packages (lm_head_weight / lm_head_scale)."""
    b = GraphBuilder(name)
    c = D.Ctx(b, dims, opt)
    hidden = c.to_compute(c.declare("final_hidden_states", "float16", [1, rows, dims.hidden]))
    w = {wname: b.constant(dtype, shape, external=wname) for wname, dtype, shape in D.lm_head_weight_specs(dims, opt)}
    zero_point = w.get("lm_head_zero_point") or b.constant("int8", (dims.vocab, 1), fill=0, cache_key=("zp", "int8", dims.vocab))
    dequantized = c.to_compute(b.dequantize_linear(w["lm_head_weight"], w["lm_head_scale"], zero_point))
    logits = b.gemm(b.reshape(hidden, [rows, dims.hidden]), dequantized, b_transpose=True)
    b.output("logits", c.to_f16(b.reshape(logits, [1, rows, dims.vocab])))
    return b.build()


def build(package: Path, out: Path, lengths, verify_rows, prefill_rows, lm_rows, staging_rows: int, compute: str) -> dict:
    spec = arch.ModelSpec.from_dict(json.loads((package / "model.json").read_text()))
    plan = json.loads((package / "plan.json").read_text())
    base = D.GraphOptions(**{k: v for k, v in plan["profile"].items() if k in D.GraphOptions.__dataclass_fields__})
    base = D.with_options(base, kv_style="staged", compute_type=compute, staging_rows=staging_rows)
    dims = spec.decoder_dims()
    (out / "graphs").mkdir(parents=True, exist_ok=True)
    table = {"package": package.name, "layers": spec.num_layers, "kv_heads": spec.num_kv_heads, "head_dim": spec.head_dim, "heads": spec.num_heads, "hidden": spec.hidden,
             "vocab": dims.vocab, "compute": compute, "lengths": list(lengths), "verify": {}, "prefill": {}, "lm": {}}
    emit = lambda graph, file: (serialize.dump(graph, out / "graphs" / file), f"graphs/{file}")[1]  # noqa: E731
    for L in lengths:
        for C in verify_rows:
            rows = max(staging_rows, C)   # the staging buffer must hold a whole draft
            opt = D.with_options(base, staging_rows=rows, staged_verify=C > 1)
            graph = D.build_block_graph(dims, opt, seq=C, past_len=L - 1, name=f"verify_C{C}_L{L}")
            table["verify"][f"C{C}_L{L}"] = {"file": emit(graph, f"verify_C{C}_L{L}.json"), "C": C, "L": L, "staging_rows": rows}
        for C in prefill_rows:
            graph = D.build_block_graph(dims, base, seq=C, past_len=L - 1, name=f"prefill_C{C}_L{L}")
            table["prefill"][f"C{C}_L{L}"] = {"file": emit(graph, f"prefill_C{C}_L{L}.json"), "C": C, "L": L}
    for C in lm_rows:
        table["lm"][f"C{C}"] = {"file": emit(build_lm_head_rows(dims, base, C, f"lm_head_C{C}"), f"lm_head_C{C}.json"), "C": C}
    (out / "specverify.json").write_text(json.dumps(table, indent=1))
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("package")
    ap.add_argument("out")
    ap.add_argument("--lengths", type=int, nargs="+", default=[1024, 4096])
    ap.add_argument("--verify-rows", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--prefill-rows", type=int, nargs="+", default=[16, 32, 64, 128])
    ap.add_argument("--lm-rows", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--staging-rows", type=int, default=32)
    ap.add_argument("--compute", default="float32")
    args = ap.parse_args()
    t = build(Path(args.package), Path(args.out), args.lengths, args.verify_rows, args.prefill_rows, args.lm_rows, args.staging_rows, args.compute)
    print(f"{len(t['verify'])} verify, {len(t['prefill'])} prefill, {len(t['lm'])} lm_head graphs in {args.out}")
