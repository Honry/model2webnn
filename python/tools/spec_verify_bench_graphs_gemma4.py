"""Graph files for the speculative-decoding cost micro-benchmark of Gemma 4 E4B (bench/raw/specverifygemma.html): what does a VERIFY pass of C rows cost against a decode step?
    python tools/spec_verify_bench_graphs_gemma4.py [<package> [<out dir>]] [--lengths 1024 4096] [--verify-rows 4 8] [--lm-rows 1 4 8] [--staging-rows 64] [--compute float32] [--blocks-per-graph 3]
`package` (default python/_out/gemma4-e4b-pkg) is only read for model.json (the dims, the layer kinds, kv_producer) and plan.json (blocks_per_graph of the decode chain): no weights are needed, the page
binds random ones. `out` defaults to bench/packages/specverify-bench-gemma4 (git-ignored: generated graphs are not committed).
Writes <out>/graphs/*.json and <out>/specverify-gemma4.json (the manifest the page reads: graph names, input / output names, shapes, dtypes, the layer mix, the dispatch counts). Per cache length L
(P = L - 1 cache rows, a full cache for every layer; the sliding window is only a mask) and per row count C (1 = the decode graph of the packages):
  block/<kind>/C<C>/L<L>   one BLOCK graph (feed-forward half of a layer + attention half of the next one) of each of the 4 kinds sliding / full x own / shared K / V. C = 1: the staged DECODE block.
                           C > 1: the STAGED VERIFY block (GraphOptions.staged_verify): main cache read-only, the C rows go into the staging buffer, the attention reads concat(main cache, staging
                           buffer) with a causal mask inside the staging rows ([1,1,C,P+R]); a layer that shares K / V reads the producer's cache AND its staging buffer after the producer's update
  head/C<C>/L<L>           HEAD = attention half of layer 0 + the per-layer-input prologue (hidden_states + ple_token of C rows)
  tail/C<C>                TAIL = feed-forward half of the last layer + final norm; C > 1: all rows (build_tail_graph(all_rows=True))
  lm/C<C>                  lm_head of C rows: [1,C,hidden] -> [1,C,vocab] with the logit softcap, the table in lm_head_parts row blocks (external constants lm_head_weight_<i> / lm_head_scale_<i>)"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m2w.frontends.hf_llm import arch  # noqa: E402
from m2w.frontends.hf_llm.builders import decoder as D  # noqa: E402
from m2w.frontends.hf_llm.builders import gemma4 as G  # noqa: E402
from m2w.ir import serialize  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PACKAGE = REPO / "python" / "_out" / "gemma4-e4b-pkg"
DEFAULT_OUT = REPO / "bench" / "packages" / "specverify-bench-gemma4"


def describe(graph) -> dict:
    d = graph.to_dict()
    return {"inputs": [{"name": i["name"], "shape": i["shape"], "dtype": i["dataType"], "role": i["role"]} for i in d["inputs"]],
            "outputs": [{"name": o["name"], "shape": o["shape"], "dtype": o["dataType"]} for o in d["outputs"]],
            "nodes": len(d["nodes"]), "externals": sorted(c["external"] for c in d["constants"] if c.get("external"))}


def build(package: Path, out: Path, lengths, verify_rows, lm_rows, staging_rows: int, compute: str, blocks_per_graph: "int | None" = None) -> dict:
    spec = arch.ModelSpec.from_dict(json.loads((package / "model.json").read_text()))
    if spec.builder != "gemma4":
        raise SystemExit(f"{package}: not a Gemma 4 package (builder {spec.builder})")
    plan = json.loads((package / "plan.json").read_text())
    base = D.GraphOptions(**{k: v for k, v in plan["profile"].items() if k in D.GraphOptions.__dataclass_fields__})
    base = D.with_options(base, kv_style="staged", compute_type=compute, staging_rows=staging_rows)
    if blocks_per_graph is None:
        blocks_per_graph = int((plan.get("recommended") or {}).get("blocks_per_graph", 3))
    rows_all = sorted(set([1, *verify_rows]))
    if max(rows_all) > staging_rows:
        raise SystemExit(f"the staging buffer ({staging_rows} rows) must hold a whole draft ({max(rows_all)} rows)")
    (out / "graphs").mkdir(parents=True, exist_ok=True)
    n = spec.num_layers
    kinds = {k: {"layer_type": G.kind_type(k), "shared": G.kind_shared(k), **{f: getattr(spec.decoder_dims(G.kind_type(k)), f) for f in ("head_dim", "num_heads", "num_kv_heads")}} for k in G.KINDS}
    mix = Counter(spec.layer_kind(i) for i in range(1, n))   # BLOCK j = feed-forward half of layer j + attention half of layer j + 1 (j = 0 .. N - 2): the kind of layer j + 1
    decode_groups = -(-(n - 1) // blocks_per_graph)
    table = {"format": "m2w-specverify-gemma4", "package": package.name, "layers": n, "hidden": spec.hidden, "ple_dim": spec.ple_dim, "vocab": spec.vocab_padded, "compute": compute,
             "staging_rows": staging_rows, "lengths": list(lengths), "rows": rows_all, "window": spec.sliding_window, "lm_head_parts": G.lm_head_parts(spec, base),
             "kinds": kinds, "mix": {"head": spec.layer_kind(0), "blocks": {k: mix.get(k, 0) for k in G.KINDS}, "tail": 1, "lm_head": 1},
             "dispatches": {"verify": 1 + (n - 1) + 1 + 1, "decode_single_blocks": 1 + (n - 1) + 1 + 1, "decode_grouped": 1 + decode_groups + 1 + 1, "blocks_per_graph": blocks_per_graph},
             "graphs": {}}
    emit = lambda graph, file: (serialize.dump(graph, out / "graphs" / file), f"graphs/{file}")[1]  # noqa: E731

    def add(key: str, graph, file: str, **meta):
        table["graphs"][key] = {"file": emit(graph, file), **meta, **describe(graph)}

    def options(C: int) -> D.GraphOptions:
        return D.with_options(base, staged_verify=C > 1)

    for L in lengths:
        past = L - 1
        for C in rows_all:
            for kind in G.KINDS:
                add(f"block/{kind}/C{C}/L{L}", G.build_block_graph(spec, options(C), kind, seq=C, past_len=past, name=f"block_{kind}_C{C}_L{L}"), f"block_{kind}_C{C}_L{L}.json", role="block", kind=kind, C=C, L=L)
            add(f"head/C{C}/L{L}", G.build_head_graph(spec, options(C), seq=C, past_len=past, name=f"head_C{C}_L{L}"), f"head_C{C}_L{L}.json", role="head", kind=spec.layer_kind(0), C=C, L=L)
    for C in rows_all:
        add(f"tail/C{C}", G.build_tail_graph(spec, base, seq=C, all_rows=C > 1, name=f"tail_C{C}"), f"tail_C{C}.json", role="tail", C=C)
    for C in sorted(set([1, *lm_rows])):
        add(f"lm/C{C}", G.build_lm_head_graph(spec, base, rows=C, name=f"lm_head_C{C}"), f"lm_head_C{C}.json", role="lm", C=C)
    (out / "specverify-gemma4.json").write_text(json.dumps(table, indent=1), encoding="utf-8", newline="\n")
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("package", nargs="?", default=str(DEFAULT_PACKAGE))
    ap.add_argument("out", nargs="?", default=str(DEFAULT_OUT))
    ap.add_argument("--lengths", type=int, nargs="+", default=[1024, 4096])
    ap.add_argument("--verify-rows", type=int, nargs="+", default=[4, 8], help="the verify block / head / tail row counts (C = 1, the decode graphs, is always written)")
    ap.add_argument("--lm-rows", type=int, nargs="+", default=[1, 4, 8])
    ap.add_argument("--staging-rows", type=int, default=64)
    ap.add_argument("--compute", default="float32", choices=["float32", "float16"])
    ap.add_argument("--blocks-per-graph", type=int, default=None, help="block group size of the decode chain, for the dispatch count only (default: plan.recommended)")
    args = ap.parse_args()
    t = build(Path(args.package), Path(args.out), args.lengths, args.verify_rows, args.lm_rows, args.staging_rows, args.compute, args.blocks_per_graph)
    g = t["graphs"]
    print(f"{len(g)} graphs in {args.out} ({sum(1 for v in g.values() if v['role'] == 'block')} blocks, {sum(1 for v in g.values() if v['role'] == 'head')} heads, {sum(1 for v in g.values() if v['role'] == 'tail')} tails, "
          f"{sum(1 for v in g.values() if v['role'] == 'lm')} lm_heads; lm_head parts {t['lm_head_parts']}); mix {t['mix']['blocks']}, dispatches {t['dispatches']}")
