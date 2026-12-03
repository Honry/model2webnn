"""Graph files for the speculative-decoding cost micro-benchmark of Qwen3.5-4B (bench/raw/specverifyqwen35.html): what does a VERIFY pass of C rows cost against a decode step, and is the Gated DeltaNet
state of a pass repeatable with fewer rows?
    python tools/spec_verify_bench_graphs_qwen35.py [<package> [<out dir>]] [--lengths 1024 4096] [--verify-rows 4 8 16] [--lm-rows 1 4 8 16] [--staging-rows 64] [--compute float32]
                                                    [--blocks-per-graph 4] [--no-groups] [--cores unrolled chunk]
`package` (default python/_out/qwen35-4b-vl-pkg) is only read for model.json (the dims, the layer kinds) and plan.json (the profile, blocks_per_graph of the decode chain): no weights are needed, the page binds
random ones. `out` defaults to bench/packages/specverify-bench-qwen35 (git-ignored: generated graphs are not committed).
Writes <out>/graphs/*.json and <out>/specverify-qwen35.json (the manifest the page reads: graph names, input / output names, shapes, dtypes, the layer mix, the block groups, the dispatch counts, the memory
numbers). Per cache length L (P = L - 1 cache rows) and row count C (1 = the decode graphs of the packages). The graphs of the linear (Gated DeltaNet) layers do not depend on L (they have no cache):
  block/linear_attention/C<C>/<core>    BLOCK whose attention half is a Gated DeltaNet layer (23 of the 31 blocks). C = 1: the decode block (core "decode"). C > 1: the VERIFY block: the C rows go through the
                                        recurrence in one dispatch, conv_state / recurrent_state in and out; the controls valid_mask [1,1,C,1] and conv_select [1,3,C+3,1] make the pass repeatable with fewer valid rows.
                                        Cores of the recurrence: "unrolled" = C decode steps in the graph (M = 1 matmuls like the decode block), "chunk" = the prefill core on one sub-chunk of 16 rows (padded in the graph)
  block/full_attention/C<C>/L<L>        BLOCK whose attention half is a full attention layer (8 of 31): C > 1: the STAGED VERIFY block (main cache read-only, C rows into the staging buffer, causal mask inside)
  head/C<C>/<core>                      HEAD = attention half of layer 0 (a linear layer): the same controls
  adv/C<C>/<core>                       EXPERIMENT, option (c): the new states of a linear layer ONLY (no feed-forward half, no output projection): the cost of a re-run for the side effect on the states alone
  tail/C<C>                             TAIL = feed-forward half of the last layer + final norm; C > 1: all rows (build_tail_graph(all_rows=True))
  lm/C<C>                               lm_head of C rows: [1,C,hidden] -> [1,C,vocab], the table in lm_head_parts row blocks (external constants lm_head_weight_<i> / lm_head_scale_<i>)
  group/<kinds>/C<C>/L<L>[/<core>]      the same blocks in GROUPS of `blocks_per_graph` (the decode chain of the package: 4); one graph per distinct sequence of kinds (l = linear, f = full attention)"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m2w.frontends.hf_llm import arch  # noqa: E402
from m2w.frontends.hf_llm.builders import decoder as D  # noqa: E402
from m2w.frontends.hf_llm.builders import qwen35 as Q  # noqa: E402
from m2w.ir import serialize  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PACKAGE = REPO / "python" / "_out" / "qwen35-4b-vl-pkg"
DEFAULT_OUT = REPO / "bench" / "packages" / "specverify-bench-qwen35"


def describe(graph) -> dict:
    d = graph.to_dict()
    return {"inputs": [{"name": i["name"], "shape": i["shape"], "dtype": i["dataType"], "role": i["role"]} for i in d["inputs"]],
            "outputs": [{"name": o["name"], "shape": o["shape"], "dtype": o["dataType"]} for o in d["outputs"]],
            "nodes": len(d["nodes"]), "externals": sorted(c["external"] for c in d["constants"] if c.get("external"))}


def build(package: Path, out: Path, lengths, verify_rows, lm_rows, staging_rows: int, compute: str, blocks_per_graph: "int | None" = None, groups: bool = True, cores=("unrolled", "chunk")) -> dict:
    spec = arch.ModelSpec.from_dict(json.loads((package / "model.json").read_text()))
    if spec.builder != "qwen35":
        raise SystemExit(f"{package}: not a Qwen3.5 package (builder {spec.builder})")
    plan = json.loads((package / "plan.json").read_text())
    base = D.GraphOptions(**{k: v for k, v in plan["profile"].items() if k in D.GraphOptions.__dataclass_fields__})
    base = D.with_options(base, kv_style="staged", compute_type=compute, staging_rows=staging_rows)
    if blocks_per_graph is None:
        blocks_per_graph = int((plan.get("recommended") or {}).get("blocks_per_graph", 4))
    rows_all = sorted(set([1, *verify_rows]))
    if max(rows_all) > staging_rows:
        raise SystemExit(f"the staging buffer ({staging_rows} rows) must hold a whole draft ({max(rows_all)} rows)")
    (out / "graphs").mkdir(parents=True, exist_ok=True)
    n = spec.num_layers
    d = spec.decoder_dims("full_attention")
    ld = Q.linear_dims(spec)
    kinds = [spec.layer_kind(i) for i in range(n)]
    mix = Counter(kinds[1:])   # BLOCK j = feed-forward half of layer j + attention half of layer j + 1 (j = 0 .. N - 2): the kind of layer j + 1
    schedule = [{"first": first, "blocks": count, "key": Q.block_group_key(Q.block_group_kinds(spec, first, count)), "kinds": Q.block_group_kinds(spec, first, count)} for first, count in Q.block_group_schedule(spec, blocks_per_graph)]
    full_layers, linear_layers = kinds.count("full_attention"), kinds.count("linear_attention")
    kv_row = 2 * d.num_kv_heads * d.head_dim * 2   # K + V of one row of one full attention layer, bytes
    state_layer = (Q.CONV_TAPS - 1) * ld["conv_width"] * 2 + ld["v_heads"] * ld["k_dim"] * ld["v_dim"] * 2
    table = {"format": "m2w-specverify-qwen35", "package": package.name, "layers": n, "hidden": spec.hidden, "vocab": spec.vocab_padded, "compute": compute, "staging_rows": staging_rows,
             "lengths": list(lengths), "rows": rows_all, "cores": list(cores), "lm_head_parts": Q.lm_head_parts(spec, base), "sub_chunk": Q.SUB_CHUNK, "verify_solver": Q.PREFILL_SOLVER,
             "mix": {"head": kinds[0], "blocks": {k: mix.get(k, 0) for k in Q.KINDS}, "tail": 1, "lm_head": 1}, "groups": schedule,
             "dispatches": {"verify_single": 1 + (n - 1) + 1 + 1, "decode_single": 1 + (n - 1) + 1 + 1, "decode_grouped": 1 + len(schedule) + 1 + 1, "verify_grouped": 1 + len(schedule) + 1 + 1,
                            "blocks_per_graph": blocks_per_graph, "rerun_linear_only": linear_layers},
             "memory": {"full_attention_layers": full_layers, "linear_attention_layers": linear_layers, "kv_row_bytes_per_layer": kv_row, "staging_bytes_all_full_layers": full_layers * staging_rows * kv_row,
                        "main_cache_bytes_all_full_layers": {str(L): full_layers * (L - 1) * kv_row for L in lengths}, "linear_state_bytes_per_layer": state_layer, "linear_state_bytes_all_layers": linear_layers * state_layer,
                        "conv_state_shape": [1, Q.CONV_TAPS - 1, ld["conv_width"]], "recurrent_state_shape": [1, ld["v_heads"], ld["k_dim"], ld["v_dim"]]},
             "graphs": {}}
    emit = lambda graph, file: (serialize.dump(graph, out / "graphs" / file), f"graphs/{file}")[1]  # noqa: E731

    def add(key: str, graph, file: str, **meta):
        table["graphs"][key] = {"file": emit(graph, file), **meta, **describe(graph)}

    def options(C: int, core: str = "unrolled") -> D.GraphOptions:
        return D.with_options(base, staged_verify=C > 1, verify_linear=core)

    def cores_of(C: int):   # C = 1 is the decode graph: one graph, no core
        return ["decode"] if C == 1 else list(cores)

    for C in rows_all:
        for core in cores_of(C):
            o = options(C, core if core != "decode" else "unrolled")
            add(f"block/linear_attention/C{C}/{core}", Q.build_block_graph(spec, o, "linear_attention", seq=C, past_len=0, name=f"block_linear_C{C}_{core}"), f"block_linear_C{C}_{core}.json", role="block", kind="linear_attention", C=C, core=core)
            add(f"head/C{C}/{core}", Q.build_head_graph(spec, o, seq=C, past_len=0, name=f"head_C{C}_{core}"), f"head_C{C}_{core}.json", role="head", kind=kinds[0], C=C, core=core)
            if C > 1:
                add(f"adv/C{C}/{core}", Q.build_state_advance_graph(spec, o, seq=C, name=f"state_advance_C{C}_{core}"), f"state_advance_C{C}_{core}.json", role="adv", kind="linear_attention", C=C, core=core)
    for L in lengths:
        past = L - 1
        for C in rows_all:
            add(f"block/full_attention/C{C}/L{L}", Q.build_block_graph(spec, options(C), "full_attention", seq=C, past_len=past, name=f"block_full_C{C}_L{L}"), f"block_full_C{C}_L{L}.json", role="block", kind="full_attention", C=C, L=L)
            if groups:
                for entry in {e["key"]: e for e in schedule}.values():
                    for core in cores_of(C):
                        o = options(C, core if core != "decode" else "unrolled")
                        suffix = "" if core == "decode" else f"/{core}"
                        add(f"group/{entry['key']}/C{C}/L{L}{suffix}", Q.build_block_group_graph(spec, o, entry["kinds"], seq=C, past_len=past, name=f"group_{entry['key']}_C{C}_L{L}_{core}"),
                            f"group_{entry['key']}_C{C}_L{L}_{core}.json", role="group", kind=entry["key"], blocks=entry["blocks"], C=C, L=L, core=core)
    for C in rows_all:
        add(f"tail/C{C}", Q.build_tail_graph(spec, base, seq=C, all_rows=C > 1, name=f"tail_C{C}"), f"tail_C{C}.json", role="tail", C=C)
    for C in sorted(set([1, *lm_rows])):
        add(f"lm/C{C}", Q.build_lm_head_graph(spec, base, rows=C, name=f"lm_head_C{C}"), f"lm_head_C{C}.json", role="lm", C=C)
    (out / "specverify-qwen35.json").write_text(json.dumps(table, indent=1), encoding="utf-8", newline="\n")
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("package", nargs="?", default=str(DEFAULT_PACKAGE))
    ap.add_argument("out", nargs="?", default=str(DEFAULT_OUT))
    ap.add_argument("--lengths", type=int, nargs="+", default=[1024, 4096])
    ap.add_argument("--verify-rows", type=int, nargs="+", default=[4, 8, 16], help="the verify block / head / tail row counts (C = 1, the decode graphs, is always written)")
    ap.add_argument("--lm-rows", type=int, nargs="+", default=[1, 4, 8, 16])
    ap.add_argument("--staging-rows", type=int, default=64)
    ap.add_argument("--compute", default="float32", choices=["float32", "float16"])
    ap.add_argument("--blocks-per-graph", type=int, default=None, help="block group size of the decode chain (default: plan.recommended = 4)")
    ap.add_argument("--no-groups", action="store_true", help="do not write the block groups")
    ap.add_argument("--cores", nargs="+", default=["unrolled", "chunk"], choices=["unrolled", "chunk"], help="the recurrence cores of the linear verify blocks")
    args = ap.parse_args()
    t = build(Path(args.package), Path(args.out), args.lengths, args.verify_rows, args.lm_rows, args.staging_rows, args.compute, args.blocks_per_graph, not args.no_groups, args.cores)
    g = t["graphs"]
    count = lambda role: sum(1 for v in g.values() if v["role"] == role)  # noqa: E731
    print(f"{len(g)} graphs in {args.out} ({count('block')} blocks, {count('group')} groups, {count('head')} heads, {count('adv')} state-advance, {count('tail')} tails, {count('lm')} lm_heads; lm_head parts {t['lm_head_parts']}); "
          f"mix {t['mix']['blocks']}, dispatches {t['dispatches']}")
