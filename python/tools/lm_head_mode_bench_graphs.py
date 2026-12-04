"""Graph files for the lm_head table-as-input spike (bench/raw/lmheadmode.html): does the output table work as a graph INPUT (one set of device tensors bound to the 1-row decode lm_head AND the 8-row verify lm_head)
instead of two constant copies baked into the two graphs?
    python tools/lm_head_mode_bench_graphs.py [<package> ...] [--out DIR] [--rows 1 8] [--compute float32|float16] [--no-tiny] [--tensor-limit BYTES]
`package`: any number of package directories (default: the four real packages python/_out/qwen3-4b-pkg-i8, aion-2.3b-i8, gemma4-e4b-pkg, qwen35-4b-vl-pkg that exist, plus the tiny golden packages
tests/golden/tiny-package, tiny-gemma4-package, tiny-qwen35-package as a smoke test unless --no-tiny). Only model.json (vocab, hidden, builder, softcap) and plan.json (lm_head_format, the compute type of the default variant) are
read, plus the package's own decode lm_head graph file to PROVE that the generated 1-row constant graph is that graph byte for byte (the same split into parts, the same external names): no weights are needed, the page
generates deterministic ones in memory. `out` defaults to bench/packages/lmhead-mode-bench (git-ignored: generated graphs are not committed).
Writes <out>/graphs/<model>/lm_head_C<rows>_<mode>.json for rows in --rows (1 and 8) and mode in constant / input, and <out>/lmheadmode.json (the manifest the page reads): per model the dims, the table
(parts, bytes, the tensors with name / kind / dtype / shape / first row), and per graph the inputs / outputs (names, shapes, dtypes), the external constants, and `table_inputs` (the inputs that are table parts: the page
binds the same tensors to every graph that has them).
  constant  the table is external constants baked into the graph (the shipped decode lm_head and the verify lm_head of the packages today)
  input     the same table blocks (same names, same split) are graph inputs: builders' weight_mode='input'"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m2w.frontends.hf_llm import arch  # noqa: E402
from m2w.frontends.hf_llm.builders import decoder as D  # noqa: E402
from m2w.frontends.hf_llm.builders import gemma4 as G  # noqa: E402
from m2w.ir import serialize  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "bench" / "packages" / "lmhead-mode-bench"
REAL = ["qwen3-4b-pkg-i8", "aion-2.3b-i8", "gemma4-e4b-pkg", "qwen35-4b-vl-pkg"]
TINY = ["tiny-package", "tiny-gemma4-package", "tiny-qwen35-package"]
DEFAULT_TENSOR_LIMIT = G.WEBNN_TENSOR_LIMIT
BYTES = {"int8": 1, "uint8": 1, "float16": 2, "float32": 4}


def describe(graph) -> dict:
    d = graph.to_dict()
    return {"inputs": [{"name": i["name"], "shape": i["shape"], "dtype": i["dataType"], "role": i["role"]} for i in d["inputs"]],
            "outputs": [{"name": o["name"], "shape": o["shape"], "dtype": o["dataType"]} for o in d["outputs"]],
            "nodes": len(d["nodes"]), "externals": sorted(c["external"] for c in d["constants"] if c.get("external")),
            "table_inputs": [i["name"] for i in d["inputs"] if i["role"] == "weight"]}


def options(package: Path, compute: "str | None") -> "tuple[D.GraphOptions, dict]":
    """The options of the decode lm_head of the package's default variant (the lm_head format of the profile, the compute type of the variant)."""
    plan = json.loads((package / "plan.json").read_text(encoding="utf-8"))
    variant = next(v for v in plan["variants"] if v["id"] == plan["default_variant"])
    base = D.GraphOptions(**{k: v for k, v in plan["profile"].items() if k in D.GraphOptions.__dataclass_fields__})
    return D.with_options(base, kv_style=variant["kv_style"], compute_type=compute or variant["compute_type"], staging_rows=variant.get("staging_rows", base.staging_rows)), plan


def table_tensors(graph) -> list:
    """The table tensors of the input-mode graph: name, kind (weight / scale / zero_point), dtype, shape, part and the first row of the table in it."""
    out = []
    for name, s in graph.inputs.items():
        if s.role != "weight":
            continue
        kind = "weight" if "weight" in name else "scale" if "scale" in name else "zero_point"
        part = int(name.rsplit("_", 1)[1]) if name.rsplit("_", 1)[1].isdigit() else 0
        out.append({"name": name, "kind": kind, "dtype": s.dtype, "shape": list(s.shape), "part": part, "row_start": part * s.shape[0], "bytes": int(BYTES[s.dtype] * s.shape[0] * s.shape[1])})
    return out


def build_model(package: Path, out: Path, rows_list, compute: "str | None") -> dict:
    spec = arch.ModelSpec.from_dict(json.loads((package / "model.json").read_text(encoding="utf-8")))
    opt, plan = options(package, compute)
    multi = spec.builder in ("gemma4", "qwen35")   # the builders with the row-block split (lm_head_parts) and the softcap
    mod, arg = (G, spec) if multi else (D, spec.decoder_dims())
    gdir = out / "graphs" / package.name
    gdir.mkdir(parents=True, exist_ok=True)
    graphs, tensors = {}, None
    for rows in rows_list:
        for mode in ("constant", "input"):
            name = f"lm_head_C{rows}_{mode}"
            graph = mod.build_lm_head_graph(arg, opt, rows=rows, weight_mode=mode, name=name)
            serialize.dump(graph, gdir / f"{name}.json")
            entry = {"file": f"graphs/{package.name}/{name}.json", "rows": rows, "mode": mode, **describe(graph)}
            if mode == "input":
                found = table_tensors(graph)
                tensors = found if tensors is None else tensors
                assert tensors == found, "the 1-row and the C-row input graphs must have the same table inputs"
            graphs[f"C{rows}/{mode}"] = entry
    # the table of the constant form = the table of the input form (same names, shapes, dtypes), and for rows = 1 the shipped decode lm_head of the package
    for key, entry in graphs.items():
        if entry["mode"] == "constant":
            assert sorted(entry["externals"]) == sorted(t["name"] for t in tensors), f"{package.name} {key}: the externals of the constant graph differ from the table inputs"
    shipped = package / plan["graphs"][plan["default_variant"]]["lm_head"]
    matches = None
    if shipped.exists() and 1 in rows_list and G.WEBNN_TENSOR_LIMIT == DEFAULT_TENSOR_LIMIT:
        matches = shipped.read_text(encoding="utf-8") == serialize.dumps(mod.build_lm_head_graph(arg, opt, rows=1, name="lm_head"))
        if not matches:
            raise SystemExit(f"{package.name}: the generated 1-row constant lm_head differs from the package's own decode lm_head ({shipped}); the options do not match the package")
    parts = G.lm_head_parts(spec, opt) if multi else 1
    table_bytes = sum(t["bytes"] for t in tensors)
    return {"package": package.name, "builder": spec.builder, "hidden": spec.hidden, "vocab": spec.vocab_padded, "real_vocab": spec.vocab, "compute": opt.compute_type,
            "lm_head_format": opt.lm_head_format if not multi else "int8-sym", "softcap": float(getattr(spec, "logit_softcap", 0) or 0) if multi else 0.0, "parts": parts,
            "block_rows": spec.vocab_padded // parts, "rows": list(rows_list), "matches_package_decode_lm_head": matches,
            "table": {"bytes": table_bytes, "mib": round(table_bytes / 2 ** 20, 1), "tensors": tensors}, "graphs": graphs}


def build(packages, out: Path, rows_list, compute: "str | None") -> dict:
    manifest = {"format": "m2w-lmhead-mode", "version": 1, "rows": list(rows_list), "models": {}}
    for package in packages:
        manifest["models"][package.name] = build_model(package, out, rows_list, compute)
    out.mkdir(parents=True, exist_ok=True)
    (out / "lmheadmode.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8", newline="\n")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("packages", nargs="*", help="package directories (default: the real packages that exist in python/_out + the tiny golden packages)")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 8])
    ap.add_argument("--compute", default=None, choices=["float32", "float16"], help="compute type of the graphs (default: that of the package's default variant)")
    ap.add_argument("--tensor-limit", type=int, default=None, help="tests only: force the row-block split of gemma4 / qwen35 lm_heads as if the WebNN tensor limit were this many bytes (the graphs then differ from the package's own)")
    ap.add_argument("--no-tiny", action="store_true", help="leave the tiny golden packages (the smoke models) out of the default list")
    args = ap.parse_args()
    if args.packages:
        packages = [Path(p) for p in args.packages]
    else:
        packages = [REPO / "python" / "_out" / n for n in REAL if (REPO / "python" / "_out" / n / "model.json").exists()]
        packages += [] if args.no_tiny else [REPO / "tests" / "golden" / n for n in TINY]
    if 1 not in args.rows:
        raise SystemExit("--rows must contain 1 (the decode lm_head)")
    if args.tensor_limit:
        G.WEBNN_TENSOR_LIMIT = args.tensor_limit
    m = build(packages, Path(args.out), sorted(set(args.rows)), args.compute)
    for name, e in m["models"].items():
        print(f"{name}: {e['builder']} hidden {e['hidden']} vocab {e['vocab']} ({e['lm_head_format']}, compute {e['compute']}) {e['parts']} part(s) of {e['block_rows']} rows, table {e['table']['mib']} MiB, "
              f"{len(e['graphs'])} graphs, decode lm_head identical to the package's: {e['matches_package_decode_lm_head']}")
    print(f"manifest {Path(args.out) / 'lmheadmode.json'}")
