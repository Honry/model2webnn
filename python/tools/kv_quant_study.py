"""Accuracy of an int8 KV cache on the CPU reference (m2w/reference/kv_quant.py): for each quantization variant the prefill logits and `steps` teacher-forced decode steps against the float16-KV reference of the
same package, next to the noise floor (the same prompt with another prefill chunk size). Usage:
    python tools/kv_quant_study.py <package> [--tokens 300] [--steps 20] [--chunk 64] [--floor-chunk 256] [--text file] [--out result.json] [--variants k:v ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m2w.frontends.hf_llm import arch  # noqa: E402
from m2w.reference.graph_runner import PackageRunner  # noqa: E402
from m2w.reference.kv_quant import KVQuant  # noqa: E402

DEFAULT_VARIANTS = ["tok:tok", "tok:none", "none:tok", "chan_first:tok", "chan_oracle:tok", "chan_blk:tok", "chan_first:chan_first", "head_first:tok", "head_oracle:head_oracle"]


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def run(package, spec, chunks, tokens, steps, force=None, hook=None):
    runner = PackageRunner.from_package(package, spec, chunk_sizes=chunks)
    runner.kv_hook = hook
    t = time.perf_counter()
    logits = [runner.prefill(tokens)]
    print(f"  prefill {time.perf_counter() - t:.0f}s", flush=True)
    out = []
    for i in range(steps):
        token = force[i] if force is not None else int(np.argmax(logits[-1]))
        out.append(token)
        logits.append(runner.step(token))
    return runner, out, logits


def compare(ref, got):
    cos = [cosine(a, b) for a, b in zip(ref, got)]
    mx = [float(np.abs(a - b).max()) for a, b in zip(ref, got)]
    agree = [int(np.argmax(a) == np.argmax(b)) for a, b in zip(ref, got)]
    return {"cos_min": min(cos), "cos_mean": float(np.mean(cos)), "cos_prefill": cos[0], "maxdiff_mean": float(np.mean(mx)), "maxdiff_max": max(mx), "argmax_agree": f"{sum(agree)}/{len(agree)}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("package")
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--chunk", type=int, nargs="+", default=[64])
    ap.add_argument("--floor-chunk", type=int, nargs="+", default=[256])
    ap.add_argument("--text", default=None, help="a text file to tokenize (the package tokenizer); default: random token ids")
    ap.add_argument("--block", type=int, default=0, help="rows per block of chan_blk (default: the first chunk size)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS)
    args = ap.parse_args()
    package = Path(args.package)
    spec = arch.ModelSpec.from_dict(json.loads((package / "model.json").read_text()))
    if args.text:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(package / "tokenizer" / "tokenizer.json"))
        tokens = tokenizer.encode(Path(args.text).read_text(encoding="utf-8")).ids[: args.tokens]
    else:
        tokens = [int(t) for t in np.random.default_rng(7).integers(3, min(spec.vocab, 250), args.tokens)]
    print(f"{package.name}: {len(tokens)} prompt tokens, {args.steps} teacher-forced steps, chunks {args.chunk}", flush=True)
    t0 = time.perf_counter()
    base, forced, ref = run(package, spec, args.chunk, tokens, args.steps)
    print(f"reference {time.perf_counter() - t0:.0f}s", flush=True)
    result = {"package": package.name, "prompt_tokens": len(tokens), "steps": args.steps, "chunks": args.chunk, "variants": {}}
    _, _, floor = run(package, spec, args.floor_chunk, tokens, args.steps, force=forced)
    result["variants"][f"floor c{args.floor_chunk} vs c{args.chunk}"] = compare(ref, floor)
    print("floor", result["variants"][f"floor c{args.floor_chunk} vs c{args.chunk}"], flush=True)
    # the oracle scales: an unquantized pass over the prompt (the reference run's caches hold the prompt rows; decode rows are beyond it)
    calib = KVQuant.calibrate(base, len(tokens))
    for name in args.variants:
        k_mode, v_mode = name.split(":")
        hook = KVQuant(k_mode, v_mode, calib=calib, block=args.block or args.chunk[0])
        t = time.perf_counter()
        _, _, got = run(package, spec, args.chunk, tokens, args.steps, force=forced, hook=hook)
        row = compare(ref, got)
        row["clamped_k"] = hook.stats["k"]["clamped"] / max(1, hook.stats["k"]["values"])
        row["clamped_v"] = hook.stats["v"]["clamped"] / max(1, hook.stats["v"]["values"])
        result["variants"][name] = row
        print(f"K={k_mode} V={v_mode} ({time.perf_counter() - t:.0f}s)", {k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
