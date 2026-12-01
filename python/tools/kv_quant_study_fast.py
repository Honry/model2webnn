"""Accuracy of an int8 KV cache on a REAL package, fast: one float32 numpy forward over `prompt + teacher-forced continuation` (the real next tokens of a text) per quantization variant, all variants
layer by layer with the weights of a layer dequantized once. Equivalent to prefill + teacher-forced decode steps because the quantization of a row only depends on earlier rows (causal): a prompt chunk
attends its own rows exactly and the rows of earlier chunks as the int8 cache holds them, a decode row attends the cache plus its own row exactly. The quantizer is m2w/reference/kv_quant.py (the same
code as the PackageRunner hook, which tests/test_kv_quant.py compares this tool with).
    python tools/kv_quant_study_fast.py <package> --text file --tokens 300 --steps 20 --chunk 64 [--variants k:v ...] [--out result.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m2w.frontends.hf_llm import arch, rope as rope_lib  # noqa: E402
from m2w.reference import protocol  # noqa: E402
from m2w.reference.kv_quant import KVQuant  # noqa: E402
from m2w.reference.package_reader import PackageReader  # noqa: E402
from m2w.reference.transformer_ref import ReferenceModel, rms_norm, rotate_half  # noqa: E402

DEFAULT_VARIANTS = ["tok:tok", "tok:none", "none:tok", "chan_first:tok", "chan_oracle:tok", "chan_blk:tok", "chan_first:chan_first", "head_first:tok", "head_first:head_first", "head_oracle:head_oracle"]


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def rows_of_plan(n: int, plan: list):
    """(begin, valid) of the prompt chunks: the last chunk is left-padded, so every chunk but the last is full"""
    out, start = [], 0
    for C in plan:
        valid = min(C, n - start)
        out.append((start, valid))
        start += valid
    return out


def forward(model: ReferenceModel, tokens, n: int, plan: list, variants: dict, capture=None):
    """logits [steps + 1, vocab] of every variant: rows n-1 .. T-1. variants: name -> None (exact float32) | "f16" (rows rounded to float16) | KVQuant"""
    s = model.spec
    T = len(tokens)
    group = s.num_heads // s.num_kv_heads
    embed = model.read(s.tensors["embed"])
    x = {name: embed[np.asarray(tokens)].astype(np.float32) for name in variants}
    chunks = rows_of_plan(n, plan) + [(n + j, 1) for j in range(T - n)]
    for layer in range(s.num_layers):
        w = model._layer(layer)
        ltype = s.layer_types[layer]
        inv, factor = model._inv[ltype]
        cos, sin = rope_lib.cos_sin(np.arange(T), inv, factor)
        for name, hook in variants.items():
            nrm = rms_norm(x[name], w["input_layernorm"], s.eps)
            q = (nrm @ w["q_proj"].T).reshape(T, s.num_heads, s.head_dim)
            k = (nrm @ w["k_proj"].T).reshape(T, s.num_kv_heads, s.head_dim)
            v = (nrm @ w["v_proj"].T).reshape(T, s.num_kv_heads, s.head_dim)
            if s.qk_norm:
                q, k = rms_norm(q, w["q_norm"], s.eps), rms_norm(k, w["k_norm"], s.eps)
            q = q * cos[:, None] + rotate_half(q) * sin[:, None]
            k = k * cos[:, None] + rotate_half(k) * sin[:, None]
            if capture is not None and name == capture["name"]:   # the oracle scales: amax over the prompt rows [kvHeads, hd]
                capture["amax"][(layer, "k")] = np.abs(k[:n]).max(axis=0)
                capture["amax"][(layer, "v")] = np.abs(v[:n]).max(axis=0)
            # the rows as the cache holds them
            if hook is None:
                kq, vq = k, v
            elif hook == "f16":
                kq, vq = k.astype(np.float16).astype(np.float32), v.astype(np.float16).astype(np.float32)
            else:
                kq, vq = np.empty_like(k), np.empty_like(v)
                for begin, valid in chunks:
                    hook.prompt_end = min(begin + valid, n) if begin < n else n
                    for kind, src, dst in (("k", k, kq), ("v", v, vq)):
                        rows = src[begin:begin + valid].astype(np.float16).transpose(1, 0, 2)[None]   # [1, kvHeads, rows, hd]
                        dst[begin:begin + valid] = hook._quantize(layer, kind, rows, begin, begin == 0)[0].transpose(1, 0, 2).astype(np.float32)
            out = np.zeros((T, s.num_heads, s.head_dim), np.float32)
            for begin, valid in chunks:
                end = begin + valid
                lo = 0 if ltype != "sliding_attention" else max(0, begin - s.sliding_window + 1)
                keys = np.concatenate([kq[lo:begin], k[begin:end]]) if begin > lo else k[begin:end]
                values = np.concatenate([vq[lo:begin], v[begin:end]]) if begin > lo else v[begin:end]
                qi, ki = np.arange(begin, end)[:, None], np.arange(lo, end)[None, :]
                visible = ki <= qi
                if ltype == "sliding_attention":
                    visible &= (qi - ki) < s.sliding_window
                mask = np.where(visible, 0.0, -1e30).astype(np.float32)
                for h in range(s.num_heads):
                    kv = h // group
                    sc = (q[begin:end, h] / np.sqrt(s.head_dim)) @ keys[:, kv].T + mask
                    p = np.exp(sc - sc.max(-1, keepdims=True))
                    out[begin:end, h] = (p / p.sum(-1, keepdims=True)) @ values[:, kv]
            x[name] = x[name] + out.reshape(T, -1) @ w["o_proj"].T
            nrm = rms_norm(x[name], w["post_attention_layernorm"], s.eps)
            gate, up = nrm @ w["gate_proj"].T, nrm @ w["up_proj"].T
            x[name] = x[name] + ((gate / (1.0 + np.exp(-gate))) * up) @ w["down_proj"].T
        if layer % 6 == 5:
            print(f"  layer {layer + 1}/{s.num_layers}", flush=True)
    final = model.read(s.tensors["final_norm"])
    return {name: rms_norm(x[name][n - 1:], final, s.eps) @ embed.T for name in variants}


def compare(ref, got):
    cos = [cosine(a, b) for a, b in zip(ref, got)]
    mx = [float(np.abs(a - b).max()) for a, b in zip(ref, got)]
    agree = [int(np.argmax(a) == np.argmax(b)) for a, b in zip(ref, got)]
    return {"cos_min": min(cos), "cos_mean": float(np.mean(cos)), "cos_prefill": cos[0], "maxdiff_mean": float(np.mean(mx)), "maxdiff_max": max(mx), "argmax_agree": f"{sum(agree)}/{len(agree)}"}


def logprob(logits, targets):
    z = logits - logits.max(-1, keepdims=True)
    lp = z - np.log(np.exp(z).sum(-1, keepdims=True))
    return float(np.mean([lp[i, t] for i, t in enumerate(targets)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("package")
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--chunk", type=int, nargs="+", default=[64])
    ap.add_argument("--text", default=None)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=None)
    ap.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS)
    args = ap.parse_args()
    package = Path(args.package)
    spec = arch.ModelSpec.from_dict(json.loads((package / "model.json").read_text()))
    need = args.tokens + args.steps
    if args.text:
        from tokenizers import Tokenizer

        tokens = Tokenizer.from_file(str(package / "tokenizer" / "tokenizer.json")).encode(Path(args.text).read_text(encoding="utf-8")).ids[:need]
    else:
        tokens = [int(t) for t in np.random.default_rng(args.seed).integers(3, min(spec.vocab, 250), need)]
    n = len(tokens) - args.steps
    plan = protocol.plan_prefill(args.chunk, n)
    print(f"{package.name}: {n} prompt tokens in chunks {plan}, {args.steps} teacher-forced decode rows (the real next tokens)", flush=True)
    model = ReferenceModel(spec, PackageReader(spec, package / "weights").read)
    t0 = time.perf_counter()
    capture = {"name": "f16", "amax": {}}   # pass 1: the exact / float16 runs; the float16 run also gives the oracle scales
    base = forward(model, tokens, n, plan, {"exact": None, "f16": "f16"}, capture=capture)
    print(f"base passes {time.perf_counter() - t0:.0f}s", flush=True)
    ref = base["f16"]
    nxt = [tokens[n + i] for i in range(args.steps)]   # rows n-1 .. T-2 predict tokens[n] .. tokens[T-1]
    result = {"package": package.name, "prompt_tokens": n, "steps": args.steps, "plan": plan, "variants": {}}
    floor = compare(ref, base["exact"])
    floor["logprob_delta"] = logprob(base["exact"][:-1], nxt) - logprob(ref[:-1], nxt)
    result["variants"]["floor: f32 KV vs f16 KV"] = floor
    print("floor", floor, flush=True)
    hooks = {}
    for name in args.variants:
        k_mode, v_mode = name.split(":")
        hooks[name] = KVQuant(k_mode, v_mode, calib=capture["amax"], block=plan[0])
    t0 = time.perf_counter()
    got = forward(model, tokens, n, plan, hooks)
    print(f"variant pass {time.perf_counter() - t0:.0f}s", flush=True)
    for name, logits in got.items():
        row = compare(ref, logits)
        row["clamped_k"] = hooks[name].stats["k"]["clamped"] / max(1, hooks[name].stats["k"]["values"])
        row["clamped_v"] = hooks[name].stats["v"]["clamped"] / max(1, hooks[name].stats["v"]["values"])
        row["logprob_delta"] = logprob(logits[:-1], nxt) - logprob(ref[:-1], nxt)   # mean log-probability of the true next token vs the f16 KV run (negative = worse)
        result["variants"][name] = row
        print(name, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
