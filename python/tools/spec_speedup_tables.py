"""Speed-up tables of speculative decoding (docs/superpowers/specs/2026-12-01-speculative-decoding-design.md): speed-up = E[T] / (K d + r + rho), E[T] = (1 - alpha^(K+1)) / (1 - alpha), and the break-even alpha.
    python tools/spec_speedup_tables.py [--rho 0.03] [--draft-costs 0 0.15 0.3] [--ks 3 4 7 15] [--r 1.2 1.5 2 3 4] [--alpha 0.5 0.6 0.7 0.8 0.9]
d = 0: prompt lookup (no draft model). r = cost of the verify pass of K + 1 rows in decode steps. All costs in units of one plain decode step."""
import argparse


def tokens(alpha: float, k: int) -> float:
    return k + 1 if alpha >= 1 else (1 - alpha ** (k + 1)) / (1 - alpha)


def speedup(alpha: float, k: int, r: float, d: float, rho: float) -> float:
    return tokens(alpha, k) / (k * d + r + rho)


def break_even(k: int, r: float, d: float, rho: float):
    if speedup(0.999, k, r, d, rho) < 1:
        return None
    lo, hi = 0.0, 0.999
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if speedup(mid, k, r, d, rho) >= 1 else (mid, hi)
    return hi


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rho", type=float, default=0.03)
    ap.add_argument("--draft-costs", type=float, nargs="+", default=[0, 0.15, 0.3])
    ap.add_argument("--ks", type=int, nargs="+", default=[3, 4, 7, 15])
    ap.add_argument("--r", type=float, nargs="+", default=[1.2, 1.5, 2, 3, 4])
    ap.add_argument("--alpha", type=float, nargs="+", default=[0.5, 0.6, 0.7, 0.8, 0.9])
    a = ap.parse_args()
    for d in a.draft_costs:
        for k in a.ks:
            print(f"{'prompt lookup' if d == 0 else f'draft model d={d:g}'}, K={k} (C={k + 1} rows), rho={a.rho:g}\n  r / alpha " + " ".join(f"{x:5.1f}" for x in a.alpha) + "  | break-even alpha")
            for r in a.r:
                be = break_even(k, r, d, a.rho)
                print(f"  {r:7.1f}   " + " ".join(f"{speedup(x, k, r, d, a.rho):5.2f}" for x in a.alpha) + f"  | {'none' if be is None else f'{be:.2f}'}")
            print()
