"""Exp 23: High-scale Goldbach Comet tails, Cramér Poisson failure & Montgomery-Vaughan variance.

Extends exact bitmask Goldbach counting to windows at 2n ~ 2M, 5M, 10M, 20M, and 50M
to measure:
  1. Convergence of min(G(2n) / G_HL(2n)) toward 1.000 (the zero-counterexample safety margin).
  2. Normalized Z-score distribution (G(2n) - G_HL(2n)) / sqrt(G_HL(2n)):
     tests whether Goldbach fluctuations are sub-Poisson or super-Poisson due to
     higher-order singular series / prime-pair correlations.
  3. Why Cramér heuristics yield exp(-G_HL) ~ 0 failure probability yet cannot close
     zero-probability gaps rigorously.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import time
from typing import Dict, List, Tuple

from sieve_lib import goldbach_count_bitmask, pack_odd_bitmasks, simple_sieve_odd, twin_prime_constant

_P = None
_P_REV = None
_L = None
_C2 = None
_SPF_SMALL = None


def _singular_factor(n: int) -> float:
    # Factor odd part of n using trial division / small primes
    m = n
    while (m & 1) == 0:
        m >>= 1
    f = 1.0
    d = 3
    while d * d <= m:
        if m % d == 0:
            f *= (d - 1) / (d - 2)
            while m % d == 0:
                m //= d
        d += 2
    if m > 1:
        f *= (m - 1) / (m - 2)
    return f


def _li2_approx(x: int) -> float:
    # Accurate Simpson integration via substitution t = exp(u): int_{ln 2}^{ln x} (e^u / u^2) du
    if x <= 2:
        return 0.0
    steps = 400
    a = math.log(2.0)
    b = math.log(float(x))
    h = (b - a) / steps
    acc = 0.0
    for i in range(steps):
        u0 = a + i * h
        u1 = u0 + h
        um = 0.5 * (u0 + u1)
        f0 = math.exp(u0) / (u0 * u0)
        fm = math.exp(um) / (um * um)
        f1 = math.exp(u1) / (u1 * u1)
        acc += (h / 6.0) * (f0 + 4.0 * fm + f1)
    return acc


def _window_worker(args: Tuple[int, int]) -> Dict[str, object]:
    n_lo, n_hi = args
    P = _P
    P_rev = _P_REV
    L = _L
    c2 = _C2

    # Reference Li_2 at midpoint; adjust linearly across narrow window [n_lo, n_hi]
    n_mid = (n_lo + n_hi) // 2
    li2_mid = _li2_approx(2 * n_mid)
    inv_ln2_mid = 1.0 / (math.log(2 * n_mid) ** 2)

    min_ratio = 1e9
    min_ratio_at = 0
    max_ratio = 0.0
    max_ratio_at = 0
    min_g = 10**18
    max_g = 0
    sum_ratio = 0.0
    sum_ratio2 = 0.0
    sum_z = 0.0
    sum_z2 = 0.0
    min_z = 1e9
    max_z = -1e9
    cnt = 0

    for n in range(n_lo, n_hi + 1):
        two_n = 2 * n
        g = goldbach_count_bitmask(n, P, P_rev, L)
        li2 = li2_mid + (two_n - 2 * n_mid) * inv_ln2_mid
        g_hl = c2 * _singular_factor(n) * li2
        ratio = g / g_hl
        z = (g - g_hl) / math.sqrt(g_hl)

        cnt += 1
        sum_ratio += ratio
        sum_ratio2 += ratio * ratio
        sum_z += z
        sum_z2 += z * z
        if g < min_g:
            min_g = g
        if g > max_g:
            max_g = g
        if ratio < min_ratio:
            min_ratio = ratio
            min_ratio_at = two_n
        if ratio > max_ratio:
            max_ratio = ratio
            max_ratio_at = two_n
        if z < min_z:
            min_z = z
        if z > max_z:
            max_z = z

    return {
        "cnt": cnt,
        "min_g": min_g,
        "max_g": max_g,
        "min_ratio": min_ratio,
        "min_ratio_at": min_ratio_at,
        "max_ratio": max_ratio,
        "max_ratio_at": max_ratio_at,
        "sum_ratio": sum_ratio,
        "sum_ratio2": sum_ratio2,
        "sum_z": sum_z,
        "sum_z2": sum_z2,
        "min_z": min_z,
        "max_z": max_z,
    }


def main() -> None:
    global _P, _P_REV, _L, _C2
    t0 = time.time()
    max_two_n = 40_000_000
    max_n = max_two_n // 2
    print(f"[Exp 23] Sieving odd primes up to {max_two_n:,}...", flush=True)
    arr = simple_sieve_odd(max_two_n)
    _P, _P_REV, _L = pack_odd_bitmasks(arr)
    del arr
    _C2 = twin_prime_constant(200_000)
    print(f"[Exp 23] Bitmask ready (L={_L:,}, C2={_C2:.8f}) in {time.time()-t0:.2f}s", flush=True)

    windows = [
        (1_000_000, 1_020_000),      # 2n in [2M, 2.04M]
        (2_500_000, 2_520_000),      # 2n in [5M, 5.04M]
        (5_000_000, 5_020_000),      # 2n in [10M, 10.04M]
        (10_000_000, 10_020_000),    # 2n in [20M, 20.04M]
        (19_980_000, 20_000_000),    # 2n in [39.96M, 40M]
    ]

    results = []
    for n_lo, n_hi in windows:
        wt0 = time.time()
        span = n_hi - n_lo + 1
        step = max(1, span // 12)
        chunks: List[Tuple[int, int]] = []
        cur = n_lo
        for i in range(12):
            hi = n_hi if i == 11 else min(n_hi, cur + step - 1)
            if cur <= hi:
                chunks.append((cur, hi))
            cur = hi + 1

        with mp.Pool(processes=min(12, len(chunks))) as pool:
            parts = pool.map(_window_worker, chunks)

        tot = sum(p["cnt"] for p in parts)
        mean_r = sum(p["sum_ratio"] for p in parts) / tot
        var_r = max(0.0, sum(p["sum_ratio2"] for p in parts) / tot - mean_r * mean_r)
        mean_z = sum(p["sum_z"] for p in parts) / tot
        var_z = max(0.0, sum(p["sum_z2"] for p in parts) / tot - mean_z * mean_z)
        best_min = min(parts, key=lambda p: p["min_ratio"])
        best_max = max(parts, key=lambda p: p["max_ratio"])
        min_g = min(p["min_g"] for p in parts)
        max_g = max(p["max_g"] for p in parts)
        min_z = min(p["min_z"] for p in parts)
        max_z = max(p["max_z"] for p in parts)

        row = {
            "two_n_range": [2 * n_lo, 2 * n_hi],
            "count": tot,
            "elapsed_s": round(time.time() - wt0, 2),
            "min_G": min_g,
            "max_G": max_g,
            "mean_G_over_HL": round(mean_r, 6),
            "std_G_over_HL": round(math.sqrt(var_r), 6),
            "min_G_over_HL": round(best_min["min_ratio"], 6),
            "min_ratio_at": best_min["min_ratio_at"],
            "max_G_over_HL": round(best_max["max_ratio"], 6),
            "max_ratio_at": best_max["max_ratio_at"],
            "mean_Z_score": round(mean_z, 4),
            "std_Z_score": round(math.sqrt(var_z), 4),
            "min_Z_score": round(min_z, 4),
            "max_Z_score": round(max_z, 4),
            "cramer_poisson_exp_neg_minG": 0.0 if min_g > 700 else math.exp(-min_g),
        }
        results.append(row)
        print(
            f"  2n in [{2*n_lo:,}, {2*n_hi:,}] ({row['elapsed_s']}s): min_G={min_g:,}, "
            f"mean_G/HL={row['mean_G_over_HL']:.5f}, min_G/HL={row['min_G_over_HL']:.5f}, "
            f"std_Z={row['std_Z_score']:.3f}, min_Z={min_z:+.2f}",
            flush=True,
        )

    out = {"elapsed_seconds": round(time.time() - t0, 2), "windows": results}
    with open(str(__import__("pathlib").Path(__file__).resolve().parent / "exp23_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Exp 23] Saved exp23_results.json in {out['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
