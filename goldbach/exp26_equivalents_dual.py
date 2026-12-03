"""Exp 26: Goldbach shifted-prime Erdos-Kac statistics, central vs endpoint gaps & Mobius parity ambiguity.

Demonstrates three structural obstacles in equivalent/dual Goldbach formulations:
  1. Erdos-Kac along {2n - p}: Omega(2n - p) concentrates around ln(ln(2n)) with std ~ sqrt(ln(ln(2n))),
     placing primes (Omega = 1) in the extreme left tail (~ O(1 / ln(2n))).
  2. Mobius / Liouville cancellation along 2n - p CANNOT isolate primes: mu(m) = -1 merges
     Omega=1 (primes) with squarefree Omega=3,5,...; empirically, squarefree Omega=3 outnumbers
     Omega=1 by ~1.5-2.5x!
  3. Central symmetric Goldbach gap min|n - p| vs endpoint minimal prime p_min(2n): compares
     both extremes up to 2n = 5,000,000.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import time
from typing import Dict, List, Tuple

from barrier_lib import build_extended_tables

_OMEGA = None
_SMALL_OMEGA = None
_MU = None
_PRIMES = None


def _shift_profile_worker(two_n: int) -> Dict[str, object]:
    omega = _OMEGA
    small_omega = _SMALL_OMEGA
    mu = _MU
    primes = _PRIMES

    hist_omega: Dict[int, int] = {}
    mu_sum = 0
    mu_neg1_omega1 = 0
    mu_neg1_omega3_plus = 0
    mu_pos1_omega2 = 0
    mu_pos1_omega4_plus = 0
    mu_zero_sqful = 0
    sum_om = 0
    sum_om2 = 0
    sum_small_om = 0
    total = 0

    for p in primes:
        if p <= 2:
            continue
        if p >= two_n - 1:
            break
        m = two_n - p
        om = omega[m]
        som = small_omega[m]
        mu_m = mu[m]

        total += 1
        hist_omega[om] = hist_omega.get(om, 0) + 1
        sum_om += om
        sum_om2 += om * om
        sum_small_om += som
        mu_sum += mu_m

        if mu_m == 0:
            mu_zero_sqful += 1
        elif mu_m == -1:
            if om == 1:
                mu_neg1_omega1 += 1
            else:
                mu_neg1_omega3_plus += 1
        else:
            if om == 2:
                mu_pos1_omega2 += 1
            else:
                mu_pos1_omega4_plus += 1

    mean_om = sum_om / total
    var_om = sum_om2 / total - mean_om * mean_om
    mean_som = sum_small_om / total

    return {
        "two_n": two_n,
        "gcd_210": math.gcd(two_n, 210),
        "total_odd_primes_lt_2n": total,
        "mean_Omega_2n_minus_p": round(mean_om, 5),
        "std_Omega_2n_minus_p": round(math.sqrt(max(0.0, var_om)), 5),
        "mean_omega_2n_minus_p": round(mean_som, 5),
        "ln_ln_2n": round(math.log(math.log(two_n)), 5),
        "omega_1_primes_pct": round(100.0 * mu_neg1_omega1 / total, 4),
        "omega_2_sqfree_pct": round(100.0 * mu_pos1_omega2 / total, 4),
        "omega_3plus_odd_sqfree_pct": round(100.0 * mu_neg1_omega3_plus / total, 4),
        "mu_sum_total": mu_sum,
        "mu_sum_over_sqrt_total": round(mu_sum / math.sqrt(total), 4),
        "ratio_sqfree_odd_ge3_to_primes": round(mu_neg1_omega3_plus / max(1, mu_neg1_omega1), 4),
    }


def _central_vs_endpoint_chunk(args: Tuple[int, int]) -> Dict[str, object]:
    lo, hi = args
    omega = _OMEGA
    primes = _PRIMES
    is_p = [1 if omega[i] == 1 else 0 for i in range(hi + 1)]

    max_pmin = 0
    max_pmin_at = 0
    max_central = 0
    max_central_at = 0
    sum_pmin = 0
    sum_central = 0
    count = 0

    import bisect
    for two_n in range(lo, hi + 1, 2):
        n = two_n // 2
        count += 1
        # Endpoint minimal prime
        pmin = 0
        for p in primes:
            if p > n:
                break
            if is_p[two_n - p]:
                pmin = p
                break
        sum_pmin += pmin
        if pmin > max_pmin:
            max_pmin = pmin
            max_pmin_at = two_n

        # Central minimal gap |n - p| such that p and 2n - p are prime
        idx = bisect.bisect_right(primes, n) - 1
        c_gap = n
        for j in range(idx, -1, -1):
            p = primes[j]
            if is_p[two_n - p]:
                c_gap = n - p
                break
        sum_central += c_gap
        if c_gap > max_central:
            max_central = c_gap
            max_central_at = two_n

    return {
        "count": count,
        "sum_pmin": sum_pmin,
        "sum_central": sum_central,
        "max_pmin": max_pmin,
        "max_pmin_at": max_pmin_at,
        "max_central": max_central,
        "max_central_at": max_central_at,
    }


def main() -> None:
    global _OMEGA, _SMALL_OMEGA, _MU, _PRIMES
    t0 = time.time()
    max_n = 5_000_000
    print(f"[Exp 26] Building extended tables up to {max_n:,}...", flush=True)
    _, _OMEGA, _SMALL_OMEGA, _MU, _, _PRIMES = build_extended_tables(max_n)

    # Part A: Shifted-prime Erdos-Kac & Mobius decomposition across targets up to 5M
    targets = [50_000, 50_010, 200_000, 200_010, 1_000_000, 1_000_002, 4_999_998, 5_000_000]
    print(f"[Exp 26] Part A: Erdos-Kac & Mobius decomposition across {len(targets)} targets...", flush=True)
    with mp.Pool(processes=min(12, len(targets))) as pool:
        part_a = pool.map(_shift_profile_worker, targets)
    for row in part_a:
        print(
            f"  2n={row['two_n']:,} (gcd210={row['gcd_210']:3d}): "
            f"mean_Om={row['mean_Omega_2n_minus_p']:.3f} (lnln={row['ln_ln_2n']:.3f}), "
            f"Om1={row['omega_1_primes_pct']:.2f}%, Om3+_sqf={row['omega_3plus_odd_sqfree_pct']:.2f}% "
            f"({row['ratio_sqfree_odd_ge3_to_primes']:.2f}x Om1!), mu_sum/sqrt={row['mu_sum_over_sqrt_total']:+.3f}",
            flush=True,
        )

    # Part B: Central vs endpoint minimal Goldbach gap on [10, 2,000,000] across 12 cores
    scan_max = 2_000_000
    print(f"[Exp 26] Part B: Central vs endpoint minimal Goldbach gaps on [10, {scan_max:,}]...", flush=True)
    # Chunk into 12 ranges
    chunks = []
    step = (scan_max // 2) // 12 * 2
    cur = 10
    for i in range(12):
        hi = scan_max if i == 11 else min(scan_max, cur + step - 2)
        chunks.append((cur, hi))
        cur = hi + 2
    with mp.Pool(processes=12) as pool:
        c_rows = pool.map(_central_vs_endpoint_chunk, chunks)

    tot_cnt = sum(r["count"] for r in c_rows)
    mean_pmin = sum(r["sum_pmin"] for r in c_rows) / tot_cnt
    mean_central = sum(r["sum_central"] for r in c_rows) / tot_cnt
    best_pmin = max(c_rows, key=lambda r: r["max_pmin"])
    best_central = max(c_rows, key=lambda r: r["max_central"])

    part_b = {
        "range": [10, scan_max],
        "count": tot_cnt,
        "mean_endpoint_pmin": round(mean_pmin, 4),
        "mean_central_gap": round(mean_central, 4),
        "max_endpoint_pmin": best_pmin["max_pmin"],
        "max_endpoint_pmin_at": best_pmin["max_pmin_at"],
        "max_central_gap": best_central["max_central"],
        "max_central_gap_at": best_central["max_central_at"],
    }
    print(
        f"  Mean endpoint p_min={part_b['mean_endpoint_pmin']:.3f} (max={part_b['max_endpoint_pmin']} at {part_b['max_endpoint_pmin_at']:,}) vs "
        f"mean central |n-p|={part_b['mean_central_gap']:.3f} (max={part_b['max_central_gap']} at {part_b['max_central_gap_at']:,})",
        flush=True,
    )

    out = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "part_a_erdos_kac_mobius": part_a,
        "part_b_central_vs_endpoint": part_b,
    }
    with open(str(__import__("pathlib").Path(__file__).resolve().parent / "exp26_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Exp 26] Saved exp26_results.json in {out['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
