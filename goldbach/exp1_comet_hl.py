"""Experiment 1: Exact Goldbach's Comet G(2n) vs Hardy-Littlewood conjecture up to 2,000,000."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import time
from pathlib import Path

from sieve_lib import (
    li2_table,
    pack_odd_bitmasks,
    primes_up_to,
    simple_sieve_odd,
    twin_prime_constant,
)

# Globals initialized before fork for zero-copy sharing across workers
_P = 0
_P_REV = 0
_L = 0
_ODD_ARR = bytearray()


def _worker_counts(chunk: tuple[int, int]) -> list[int]:
    n_start, n_end = chunk
    P = _P
    P_rev = _P_REV
    L = _L
    arr = _ODD_ARR
    out = []
    # For descending or ascending n, bit_count is C-speed.
    for n in range(n_start, n_end):
        ordered = (P & (P_rev >> (L - n))).bit_count()
        n_is_prime = arr[(n - 1) // 2] if (n & 1) else 0
        out.append((ordered + n_is_prime) >> 1)
    return out


def compute_singular_factors(max_n: int) -> list[float]:
    """Compute prod_{p | n, p > 2} (p - 1)/(p - 2) for all 1 <= n <= max_n."""
    factors = [1.0] * (max_n + 1)
    for p in primes_up_to(max_n):
        if p == 2:
            continue
        mult = (p - 1) / (p - 2)
        for m in range(p, max_n + 1, p):
            factors[m] *= mult
    return factors


def main() -> None:
    global _P, _P_REV, _L, _ODD_ARR
    t0 = time.perf_counter()
    max_even = 2_000_000
    max_n = max_even // 2  # 1,000,000

    arr = simple_sieve_odd(max_even)
    P, P_rev, L = pack_odd_bitmasks(arr)
    _P, _P_REV, _L, _ODD_ARR = P, P_rev, L, arr

    t_sieve = time.perf_counter()
    print(f"[Exp 1] Sieve & bitmask packed in {t_sieve - t0:.2f}s (L={L:,} odd slots)")

    n_workers = min(12, mp.cpu_count() or 1)
    chunk_size = 5000
    chunks = [(s, min(max_n + 1, s + chunk_size)) for s in range(3, max_n + 1, chunk_size)]

    ctx = mp.get_context("fork")
    all_counts = [0] * (max_n + 1)
    all_counts[2] = 1  # 4 = 2 + 2
    with ctx.Pool(processes=n_workers) as pool:
        for (s, e), res in zip(chunks, pool.map(_worker_counts, chunks)):
            all_counts[s:e] = res

    t_count = time.perf_counter()
    print(f"[Exp 1] Computed exact G(2n) for 2n in [4, {max_even:,}] in {t_count - t_sieve:.2f}s")

    # Verify Goldbach holds across full range
    min_g = min(all_counts[2:])
    assert min_g >= 1, f"Found counterexample with G={min_g}!"

    c2 = twin_prime_constant(200_000)
    sf = compute_singular_factors(max_n)
    li2 = li2_table(max_even, step=2)

    # 1. Interval statistics of G(2n) / G_HL(2n)
    intervals = [
        (1_000, 10_000),
        (10_000, 100_000),
        (100_000, 500_000),
        (500_000, 1_000_000),
        (1_000_000, 2_000_000),
    ]
    interval_stats = []
    for lo_e, hi_e in intervals:
        lo_n, hi_n = lo_e // 2, hi_e // 2
        sum_r_li2 = 0.0
        sum_r2_li2 = 0.0
        sum_r_asym = 0.0
        min_r_li2 = 1e9
        max_r_li2 = 0.0
        min_g_val = 10**18
        min_g_2n = -1
        max_g_val = -1
        max_g_2n = -1
        cnt = 0
        for n in range(lo_n, hi_n + 1):
            even_n = 2 * n
            g = all_counts[n]
            if g < min_g_val:
                min_g_val, min_g_2n = g, even_n
            if g > max_g_val:
                max_g_val, max_g_2n = g, even_n
            pred_li2 = c2 * sf[n] * li2[n]
            ln_e = math.log(even_n)
            pred_asym = c2 * sf[n] * (even_n / (ln_e * ln_e))
            r1 = g / pred_li2
            r2 = g / pred_asym
            sum_r_li2 += r1
            sum_r2_li2 += r1 * r1
            sum_r_asym += r2
            if r1 < min_r_li2:
                min_r_li2 = r1
            if r1 > max_r_li2:
                max_r_li2 = r1
            cnt += 1
        mean_r1 = sum_r_li2 / cnt
        std_r1 = math.sqrt(max(0.0, sum_r2_li2 / cnt - mean_r1 * mean_r1))
        interval_stats.append(
            {
                "range": [lo_e, hi_e],
                "count": cnt,
                "mean_ratio_li2": round(mean_r1, 6),
                "std_ratio_li2": round(std_r1, 6),
                "min_ratio_li2": round(min_r_li2, 6),
                "max_ratio_li2": round(max_r_li2, 6),
                "mean_ratio_asym": round(sum_r_asym / cnt, 6),
                "min_G": [min_g_2n, min_g_val],
                "max_G": [max_g_2n, max_g_val],
            }
        )

    # 2. Comet bands by gcd(n, 105) in [1,000,000, 2,000,000]
    band_groups: dict[int, list[float]] = {}
    band_raw: dict[int, list[int]] = {}
    for n in range(500_000, 1_000_001):
        g_cd = math.gcd(n, 105)
        even_n = 2 * n
        g = all_counts[n]
        base_li2 = c2 * li2[n]
        band_groups.setdefault(g_cd, []).append(g / base_li2)
        band_raw.setdefault(g_cd, []).append(g)

    band_stats = []
    # Theoretical factor from primes 3, 5, 7 alone (averaged over higher primes)
    for g_cd in sorted(band_groups.keys()):
        ratios = band_groups[g_cd]
        raws = band_raw[g_cd]
        theo = 1.0
        for p in (3, 5, 7):
            if g_cd % p == 0:
                theo *= (p - 1) / (p - 2)
        # Note: averaging over primes >= 11 multiplies by prod_{p>=11} (1 + 1/(p(p-2)))
        # Compute empirical average of sf[n] over this exact residue class
        emp_sf_mean = sum(
            sf[n] for n in range(500_000, 1_000_001) if math.gcd(n, 105) == g_cd
        ) / len(ratios)
        band_stats.append(
            {
                "gcd_n_105": g_cd,
                "count": len(ratios),
                "mean_G_over_base_Li2": round(sum(ratios) / len(ratios), 5),
                "mean_singular_factor": round(emp_sf_mean, 5),
                "prime357_factor": round(theo, 5),
                "min_G": min(raws),
                "max_G": max(raws),
            }
        )

    # 3. Record high and record low envelopes of G(2n)
    # Track lower envelope: minimum G(2n) for 2n >= X across checkpoints
    checkpoints = [100, 1_000, 10_000, 50_000, 100_000, 500_000, 1_000_000, 1_500_000]
    lower_envelope = []
    running_min = 10**18
    # Scan backwards from max_n down to 3 to get exact suffix min G(2n) >= X
    suffix_min = {}
    cp_set = {x // 2 for x in checkpoints}
    for n in range(max_n, 2, -1):
        if all_counts[n] < running_min:
            running_min = all_counts[n]
        if n in cp_set:
            suffix_min[n] = running_min
    for x in checkpoints:
        lower_envelope.append({"X": x, "min_G_for_2n_ge_X_up_to_2M": suffix_min[x // 2]})

    results = {
        "max_even_tested": max_even,
        "all_verified_goldbach": True,
        "c2_constant": c2,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "interval_stats": interval_stats,
        "comet_bands_1M_to_2M": band_stats,
        "lower_envelope": lower_envelope,
    }

    out_path = (Path(__file__).resolve().parent / "exp1_results.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"[Exp 1] Saved results to {out_path} in {results['elapsed_seconds']}s")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
