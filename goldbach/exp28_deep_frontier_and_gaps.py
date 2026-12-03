"""Exp 28: Multi-hour 12-core Goldbach frontier verification & 200M-scale Comet extreme check.

Part A (200M-Scale Exact Goldbach Comet & Cramér Variance Check):
  Uses 12-core arbitrary-precision bitmask intersections on [99.9M, 100M] and [199.95M, 200M]
  to verify convergence of min(G(2n) / G_HL(2n)) -> 1.000 and sub-Poisson Z-score scaling.

Part B (Multi-Hour Segmented Frontier Verification beyond 3e8 up to 1e11 / 3.5h budget):
  Continues exhaustive verification of Goldbach's conjecture across all even integers
  in batches of 500,000,000 (saving exp28_checkpoint.json after every batch), recording:
    - All global p_min(2n) records and p_min(2n) / (ln 2n)^2 bounds,
    - Divisibility bias of extremal record holders (gcd(2n, 210)),
    - Distribution histogram of p_min(2n) across billions of even integers.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import time
from typing import Dict, List, Tuple

from exp23_cramer_extreme_values import _li2_approx, _singular_factor
from sieve_lib import (
    goldbach_count_bitmask,
    odd_primes_range,
    pack_odd_bitmasks,
    primes_up_to,
    simple_sieve_odd,
    twin_prime_constant,
)

# Globals for forked workers
_P = 0
_P_REV = 0
_L = 0
_C2 = 0.0
_BASE_PRIMES: List[int] = []
_SMALL_ODD_PRIMES: List[int] = []
_P_MAX_PAD = 100_000


def _comet_worker(args: Tuple[int, int]) -> Dict[str, object]:
    n_lo, n_hi = args
    P = _P
    P_rev = _P_REV
    L = _L
    c2 = _C2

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
    sum_z = 0.0
    sum_z2 = 0.0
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

    return {
        "cnt": cnt,
        "min_g": min_g,
        "max_g": max_g,
        "min_ratio": min_ratio,
        "min_ratio_at": min_ratio_at,
        "max_ratio": max_ratio,
        "max_ratio_at": max_ratio_at,
        "sum_ratio": sum_ratio,
        "sum_z": sum_z,
        "sum_z2": sum_z2,
    }


def run_part_a_comet_200m() -> List[Dict[str, object]]:
    global _P, _P_REV, _L, _C2
    t0 = time.time()
    max_two_n = 200_000_000
    print(f"[Exp 28 Part A] Sieving odd primes up to {max_two_n:,} for 200M-scale bitmask Comet...", flush=True)
    arr = simple_sieve_odd(max_two_n)
    _P, _P_REV, _L = pack_odd_bitmasks(arr)
    del arr
    _C2 = twin_prime_constant(200_000)
    print(f"[Exp 28 Part A] Bitmask packed (L={_L:,}) in {time.time() - t0:.2f}s", flush=True)

    windows = [
        (49_990_000, 50_000_000),   # 2n in [99.98M, 100M]
        (99_990_000, 100_000_000),  # 2n in [199.98M, 200M]
    ]
    ctx = mp.get_context("fork")
    rows = []
    for n_lo, n_hi in windows:
        wt0 = time.time()
        span = n_hi - n_lo + 1
        step = max(1, span // 12)
        chunks = []
        cur = n_lo
        for i in range(12):
            hi = n_hi if i == 11 else min(n_hi, cur + step - 1)
            if cur <= hi:
                chunks.append((cur, hi))
            cur = hi + 1

        with ctx.Pool(processes=min(12, len(chunks))) as pool:
            parts = pool.map(_comet_worker, chunks)

        tot = sum(p["cnt"] for p in parts)
        mean_r = sum(p["sum_ratio"] for p in parts) / tot
        mean_z = sum(p["sum_z"] for p in parts) / tot
        var_z = max(0.0, sum(p["sum_z2"] for p in parts) / tot - mean_z * mean_z)
        b_min = min(parts, key=lambda p: p["min_ratio"])
        b_max = max(parts, key=lambda p: p["max_ratio"])
        row = {
            "two_n_range": [2 * n_lo, 2 * n_hi],
            "count": tot,
            "elapsed_s": round(time.time() - wt0, 2),
            "min_G": min(p["min_g"] for p in parts),
            "max_G": max(p["max_g"] for p in parts),
            "mean_G_over_HL": round(mean_r, 6),
            "min_G_over_HL": round(b_min["min_ratio"], 6),
            "min_ratio_at": b_min["min_ratio_at"],
            "max_G_over_HL": round(b_max["max_ratio"], 6),
            "max_ratio_at": b_max["max_ratio_at"],
            "std_Z_score": round(math.sqrt(var_z), 4),
        }
        rows.append(row)
        print(
            f"  [200M Comet] 2n in [{2*n_lo:,}, {2*n_hi:,}] ({row['elapsed_s']}s): "
            f"min_G={row['min_G']:,}, mean_G/HL={row['mean_G_over_HL']:.5f}, "
            f"min_G/HL={row['min_G_over_HL']:.5f}, std_Z={row['std_Z_score']:.3f}",
            flush=True,
        )

    # Free large bitmask integers before Part B
    _P = 0
    _P_REV = 0
    _L = 0
    return rows


def _frontier_segment_worker(seg_range: Tuple[int, int]) -> Dict[str, object]:
    seg_lo, seg_hi = seg_range
    sieve_lo = max(3, seg_lo - _P_MAX_PAD)
    sieve_lo_odd = sieve_lo if (sieve_lo & 1) else sieve_lo + 1
    arr = odd_primes_range(sieve_lo_odd, seg_hi, _BASE_PRIMES)

    small_primes = _SMALL_ODD_PRIMES
    count_even = 0
    sum_pmin = 0
    local_max_p = 0
    local_records: List[Tuple[int, int]] = []
    hist_bins = [0] * 8  # <=3, <=10, <=30, <=100, <=300, <=1000, <=3000, >3000

    start_even = seg_lo if seg_lo >= 6 else 6
    if seg_lo <= 4 <= seg_hi:
        count_even += 1
        sum_pmin += 2
        local_max_p = 2
        local_records.append((4, 2))
        hist_bins[0] += 1

    base_off = sieve_lo_odd
    for even_n in range(start_even, seg_hi + 1, 2):
        half_n = even_n >> 1
        found_p = 0
        for p in small_primes:
            if p > half_n:
                break
            q = even_n - p
            if q >= base_off and arr[(q - base_off) >> 1]:
                found_p = p
                break
        if found_p == 0:
            raise RuntimeError(f"p_min exceeded {_P_MAX_PAD} or counterexample at {even_n}")

        count_even += 1
        sum_pmin += found_p
        if found_p > local_max_p:
            local_max_p = found_p
            local_records.append((even_n, found_p))

        if found_p <= 3:
            hist_bins[0] += 1
        elif found_p <= 10:
            hist_bins[1] += 1
        elif found_p <= 30:
            hist_bins[2] += 1
        elif found_p <= 100:
            hist_bins[3] += 1
        elif found_p <= 300:
            hist_bins[4] += 1
        elif found_p <= 1000:
            hist_bins[5] += 1
        elif found_p <= 3000:
            hist_bins[6] += 1
        else:
            hist_bins[7] += 1

    return {
        "count_even": count_even,
        "sum_pmin": sum_pmin,
        "local_records": local_records,
        "hist_bins": hist_bins,
    }


def run_part_b_frontier(
    comet_rows: List[Dict[str, object]],
    max_even_cap: int = 40_000_000_000,
    max_runtime_seconds: float = 12_600.0,
) -> Dict[str, object]:
    global _BASE_PRIMES, _SMALL_ODD_PRIMES
    t0 = time.time()
    print(
        f"[Exp 28 Part B] Initializing segmented frontier up to {max_even_cap:,} "
        f"(budget {max_runtime_seconds/3600:.2f}h)...",
        flush=True,
    )
    _BASE_PRIMES = [p for p in primes_up_to(math.isqrt(max_even_cap) + 1) if p > 2]
    _SMALL_ODD_PRIMES = [p for p in primes_up_to(_P_MAX_PAD) if p > 2]

    batch_size = 500_000_000  # 500M range = 250M even numbers per checkpoint batch
    seg_size = 1_000_000

    total_even = 0
    total_sum_pmin = 0
    total_hist = [0] * 8
    global_records: List[Dict[str, object]] = []
    global_max_p = 0
    max_ratio_ln2 = 0.0
    max_ratio_at = 0
    batches_completed = []

    ctx = mp.get_context("fork")
    labels = ["<=3", "4..10", "11..30", "31..100", "101..300", "301..1000", "1001..3000", ">3000"]

    cur_lo = 4
    while cur_lo <= max_even_cap:
        elapsed_so_far = time.time() - t0
        if cur_lo > 4 and elapsed_so_far >= max_runtime_seconds:
            print(
                f"[Exp 28 Part B] Reached time budget ({elapsed_so_far:.1f}s); stopping cleanly at {cur_lo-2:,}.",
                flush=True,
            )
            break

        bt0 = time.time()
        batch_hi = min(max_even_cap, cur_lo + batch_size - (4 if cur_lo == 4 else 2))
        # Ensure batch_hi is aligned nicely (e.g. 500M, 1B, 1.5B...)
        if cur_lo == 4:
            batch_hi = min(max_even_cap, batch_size)
        else:
            batch_hi = min(max_even_cap, cur_lo + batch_size - 2)

        segments = [(s, min(batch_hi, s + seg_size - 2)) for s in range(cur_lo, batch_hi + 1, seg_size)]
        with ctx.Pool(processes=12) as pool:
            for res in pool.map(_frontier_segment_worker, segments):
                total_even += res["count_even"]
                total_sum_pmin += res["sum_pmin"]
                for i in range(8):
                    total_hist[i] += res["hist_bins"][i]
                for even_n, p_min in res["local_records"]:
                    ln2n = math.log(even_n)
                    ratio = p_min / (ln2n * ln2n)
                    if ratio > max_ratio_ln2:
                        max_ratio_ln2 = ratio
                        max_ratio_at = even_n
                    if p_min > global_max_p:
                        global_max_p = p_min
                        global_records.append(
                            {
                                "2n": even_n,
                                "p_min": p_min,
                                "q": even_n - p_min,
                                "ratio_p_over_ln2": round(ratio, 4),
                                "mod_30": even_n % 30,
                                "gcd_210": math.gcd(even_n, 210),
                            }
                        )

        b_elapsed = time.time() - bt0
        batches_completed.append(
            {"lo": cur_lo, "hi": batch_hi, "batch_seconds": round(b_elapsed, 2), "max_p_so_far": global_max_p}
        )
        print(
            f"  [Frontier] Verified [4, {batch_hi:,}] ({total_even:,} evens) | "
            f"batch={b_elapsed:.1f}s | total={time.time()-t0:.1f}s | "
            f"max_p_min={global_max_p} (at {global_records[-1]['2n']:,})",
            flush=True,
        )

        # Save live checkpoint
        checkpoint = {
            "part_a_comet_200m": comet_rows,
            "part_b_frontier": {
                "max_even_verified": batch_hi,
                "total_even_verified": total_even,
                "mean_pmin": round(total_sum_pmin / total_even, 5),
                "global_max_pmin": global_max_p,
                "max_ratio_p_over_ln2": round(max_ratio_ln2, 4),
                "max_ratio_at": max_ratio_at,
                "records": global_records,
                "histogram": {
                    lbl: {"count": c, "pct": round(100.0 * c / total_even, 5)}
                    for lbl, c in zip(labels, total_hist)
                },
                "batches": batches_completed,
                "elapsed_seconds": round(time.time() - t0, 2),
            },
        }
        with open(str(__import__("pathlib").Path(__file__).resolve().parent / "exp28_results.json"), "w", encoding="utf-8") as f:
            json.dump(checkpoint, f, indent=2)

        cur_lo = batch_hi + 2

    return checkpoint


def main() -> None:
    t0 = time.time()
    comet_rows = run_part_a_comet_200m()
    # Run frontier up to 100B or 4.5 hours (16,200s) wall-clock, checkpointing every 500M
    res = run_part_b_frontier(
        comet_rows=comet_rows,
        max_even_cap=100_000_000_000,
        max_runtime_seconds=16_200.0,
    )
    print(f"[Exp 28] Complete in {time.time() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
