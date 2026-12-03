"""Experiment 2: Segmented parallel verification of Goldbach's conjecture and p_min(2n) records up to N."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import time
from pathlib import Path

from sieve_lib import odd_primes_range, primes_up_to

_BASE_PRIMES: list[int] = []
_SMALL_ODD_PRIMES: list[int] = []
_P_MAX_PAD = 30_000


def _process_segment(seg_range: tuple[int, int]) -> dict:
    """Verify all even 2n in [seg_lo, seg_hi] and collect local stats + candidate records."""
    seg_lo, seg_hi = seg_range
    # Need odd primes in [max(3, seg_lo - _P_MAX_PAD), seg_hi]
    sieve_lo = max(3, seg_lo - _P_MAX_PAD)
    sieve_lo_odd = sieve_lo if (sieve_lo & 1) else sieve_lo + 1
    arr = odd_primes_range(sieve_lo_odd, seg_hi, _BASE_PRIMES)

    small_primes = _SMALL_ODD_PRIMES
    count_even = 0
    sum_pmin = 0
    local_max_p = 0
    # Candidate records within this segment: (2n, p_min) whenever p_min strictly beats segment max
    local_records: list[tuple[int, int]] = []
    hist_bins = [0] * 12  # [<=10, <=50, <=100, <=200, <=500, <=1000, <=2000, >2000] etc.
    # Let's use explicit power-of-2 / clean thresholds:
    # 0: <=3, 1: <=10, 2: <=30, 3: <=100, 4: <=300, 5: <=1000, 6: <=3000, 7: >3000

    # Handle seg_lo <= 4 separately if needed
    start_even = seg_lo if seg_lo >= 6 else 6
    if seg_lo <= 4 <= seg_hi:
        count_even += 1
        sum_pmin += 2
        local_max_p = 2
        local_records.append((4, 2))
        hist_bins[0] += 1

    # Offset formula: odd number x >= sieve_lo_odd is at index (x - sieve_lo_odd) >> 1
    base_off = sieve_lo_odd
    for even_n in range(start_even, seg_hi + 1, 2):
        half_n = even_n >> 1
        found_p = 0
        for p in small_primes:
            if p > half_n:
                break
            q = even_n - p
            if q >= base_off:
                if arr[(q - base_off) >> 1]:
                    found_p = p
                    break
            else:
                # Only happens for very small even_n near start; fall back to trial division
                # or since seg_lo=6, sieve_lo=3, base_off=3, q = even_n - p >= half_n >= 3!
                pass

        if found_p == 0:
            raise RuntimeError(f"p_min exceeded P_MAX_PAD={_P_MAX_PAD} or counterexample at {even_n}")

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
        "hist_bins": hist_bins[:8],
    }


def main() -> None:
    global _BASE_PRIMES, _SMALL_ODD_PRIMES
    t0 = time.perf_counter()
    max_even = 300_000_000  # 150,000,000 even numbers [4, 300,000,000]

    _BASE_PRIMES = [p for p in primes_up_to(math.isqrt(max_even) + 1) if p > 2]
    _SMALL_ODD_PRIMES = [p for p in primes_up_to(_P_MAX_PAD) if p > 2]

    seg_size = 500_000
    segments = [(lo, min(max_even, lo + seg_size - 2)) for lo in range(4, max_even + 1, seg_size)]

    n_workers = min(12, mp.cpu_count() or 1)
    ctx = mp.get_context("fork")

    total_even = 0
    total_sum_pmin = 0
    total_hist = [0] * 8
    global_records: list[dict] = []
    global_max_p = 0

    with ctx.Pool(processes=n_workers) as pool:
        for res in pool.map(_process_segment, segments):
            total_even += res["count_even"]
            total_sum_pmin += res["sum_pmin"]
            for i in range(8):
                total_hist[i] += res["hist_bins"][i]
            for even_n, p_min in res["local_records"]:
                if p_min > global_max_p:
                    global_max_p = p_min
                    ln2n = math.log(even_n)
                    global_records.append(
                        {
                            "2n": even_n,
                            "p_min": p_min,
                            "q": even_n - p_min,
                            "ratio_p_over_ln2": round(p_min / (ln2n * ln2n), 4),
                            "mod_30": even_n % 30,
                            "gcd_210": math.gcd(even_n, 210),
                        }
                    )

    elapsed = time.perf_counter() - t0
    expected_even = (max_even - 4) // 2 + 1
    assert total_even == expected_even, f"Count mismatch: {total_even} != {expected_even}"

    labels = ["<=3", "4..10", "11..30", "31..100", "101..300", "301..1000", "1001..3000", ">3000"]
    hist_summary = {
        lbl: {"count": c, "pct": round(100.0 * c / total_even, 5)}
        for lbl, c in zip(labels, total_hist)
    }

    # Check divisibility bias of records >= 19 (after small initial cases)
    large_recs = [r for r in global_records if r["p_min"] >= 19]
    coprime_to_3 = sum(1 for r in large_recs if r["2n"] % 3 != 0)
    coprime_to_15 = sum(1 for r in large_recs if math.gcd(r["2n"], 15) == 1)

    results = {
        "max_even_verified": max_even,
        "total_even_numbers_verified": total_even,
        "elapsed_seconds": round(elapsed, 2),
        "mean_p_min": round(total_sum_pmin / total_even, 4),
        "max_p_min": global_max_p,
        "histogram": hist_summary,
        "num_records": len(global_records),
        "record_divisibility_bias": {
            "records_p_ge_19": len(large_recs),
            "not_divisible_by_3": coprime_to_3,
            "coprime_to_15": coprime_to_15,
        },
        "records": global_records,
    }

    out_path = (Path(__file__).resolve().parent / "exp2_results.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"[Exp 2] Verified {total_even:,} even integers up to {max_even:,} in {elapsed:.2f}s")
    print(f"[Exp 2] Mean p_min={results['mean_p_min']}, Max p_min={global_max_p}, Records={len(global_records)}")


if __name__ == "__main__":
    main()
