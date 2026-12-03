"""Experiment 4: Sensitivity of Goldbach representations to prime thinning, residue restrictions, and 2-vs-3 prime scaling."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

from sieve_lib import pack_odd_bitmasks, primes_up_to, simple_sieve_odd


def goldbach_counts_from_subset(
    primes_subset: list[int], max_even: int
) -> tuple[int, int, list[int]]:
    """Count how many even 2n in [max(4, min_2n), max_even] are representable by primes_subset."""
    arr = bytearray((max_even + 1) // 2)
    for p in primes_subset:
        if p > 2 and p <= max_even:
            arr[(p - 1) // 2] = 1
    P, P_rev, L = pack_odd_bitmasks(arr)
    has_2 = 2 in primes_subset
    represented = 0
    total = 0
    first_failures = []
    for even_n in range(4, max_even + 1, 2):
        total += 1
        if even_n == 4:
            ok = has_2
        else:
            n = even_n >> 1
            ok = (P & (P_rev >> (L - n))).bit_count() > 0
        if ok:
            represented += 1
        elif len(first_failures) < 10:
            first_failures.append(even_n)
    return represented, total, first_failures


def main() -> None:
    t0 = time.perf_counter()
    max_even = 200_000
    all_primes = primes_up_to(max_even)

    # 1. Dropping small primes < P0
    drop_results = []
    for p0 in [5, 11, 20, 50, 100, 500, 1000]:
        sub = [p for p in all_primes if p >= p0]
        arr = bytearray((max_even + 1) // 2)
        for p in sub:
            arr[(p - 1) // 2] = 1
        P, P_rev, L = pack_odd_bitmasks(arr)
        # Check range [2*p0 + 100, max_even] (and full [4, max_even])
        start_e = 2 * p0 + 100
        if start_e % 2 == 1:
            start_e += 1
        failures_after = []
        total_after = 0
        for even_n in range(start_e, max_even + 1, 2):
            total_after += 1
            n = even_n >> 1
            if (P & (P_rev >> (L - n))).bit_count() == 0:
                failures_after.append(even_n)
        drop_results.append(
            {
                "min_prime_P0": p0,
                "check_range": [start_e, max_even],
                "total_checked": total_after,
                "num_failures": len(failures_after),
                "largest_failure": failures_after[-1] if failures_after else None,
                "sample_failures": failures_after[:10],
            }
        )

    # 2. Residue class restrictions (odd primes only)
    residue_results = []
    for mod, rem, target_mod, target_rem in [
        (4, 1, 4, 2),
        (4, 3, 4, 2),
        (6, 1, 6, 2),
        (6, 5, 6, 4),
    ]:
        sub = [p for p in all_primes if p > 2 and p % mod == rem]
        arr = bytearray((max_even + 1) // 2)
        for p in sub:
            arr[(p - 1) // 2] = 1
        P, P_rev, L = pack_odd_bitmasks(arr)
        total_t = 0
        rep_t = 0
        failures = []
        for even_n in range(100, max_even + 1, 2):
            if even_n % target_mod != target_rem:
                continue
            total_t += 1
            n = even_n >> 1
            if (P & (P_rev >> (L - n))).bit_count() > 0:
                rep_t += 1
            else:
                failures.append(even_n)
        residue_results.append(
            {
                "prime_class": f"p == {rem} (mod {mod})",
                "target_even_class": f"2n == {target_rem} (mod {target_mod})",
                "range": [100, max_even],
                "total_targets": total_t,
                "represented": rep_t,
                "num_failures": len(failures),
                "largest_failure": failures[-1] if failures else None,
                "first_5_failures": failures[:5],
            }
        )

    # 3. Random thinning of primes (Cramer-like sensitivity)
    rng = random.Random(42)
    thin_results = []
    for keep_prob in [0.5, 0.25, 0.10, 0.05]:
        sub = [p for p in all_primes if p > 2 and rng.random() < keep_prob]
        arr = bytearray((max_even + 1) // 2)
        for p in sub:
            arr[(p - 1) // 2] = 1
        P, P_rev, L = pack_odd_bitmasks(arr)
        # Check [10_000, max_even]
        tot = 0
        rep = 0
        max_fail = None
        min_rep_cnt = 10**18
        for even_n in range(10_000, max_even + 1, 2):
            tot += 1
            n = even_n >> 1
            c = (P & (P_rev >> (L - n))).bit_count()
            if c > 0:
                rep += 1
                if c < min_rep_cnt:
                    min_rep_cnt = c
            else:
                max_fail = even_n
        thin_results.append(
            {
                "keep_prob": keep_prob,
                "num_primes_kept": len(sub),
                "range": [10_000, max_even],
                "represented_pct": round(100.0 * rep / tot, 4),
                "num_failures": tot - rep,
                "largest_failure": max_fail,
            }
        )

    # 4. 2-prime vs 3-prime representation counts at sample N
    arr_full = simple_sieve_odd(50_000)
    P_f, P_rev_f, L_f = pack_odd_bitmasks(arr_full)
    primes_50k = [p for p in all_primes if p <= 50_000]
    scaling_samples = []
    for n_odd in [1_001, 5_001, 10_001, 25_001, 49_999]:
        # Even neighbor n_odd - 1: unordered 2-prime count
        n_half = (n_odd - 1) // 2
        g2 = ((P_f & (P_rev_f >> (L_f - n_half))).bit_count() + (1 if (n_half % 2 == 1 and ((P_f >> ((n_half - 1) // 2)) & 1)) else 0)) // 2
        # Odd n_odd: ordered 3-prime representations p1 + p2 + p3 = n_odd (odd primes)
        g3_ordered = 0
        for p1 in primes_50k:
            if p1 == 2:
                continue
            rem = n_odd - p1
            if rem < 6:
                break
            rh = rem // 2
            g3_ordered += (P_f & (P_rev_f >> (L_f - rh))).bit_count()
        scaling_samples.append(
            {
                "N_even": n_odd - 1,
                "G2_unordered_even": g2,
                "N_odd": n_odd,
                "G3_ordered_odd_primes": g3_ordered,
                "ratio_G3_over_G2": round(g3_ordered / max(1, g2), 1),
            }
        )

    results = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "drop_small_primes": drop_results,
        "residue_class_restrictions": residue_results,
        "random_prime_thinning": thin_results,
        "two_vs_three_prime_scaling": scaling_samples,
    }
    out_path = (Path(__file__).resolve().parent / "exp4_results.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"[Exp 4] Finished in {results['elapsed_seconds']}s")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
