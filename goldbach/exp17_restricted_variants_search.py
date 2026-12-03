"""Experiment 17: 12-Core Search on Restricted & Open Goldbach Variants (Lemoine, 1 mod 4, Twin, Sophie Germain)."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

from sieve_lib import simple_sieve_odd

LOG_PATH = (Path(__file__).resolve().parent / "experiment_all_worlds.log")


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [Exp 17 Variants] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


_ARR = bytearray()
_PRIMES_ODD: List[int] = []
_PRIMES_ALL: List[int] = []


def _lemoine_chunk(bounds: Tuple[int, int]) -> Tuple[int, int, int, List[Tuple[int, int]]]:
    """Verify odd N = p + 2q on [lo, hi] (odd) and return (checked, fail_cnt, max_q, local_records)."""
    lo, hi = bounds
    arr = _ARR
    primes = _PRIMES_ALL
    checked = 0
    fails = 0
    max_q = 0
    recs: List[Tuple[int, int]] = []
    for odd_n in range(lo, hi + 1, 2):
        checked += 1
        found_q = 0
        for q in primes:
            cand = odd_n - 2 * q
            if cand < 2:
                break
            if cand == 2 or ((cand & 1) and arr[cand >> 1]):
                found_q = q
                break
        if found_q == 0:
            fails += 1
        elif found_q > max_q:
            max_q = found_q
            recs.append((odd_n, found_q))
    return checked, fails, max_q, recs


def _mod4_1_chunk(bounds: Tuple[int, int]) -> Tuple[int, int, int, int, List[Tuple[int, int]]]:
    """Verify 4k+2 = p1 + p2 with p1, p2 == 1 (mod 4) on [lo, hi]."""
    lo, hi = bounds
    arr = _ARR
    primes_1mod4 = _PRIMES_ODD  # filtered to p == 1 (mod 4)
    checked = 0
    fails = 0
    last_fail = -1
    max_p = 0
    recs: List[Tuple[int, int]] = []
    # Ensure lo % 4 == 2
    if lo % 4 != 2:
        lo += (2 - (lo % 4)) % 4
    for n in range(lo, hi + 1, 4):
        checked += 1
        found_p = 0
        half = n >> 1
        for p in primes_1mod4:
            if p > half:
                break
            q = n - p
            # Since n == 2 (mod 4) and p == 1 (mod 4), q == 1 (mod 4) automatically!
            if arr[q >> 1]:
                found_p = p
                break
        if found_p == 0:
            fails += 1
            last_fail = n
        elif found_p > max_p:
            max_p = found_p
            recs.append((n, found_p))
    return checked, fails, last_fail, max_p, recs


def _thin_subset_goldbach(subset_primes: List[int], max_even: int, label: str) -> Dict[str, object]:
    """Use exact bitmask convolution to test coverage of even numbers [4, max_even] by subset + subset."""
    # Pack odd subset_primes into bitmask S (bit k = 1 iff 2k+1 in subset_primes)
    L = max_even // 2 + 1
    bits = bytearray(L)
    for p in subset_primes:
        if p >= 3 and (p >> 1) < L:
            bits[p >> 1] = 1
    b_asc = bytes(48 + b for b in bits)
    S = int(b_asc[::-1], 2)
    S_rev = int(b_asc, 2)

    # Check in chunks / step? Wait: bitmask intersection checks 1 even number in ~1 microsecond!
    # For max_even = 5,000,000 (2.5M evens), checking all 2.5M in Python would take ~5s across 12 cores!
    # Wait: even faster! Compute exact S + S sumset via FFT or bitmask shift OR multiprocessing!
    # Actually let's check via bitmask OR-convolution! Wait: S + S in bitmask:
    # For each p in subset_primes (only ~35,000 twin/SG primes <= 5M!), `sumset |= (S << (p >> 1))`!!
    # HOLD ON! Shifting a 2.5M-bit integer 35,000 times and OR-ing (`|=`) in C-speed bigints takes < 1.5 SECONDS!!
    # Check index math: bit k of S is 1 iff 2k+1 in subset.
    # Shifting S by k0 = (p-1)//2 puts bit k+k0 = 1 iff (2k+1) + (2*k0+1) = 2(k+k0+1) is a sum!
    # So bit j of `sumset` (where sumset |= S << k0) represents even integer 2*j + 2!
    t0 = time.perf_counter()
    sumset = 0
    mask_L = (1 << L) - 1
    for p in subset_primes:
        if p >= 3:
            k0 = (p - 1) >> 1
            sumset |= (S << k0)
    sumset &= mask_L

    # Now bit j of sumset (for 2 <= 2*j + 2 <= max_even => 1 <= j <= max_even//2 - 1) is 1 iff 2*j + 2 is representable!
    total_evens = max_even // 2 - 1  # evens in [4, max_even]
    # Count zeros in bit range [1, max_even//2 - 1]
    target_mask = ((1 << total_evens) - 1) << 1
    covered = (sumset & target_mask).bit_count()
    uncovered = total_evens - covered
    # Find largest exception and decile failure rates
    decile_stats = []
    step_e = max_even // 10
    for d in range(10):
        e_lo = max(4, d * step_e + (d % 2))
        if e_lo % 2 == 1:
            e_lo += 1
        e_hi = (d + 1) * step_e
        j_lo = e_lo // 2 - 1
        j_hi = e_hi // 2 - 1
        cnt_d = j_hi - j_lo + 1
        m_d = ((1 << cnt_d) - 1) << j_lo
        cov_d = (sumset & m_d).bit_count()
        decile_stats.append(
            {
                "range": [e_lo, e_hi],
                "failures": cnt_d - cov_d,
                "coverage_pct": round(100.0 * cov_d / max(1, cnt_d), 4),
            }
        )

    # Exact largest uncovered even number
    missing_mask = target_mask & (~sumset)
    largest_fail = -1
    if missing_mask:
        j_max = missing_mask.bit_length() - 1
        largest_fail = 2 * j_max + 2

    return {
        "variant": label,
        "max_even": max_even,
        "subset_size": len(subset_primes),
        "total_evens_checked": total_evens,
        "total_failures": uncovered,
        "largest_exception": largest_fail,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "decile_coverage": decile_stats,
    }


def main() -> None:
    global _ARR, _PRIMES_ODD, _PRIMES_ALL
    t0 = time.perf_counter()
    max_n = 30_000_000
    log(f"Sieving primes up to {max_n:,}...")
    arr = simple_sieve_odd(max_n)
    primes_all = [2] + [2 * i + 1 for i, v in enumerate(arr) if v]
    primes_1mod4 = [p for p in primes_all if (p & 3) == 1]
    _ARR = arr
    _PRIMES_ODD = primes_1mod4
    _PRIMES_ALL = primes_all
    t_s = time.perf_counter()
    log(f"Sieve ready in {t_s - t0:.2f}s ({len(primes_all):,} primes, {len(primes_1mod4):,} == 1 mod 4)")

    ctx = mp.get_context("fork")

    # 1. Lemoine's conjecture (2k+1 = p + 2q) up to 20,000,000
    log("Part V1: Verifying Lemoine's conjecture (odd N = p + 2q) on [7, 19,999,999] across 12 cores...")
    chunk_w = 500_000
    lem_bounds = []
    for lo in range(7, max_n, chunk_w):
        if lo % 2 == 0:
            lo += 1
        hi = min(max_n - 1, lo + chunk_w - 2)
        if hi % 2 == 0:
            hi -= 1
        if lo <= hi:
            lem_bounds.append((lo, hi))
    lem_checked = 0
    lem_fails = 0
    all_lem_recs: List[Tuple[int, int]] = []
    with ctx.Pool(processes=12) as pool:
        for ch, fl, _, recs in pool.map(_lemoine_chunk, lem_bounds):
            lem_checked += ch
            lem_fails += fl
            all_lem_recs.extend(recs)
    all_lem_recs.sort()
    global_lem_recs = []
    best_q = 0
    for n, q in all_lem_recs:
        if q > best_q:
            best_q = q
            global_lem_recs.append({"2k+1": n, "q_min": q, "p": n - 2 * q})
    t_v1 = time.perf_counter()
    log(f"Part V1 Lemoine done in {t_v1 - t_s:.2f}s: checked={lem_checked:,}, fails={lem_fails}, max q_min={best_q} at {global_lem_recs[-1]['2k+1']:,}")

    # 2. p == 1 (mod 4) Goldbach for 4k+2 in [10, 19,999,998]
    log("Part V2: Verifying p == 1 (mod 4) Goldbach on [10, 19,999,998] across 12 cores...")
    m4_bounds = []
    for lo in range(10, max_n, chunk_w):
        hi = min(max_n - 2, lo + chunk_w - 1)
        m4_bounds.append((lo, hi))
    m4_checked = 0
    m4_fails = 0
    m4_last_fail = -1
    all_m4_recs: List[Tuple[int, int]] = []
    with ctx.Pool(processes=12) as pool:
        for ch, fl, lf, _, recs in pool.map(_mod4_1_chunk, m4_bounds):
            m4_checked += ch
            m4_fails += fl
            if lf > m4_last_fail:
                m4_last_fail = lf
            all_m4_recs.extend(recs)
    all_m4_recs.sort()
    global_m4_recs = []
    best_p4 = 0
    for n, p in all_m4_recs:
        if p > best_p4:
            best_p4 = p
            global_m4_recs.append({"4k+2": n, "p_min": p, "q": n - p})
    t_v2 = time.perf_counter()
    log(f"Part V2 (1 mod 4) done in {t_v2 - t_v1:.2f}s: checked={m4_checked:,}, fails={m4_fails}, last_fail={m4_last_fail}, max p_min={best_p4}")

    # 3. Thin-basis bitmask sumsets up to 10,000,000: Twin-prime members & Sophie Germain primes
    max_thin = 10_000_000
    log(f"Part V3: Testing Twin-prime & Sophie Germain sumsets up to {max_thin:,}...")
    twin_members = []
    sg_primes = []
    # Also check Chen primes (p where p+2 is prime or semiprime? Let's stick to clean Twin & Sophie Germain + p==1 mod 6)
    for p in primes_all:
        if p < 3 or p > max_thin:
            continue
        if (p >= 5 and arr[(p - 2) >> 1]) or (p + 2 <= max_n and arr[(p + 2) >> 1]):
            twin_members.append(p)
        if 2 * p + 1 <= max_n and arr[(2 * p + 1) >> 1]:
            sg_primes.append(p)

    twin_res = _thin_subset_goldbach(twin_members, max_thin, "twin_prime_members")
    sg_res = _thin_subset_goldbach(sg_primes, max_thin, "sophie_germain_primes")
    log(
        f"Part V3 done: twin_members={len(twin_members):,} -> fails={twin_res['total_failures']}, "
        f"last_fail={twin_res['largest_exception']}; "
        f"SG={len(sg_primes):,} -> fails={sg_res['total_failures']}, last_fail={sg_res['largest_exception']}"
    )

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "elapsed_seconds": elapsed,
        "max_n": max_n,
        "part_v1_lemoine": {
            "checked": lem_checked,
            "failures": lem_fails,
            "max_q_min": best_q,
            "records": global_lem_recs,
        },
        "part_v2_1mod4_goldbach": {
            "checked": m4_checked,
            "failures": m4_fails,
            "last_failure": m4_last_fail,
            "max_p_min": best_p4,
            "records": global_m4_recs,
        },
        "part_v3_thin_subsets": [twin_res, sg_res],
    }
    out_path = (Path(__file__).resolve().parent / "exp17_results.json")
    out_path.write_text(json.dumps(out, indent=2))
    log(f"Saved {out_path} in {elapsed}s")


if __name__ == "__main__":
    main()
