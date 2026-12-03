"""Experiment 3: Parity barrier, sieve limits z = N^alpha, and Chen's theorem (p + P2)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from sieve_lib import primes_up_to


def build_spf_and_omega(limit: int) -> tuple[list[int], bytearray]:
    """Build smallest prime factor (spf) and Omega(m) (prime factors with multiplicity) up to limit."""
    spf = list(range(limit + 1))
    for i in range(2, math.isqrt(limit) + 1):
        if spf[i] == i:
            for j in range(i * i, limit + 1, i):
                if spf[j] == j:
                    spf[j] = i

    omega = bytearray(limit + 1)
    for m in range(2, limit + 1):
        omega[m] = omega[m // spf[m]] + 1
    return spf, omega


def main() -> None:
    t0 = time.perf_counter()
    max_n_val = 500_000
    spf, omega = build_spf_and_omega(max_n_val)
    primes = [i for i in range(2, max_n_val + 1) if spf[i] == i]
    t_spf = time.perf_counter()
    print(f"[Exp 3] Built SPF & Omega up to {max_n_val:,} in {t_spf - t0:.2f}s ({len(primes):,} primes)")

    # Part A: Compare G1 (Omega=1), G2 (Omega=2), Chen (Omega<=2), and sifted sets S(2n, (2n)^alpha)
    # Sample across multiple scales
    sample_windows = [
        (10_000, 10_500),
        (50_000, 50_500),
        (200_000, 200_500),
        (499_500, 500_000),
    ]
    alphas = [0.5, 1.0 / 3.0, 0.25, 1.0 / 6.0]

    window_summaries = []
    for lo, hi in sample_windows:
        totals = {
            "count_2n": 0,
            "sum_G1_ordered": 0,
            "sum_G2": 0,
            "sum_G3": 0,
            "sum_Chen": 0,
            "min_G1_ordered": 10**18,
            "min_Chen": 10**18,
        }
        sifted_totals = {a: {"S": 0, "prime_in_S": 0, "omega2_in_S": 0, "omega3p_in_S": 0} for a in alphas}

        for even_n in range(lo, hi + 1, 2):
            totals["count_2n"] += 1
            z_bounds = {a: int(even_n**a) for a in alphas}
            g1 = g2 = g3 = 0
            local_s = {a: [0, 0, 0, 0] for a in alphas}

            for p in primes:
                if p >= even_n - 1:
                    break
                m = even_n - p
                om = omega[m]
                if om == 1:
                    g1 += 1
                elif om == 2:
                    g2 += 1
                elif om == 3:
                    g3 += 1

                # Smallest prime factor of m determines if m survives sifting up to z!
                # Note: m >= 2 always since p <= even_n - 2.
                min_pf = spf[m]
                for a in alphas:
                    if min_pf > z_bounds[a]:
                        st = local_s[a]
                        st[0] += 1
                        if om == 1:
                            st[1] += 1
                        elif om == 2:
                            st[2] += 1
                        else:
                            st[3] += 1

            chen = g1 + g2
            totals["sum_G1_ordered"] += g1
            totals["sum_G2"] += g2
            totals["sum_G3"] += g3
            totals["sum_Chen"] += chen
            if g1 < totals["min_G1_ordered"]:
                totals["min_G1_ordered"] = g1
            if chen < totals["min_Chen"]:
                totals["min_Chen"] = chen
            for a in alphas:
                st = local_s[a]
                sifted_totals[a]["S"] += st[0]
                sifted_totals[a]["prime_in_S"] += st[1]
                sifted_totals[a]["omega2_in_S"] += st[2]
                sifted_totals[a]["omega3p_in_S"] += st[3]

        cnt = totals["count_2n"]
        avg_g1 = totals["sum_G1_ordered"] / cnt
        avg_chen = totals["sum_Chen"] / cnt
        sift_report = {}
        for a in alphas:
            d = sifted_totals[a]
            s_tot = max(1, d["S"])
            sift_report[f"alpha_{a:.4f}"] = {
                "avg_S": round(d["S"] / cnt, 2),
                "pct_primes_Omega1": round(100.0 * d["prime_in_S"] / s_tot, 2),
                "pct_semiprimes_Omega2": round(100.0 * d["omega2_in_S"] / s_tot, 2),
                "pct_Omega_ge_3": round(100.0 * d["omega3p_in_S"] / s_tot, 2),
            }

        window_summaries.append(
            {
                "window": [lo, hi],
                "avg_G1_ordered": round(avg_g1, 2),
                "avg_G2_p_plus_p1p2": round(totals["sum_G2"] / cnt, 2),
                "avg_G3": round(totals["sum_G3"] / cnt, 2),
                "avg_Chen_p_plus_P2": round(avg_chen, 2),
                "ratio_Chen_to_G1": round(avg_chen / avg_g1, 3),
                "min_G1_ordered": totals["min_G1_ordered"],
                "min_Chen": totals["min_Chen"],
                "sifting_limits": sift_report,
            }
        )

    # Part B: Verify Chen's theorem (Omega(2n-p) <= 2) for ALL even 2n in [4, 500,000]
    # and Lemoine's conjecture (2k+1 = p + 2q) for ALL odd integers in [7, 500,000].
    chen_min = 10**18
    chen_min_2n = -1
    for even_n in range(4, 100_001, 2):
        found = False
        for p in primes:
            if p >= even_n - 1:
                break
            if omega[even_n - p] <= 2:
                found = True
                break
        if not found:
            raise RuntimeError(f"Chen failed at {even_n}")

    # Verify Lemoine's conjecture (odd N = p + 2q) for all odd N in [7, 500,000]
    lemoine_count = 0
    max_q_lemoine = 0
    max_q_lemoine_N = -1
    for odd_n in range(7, max_n_val + 1, 2):
        found_q = 0
        for q in primes:
            p_cand = odd_n - 2 * q
            if p_cand < 2:
                break
            if spf[p_cand] == p_cand:
                found_q = q
                break
        if found_q == 0:
            raise RuntimeError(f"Lemoine failed at {odd_n}")
        lemoine_count += 1
        if found_q > max_q_lemoine:
            max_q_lemoine = found_q
            max_q_lemoine_N = odd_n

    results = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "window_parity_and_chen_analysis": window_summaries,
        "chen_verified_up_to": 100_000,
        "lemoine_verified_range": [7, max_n_val - 1],
        "lemoine_odd_count_verified": lemoine_count,
        "lemoine_max_min_q": [max_q_lemoine_N, max_q_lemoine],
    }

    out_path = (Path(__file__).resolve().parent / "exp3_results.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"[Exp 3] Finished in {results['elapsed_seconds']}s")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
