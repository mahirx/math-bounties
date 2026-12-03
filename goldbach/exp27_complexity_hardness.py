"""Exp 27: Computational complexity, joint composite-witness hazard & bit-level parity indistinguishability.

Explores two complexity/pseudorandomness barriers on Goldbach:
  1. Joint composite-witness survival hazard: tracks how fast empirical survival
     P(2n - p_1, ..., 2n - p_k all composite) decays for k = 1..80 on [10^6, 1.2*10^6],
     comparing against independent Hardy-Littlewood / Poisson hazard and showing why
     proving zero survival requires ruling out an O(N/ln N)-fold joint conspiracy.
  2. Bit-level & modular indistinguishability (Razborov-Rudich / parity-barrier analogy):
     measures whether bit positions, XOR bit-pairs, popcount parity, or residues mod q<=50
     separate z-rough primes (Omega=1) from z-rough semiprimes (Omega=2) in [10^5, 10^6].
"""

from __future__ import annotations

import json
import math
import time
from typing import Dict, List

from barrier_lib import build_extended_tables


def joint_survival_hazard(lo: int, hi: int, is_prime: bytearray, primes: List[int]) -> Dict[str, object]:
    """Measure empirical survival S(k) = fraction of evens in [lo, hi] where 2n - p_j
    is composite for all odd primes p_1, ..., p_k (p_1 = 3, p_2 = 5, ...).
    """
    odd_primes = [p for p in primes if 3 <= p <= 500][:80]
    k_max = len(odd_primes)
    survived = [0] * k_max
    total_evens = 0

    for two_n in range(lo, hi + 1, 2):
        total_evens += 1
        for idx, p in enumerate(odd_primes):
            if is_prime[two_n - p]:
                break
            survived[idx] += 1

    # Also evaluate empirical decay rate vs avg prime density 1/ln(N)
    mid_n = 0.5 * (lo + hi)
    avg_p_dens = 1.0 / math.log(mid_n)
    # Note: since 2n - p is always even-odd=odd (coprime to 2), odd prime density is 2/ln(N),
    # and on average across small p, hitting rate is ~ 2*C_2 / ln(N)? Actually average singular factor = 1 => 2*C_2/ln(N) or 2/ln(N)?
    # Actually, for random odd m ~ N, P(m prime) = 2 / ln(N); Wait: conditioned on 2n-p, small prime p divides 2n-p iff p | 2n!
    rows = []
    for idx in [0, 2, 4, 9, 19, 29, 49, 79]:
        if idx < k_max:
            frac = survived[idx] / total_evens
            rows.append(
                {
                    "k": idx + 1,
                    "p_k": odd_primes[idx],
                    "survivors": survived[idx],
                    "survival_fraction": round(frac, 6),
                    "independent_odd_pred": round((1.0 - 2.0 / math.log(mid_n)) ** (idx + 1), 6),
                }
            )

    return {
        "range": [lo, hi],
        "total_evens": total_evens,
        "k_max_tested": k_max,
        "survivors_at_k_max": survived[-1],
        "checkpoints": rows,
    }


def bit_and_modular_indistinguishability(
    lo: int, hi: int, z: int, omega, spf
) -> Dict[str, object]:
    """Compare z-rough Omega=1 (primes) vs z-rough Omega=2 (semiprimes) across:
    - Single bit expectations E[bit_j(n)] (j = 1..19; bit 0 is always 1 for odd n)
    - Pairwise XOR bit correlations E[bit_j(n) ^ bit_k(n)]
    - Popcount parity E[popcount(n) mod 2]
    - Residues mod q for primes q <= 47 (note all n have p_min > z > 47, so q | n never happens!)
    """
    om1_vals: List[int] = []
    om2_vals: List[int] = []
    for n in range(lo | 1, hi + 1, 2):
        # z-rough check: spf[n] > z
        if spf[n] <= z:
            continue
        om = omega[n]
        if om == 1:
            om1_vals.append(n)
        elif om == 2:
            om2_vals.append(n)

    n1 = len(om1_vals)
    n2 = len(om2_vals)
    n_bits = hi.bit_length()

    max_bit_bias = 0.0
    worst_bit = -1
    bit_biases = []
    for b in range(1, n_bits):
        mask = 1 << b
        p1 = sum(1 for x in om1_vals if x & mask) / n1
        p2 = sum(1 for x in om2_vals if x & mask) / n2
        diff = abs(p1 - p2)
        bit_biases.append({"bit": b, "P_om1": round(p1, 5), "P_om2": round(p2, 5), "abs_diff": round(diff, 5)})
        if diff > max_bit_bias:
            max_bit_bias = diff
            worst_bit = b

    max_xor_bias = 0.0
    worst_xor_pair = None
    for b1 in range(1, min(14, n_bits)):
        m1 = 1 << b1
        for b2 in range(b1 + 1, min(14, n_bits)):
            m2 = 1 << b2
            p1 = sum(1 for x in om1_vals if bool(x & m1) ^ bool(x & m2)) / n1
            p2 = sum(1 for x in om2_vals if bool(x & m1) ^ bool(x & m2)) / n2
            diff = abs(p1 - p2)
            if diff > max_xor_bias:
                max_xor_bias = diff
                worst_xor_pair = [b1, b2]

    pop_odd_1 = sum(1 for x in om1_vals if (x.bit_count() & 1)) / n1
    pop_odd_2 = sum(1 for x in om2_vals if (x.bit_count() & 1)) / n2

    # Total variation distance mod q for q in [3, 5, 7, 11, 13, 17, 31, 47]
    mod_tvs = []
    for q in [3, 5, 7, 11, 13, 17, 31, 47]:
        c1 = [0] * q
        c2 = [0] * q
        for x in om1_vals:
            c1[x % q] += 1
        for x in om2_vals:
            c2[x % q] += 1
        tv = 0.5 * sum(abs(c1[r] / n1 - c2[r] / n2) for r in range(q))
        mod_tvs.append({"q": q, "TV_distance": round(tv, 5)})

    return {
        "range": [lo, hi],
        "z_rough": z,
        "count_Omega1_primes": n1,
        "count_Omega2_semiprimes": n2,
        "max_single_bit_bias": round(max_bit_bias, 5),
        "worst_bit": worst_bit,
        "max_xor_pair_bias": round(max_xor_bias, 5),
        "worst_xor_pair": worst_xor_pair,
        "popcount_odd_Om1": round(pop_odd_1, 5),
        "popcount_odd_Om2": round(pop_odd_2, 5),
        "popcount_parity_diff": round(abs(pop_odd_1 - pop_odd_2), 5),
        "modular_TV_distances": mod_tvs,
        "sampling_noise_scale_1_over_sqrt_N": round(1.0 / math.sqrt(min(n1, n2)), 5),
    }


def main() -> None:
    t0 = time.time()
    limit = 1_200_000
    print(f"[Exp 27] Building tables up to {limit:,}...", flush=True)
    spf, omega, _, _, _, primes = build_extended_tables(limit)
    is_prime = bytearray(limit + 1)
    for p in primes:
        is_prime[p] = 1

    print("[Exp 27] Part A: Joint composite-witness survival hazard on [1,000,000, 1,200,000]...", flush=True)
    part_a = joint_survival_hazard(1_000_000, 1_200_000, is_prime, primes)
    for cp in part_a["checkpoints"]:
        print(
            f"  k={cp['k']:2d} (p_k={cp['p_k']:3d}): survivors={cp['survivors']:6d} "
            f"({cp['survival_fraction']:.5f} vs indep={cp['independent_odd_pred']:.5f})",
            flush=True,
        )

    print("[Exp 27] Part B: Bit-level & modular indistinguishability (Omega=1 vs Omega=2, z=300 rough)...", flush=True)
    part_b = bit_and_modular_indistinguishability(100_000, 1_000_000, z=300, omega=omega, spf=spf)
    part_b_dyadic = bit_and_modular_indistinguishability(524_288, 1_048_575, z=300, omega=omega, spf=spf)
    print(
        f"  [100k,1M] |Om1|={part_b['count_Omega1_primes']:,}, |Om2|={part_b['count_Omega2_semiprimes']:,}, "
        f"noise~{part_b['sampling_noise_scale_1_over_sqrt_N']:.5f}: "
        f"max_bit_bias={part_b['max_single_bit_bias']:.5f} (bit {part_b['worst_bit']}), "
        f"max_xor_bias={part_b['max_xor_pair_bias']:.5f}, "
        f"popcount_diff={part_b['popcount_parity_diff']:.5f}",
        flush=True,
    )
    print(
        f"  [524k,1.04M dyadic] |Om1|={part_b_dyadic['count_Omega1_primes']:,}, |Om2|={part_b_dyadic['count_Omega2_semiprimes']:,}, "
        f"noise~{part_b_dyadic['sampling_noise_scale_1_over_sqrt_N']:.5f}: "
        f"max_bit_bias={part_b_dyadic['max_single_bit_bias']:.5f} (bit {part_b_dyadic['worst_bit']}), "
        f"max_xor_bias={part_b_dyadic['max_xor_pair_bias']:.5f}, "
        f"popcount_diff={part_b_dyadic['popcount_parity_diff']:.5f}",
        flush=True,
    )

    out = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "part_a_joint_survival_hazard": part_a,
        "part_b_bit_modular_indistinguishability": part_b,
        "part_b_dyadic_524k_1048k": part_b_dyadic,
    }
    with open(str(__import__("pathlib").Path(__file__).resolve().parent / "exp27_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Exp 27] Saved exp27_results.json in {out['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
