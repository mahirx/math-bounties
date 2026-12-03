"""Exp 20: Additive combinatorics, Schnirelmann doubling, additive energy & Gowers U^2/U^3 norms.

Demonstrates why additive combinatorics (Schnirelmann-Mann, Plunnecke-Ruzsa, Green-Tao Gowers
transference) solves finite-order basis (3-4 primes) and linear patterns (k-APs) but fails
to prove binary Goldbach p_1 + p_2 = 2n for every 2n:
  1. Schnirelmann/doubling/additive energy only prove positive lower density of P + P
     (allowing o(X) exceptions) and bounded basis order h >= 3.
  2. Gowers U^2 / U^3 uniformity of W-tricked primes matches parity-fake Omega <= 2 sets
     and only bounds L^2 moments / average counts, never pointwise 2n.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import random
import time
from typing import Dict, List, Tuple

from barrier_lib import gowers_u2_norm_from_fft, gowers_u3_norm_sampled
from info_rigidity_lib import build_arithmetic_tables, fft_radix2, pack_bits_lsb


def _u3_worker(args: Tuple[List[float], List[int]]) -> float:
    vals, shifts = args
    return gowers_u3_norm_sampled(vals, shifts)


def w_tricked_centered_signal(
    M: int, W: int, b: int, omega, primes, mode: str, seed: int = 42
) -> List[float]:
    """Construct W-tricked centered weight f(x) on [0, M-1] for numbers n = W*x + b."""
    max_val = W * M + b
    weights = [0.0] * M
    if mode == "primes":
        # Normalized so E[w] ~ 1: w(x) = (phi(W)/W) * log(W*x+b) if prime else 0
        phi_w = sum(1 for r in range(1, W) if math.gcd(r, W) == 1)
        scale = phi_w / W
        is_p = bytearray(max_val + 1)
        for p in primes:
            if p <= max_val:
                is_p[p] = 1
        for x in range(M):
            n = W * x + b
            if n >= 2 and is_p[n]:
                weights[x] = scale * math.log(n)
    elif mode == "omega_le_2_rough":
        # Rough Omega<=2 matching density of primes
        phi_w = sum(1 for r in range(1, W) if math.gcd(r, W) == 1)
        z = int(max_val ** 0.35)
        raw = [0.0] * M
        for x in range(M):
            n = W * x + b
            if n >= 2 and omega[n] <= 2:
                # Check rough > z by checking small primes? Simply use omega<=2 and normalize mean=1
                raw[x] = math.log(n)
        mean_r = sum(raw) / M
        if mean_r > 0:
            weights = [v / mean_r for v in raw]
    elif mode == "cramer":
        rng = random.Random(seed)
        phi_w = sum(1 for r in range(1, W) if math.gcd(r, W) == 1)
        scale = phi_w / W
        for x in range(M):
            n = W * x + b
            if n >= 3:
                prob = min(1.0, 1.0 / (scale * math.log(n)))
                if rng.random() < prob:
                    weights[x] = scale * math.log(n)
    elif mode == "zero_goldbach_shift":
        # Remove primes that pair to hit target 2*T_x = W*M + 2*b (so x1 + x2 = M)
        phi_w = sum(1 for r in range(1, W) if math.gcd(r, W) == 1)
        scale = phi_w / W
        is_p = bytearray(max_val + 1)
        for p in primes:
            if p <= max_val:
                is_p[p] = 1
        for x in range(M):
            n = W * x + b
            if n >= 2 and is_p[n]:
                weights[x] = scale * math.log(n)
        # Zero out one side of every pair (x, M - x)
        for x in range(1, M // 2 + 1):
            y = M - x
            if weights[x] > 0 and weights[y] > 0:
                weights[y] = 0.0
    else:
        raise ValueError(mode)

    mean_w = sum(weights) / M
    return [v - mean_w for v in weights]


def additive_energy_and_doubling(limit: int, omega, primes) -> Dict[str, object]:
    """Compute exact |P+P|/|P|, Schnirelmann density of P+P, and exact additive energy E(P)."""
    # Use odd primes in [3, limit]
    odd_primes = [p for p in primes if 3 <= p <= limit]
    p_cnt = len(odd_primes)
    p_bits = bytearray(limit + 1)
    for p in odd_primes:
        p_bits[p] = 1
    P, P_rev, L = pack_bits_lsb(p_bits)

    # Exact representation counts r_{P+P}(s) for even s in [6, 2*limit]
    # Note: r_{P+P}(2n) = (P & (P_rev >> (L - 2n))).bit_count() if 2n <= L?
    # Using exact FFT convolution of p_bits (zero-padded to next power of 2 >= 2*limit + 1)!
    m_fft = 1 << (2 * limit + 1).bit_length()
    vec = [float(x) for x in p_bits] + [0.0] * (m_fft - len(p_bits))
    spec = fft_radix2(vec)
    sq_spec = [v * v for v in spec]
    conv = fft_radix2(sq_spec, inverse=True)

    sumset_size = 0
    energy_p = 0.0
    evens_covered = 0
    evens_total = (limit - 4) // 2 + 1  # evens in [6, limit] -> actually check [6, 2*limit] and [6, limit]
    evens_in_limit = 0
    for s in range(6, 2 * limit + 1, 2):
        r = int(round(conv[s].real))
        if r > 0:
            sumset_size += 1
            energy_p += r * r
            if s <= limit:
                evens_in_limit += 1

    # Compare with random Cramer subset of exact same cardinality p_cnt in odd numbers <= limit
    rng = random.Random(1337)
    odds = list(range(3, limit + 1, 2))
    rand_sample = rng.sample(odds, p_cnt)
    r_bits = bytearray(limit + 1)
    for x in rand_sample:
        r_bits[x] = 1
    vec_r = [float(x) for x in r_bits] + [0.0] * (m_fft - len(r_bits))
    spec_r = fft_radix2(vec_r)
    conv_r = fft_radix2([v * v for v in spec_r], inverse=True)
    sumset_r = 0
    energy_r = 0.0
    for s in range(6, 2 * limit + 1, 2):
        r = int(round(conv_r[s].real))
        if r > 0:
            sumset_r += 1
            energy_r += r * r

    # Normalized additive energy: E(A) / |A|^3 vs Cauchy-Schwarz lower bound |A|^4 / |A+A|
    e_norm_p = energy_p / (p_cnt ** 3)
    e_norm_r = energy_r / (p_cnt ** 3)
    cs_lb_p = (p_cnt ** 4 / sumset_size) / (p_cnt ** 3)

    return {
        "limit": limit,
        "odd_primes_count": p_cnt,
        "doubling_P_plus_P_over_P": round(sumset_size / p_cnt, 4),
        "doubling_random_over_R": round(sumset_r / p_cnt, 4),
        "evens_in_6_to_limit_covered": evens_in_limit,
        "evens_in_6_to_limit_total": (limit - 6) // 2 + 1,
        "E_P_over_P3": round(e_norm_p, 6),
        "E_random_over_R3": round(e_norm_r, 6),
        "cauchy_schwarz_lb_over_P3": round(cs_lb_p, 6),
        "excess_energy_ratio_P_over_random": round(e_norm_p / e_norm_r, 4),
    }


def main() -> None:
    t0 = time.time()
    max_val = 30 * 16384 + 100
    print(f"[Exp 20] Building arithmetic tables up to {max_val:,}...", flush=True)
    _, omega, _, primes = build_arithmetic_tables(max_val)

    # Part A: Doubling & Additive Energy across scales up to 262,144
    print("[Exp 20] Part A: Additive Energy & Doubling Constant of Primes vs Random...", flush=True)
    energy_rows = []
    for lim in [5_000, 20_000, 80_000, 200_000]:
        row = additive_energy_and_doubling(lim, omega, primes)
        energy_rows.append(row)
        print(
            f"  N={lim:,}: |P|={row['odd_primes_count']:,}, |P+P|/|P|={row['doubling_P_plus_P_over_P']:.2f}, "
            f"E(P)/|P|^3={row['E_P_over_P3']:.6f} vs rand={row['E_random_over_R3']:.6f}",
            flush=True,
        )

    # Part B: Gowers U^2 and U^3 Norms of W-tricked primes vs Parity-Fake vs Cramer vs Zero-Goldbach
    print("[Exp 20] Part B: Gowers U^2 and U^3 Uniformity Norms (12-core parallel)...", flush=True)
    gowers_rows = []
    W = 30
    b = 1
    for M in [2048, 8192, 16384]:
        for mode in ["primes", "omega_le_2_rough", "cramer", "zero_goldbach_shift"]:
            vals = w_tricked_centered_signal(M, W, b, omega, primes, mode)
            spec = fft_radix2(vals)
            u2 = gowers_u2_norm_from_fft(spec, M)
            # For M=2048, compute exact U^3 across all 2048 shifts; for larger M, sample 384 shifts across 12 cores
            if M <= 2048:
                shifts = list(range(M))
            else:
                rng = random.Random(101 + M)
                shifts = rng.sample(range(M), 384)
            chunks = [shifts[i::12] for i in range(12)]
            with mp.Pool(processes=12) as pool:
                part_u3 = pool.map(_u3_worker, [(vals, c) for c in chunks if c])
            # Weighted average of u3^8 across chunks
            u3_8 = sum((u ** 8) * len(c) for u, c in zip(part_u3, [c for c in chunks if c])) / len(shifts)
            u3 = u3_8 ** 0.125
            row = {
                "M": M,
                "W": W,
                "b": b,
                "mode": mode,
                "U2_norm": round(u2, 6),
                "U3_norm": round(u3, 6),
                "U3_shifts_evaluated": len(shifts),
            }
            gowers_rows.append(row)
            print(f"  M={M:5d} mode={mode:20s}: ||f||_U2={u2:.6f}, ||f||_U3={u3:.6f}", flush=True)

    elapsed = round(time.time() - t0, 2)
    out = {
        "elapsed_seconds": elapsed,
        "part_a_additive_energy": energy_rows,
        "part_b_gowers_norms": gowers_rows,
    }
    with open(str(__import__("pathlib").Path(__file__).resolve().parent / "exp20_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Exp 20] Saved exp20_results.json in {elapsed}s", flush=True)


if __name__ == "__main__":
    main()
