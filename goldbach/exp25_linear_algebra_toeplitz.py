"""Exp 25: Linear algebra, circulant vs anti-circulant spectra & Fourier positivity failure.

Compares the Prime Difference operator (p_1 - p_2 = 2n) against the Prime Sum / Goldbach
operator (p_1 + p_2 = 2n) on Z/MZ:
  1. Difference convolution has Fourier coefficients |S(k)|^2 >= 0 (PSD Toeplitz/circulant),
     yet even Polignac (p_1 - p_2 = 2) remains unsolved because major-arc dominance still fails
     against minor-arc L^2 mass.
  2. Sum convolution has complex Fourier coefficients S(k)^2 = |S(k)|^2 exp(2i * theta_k)
     (indefinite Hankel / reflection-circulant operator with eigenvalues +/- |S(k)|), so
     Sum-of-Squares (SOS) / PSD positivity arguments fail immediately, and triangle inequality
     (|S(k)|^2) inflates minor-arc error far above the main term.
"""

from __future__ import annotations

import json
import math
import time
from typing import Dict, List

from barrier_lib import build_extended_tables, major_arc_mask
from info_rigidity_lib import fft_radix2


def analyze_sum_vs_diff(N: int, primes: List[int]) -> Dict[str, object]:
    M = 2 * N
    vec = [0.0] * M
    for p in primes:
        if 3 <= p <= N:
            vec[p] = 1.0

    spec = fft_radix2(vec)
    # Sum convolution: S(k)^2; Diff convolution: |S(k)|^2
    sum_conv = fft_radix2([v * v for v in spec], inverse=True)
    diff_conv = fft_radix2([abs(v) ** 2 for v in spec], inverse=True)

    Q = max(4, int(math.log(N) ** 1.5))
    mask = major_arc_mask(M, Q, width_factor=1.0)

    # Split major-arc vs minor-arc contributions for a standard target 2n ~ N
    # Pick two targets near N: one high-comet (divisible by 30) and one low-comet (coprime to 30)
    t_high = (N // 30) * 30
    if t_high < 60:
        t_high = 60
    t_low = t_high + 2  # coprime to 30 if t_high is 0 mod 30 -> wait +2 has gcd(30,2)=2, +4 gcd=2;
    # Check 2n coprime to 15 (i.e. gcd(2n, 30) == 2): t_high + 2 has t_high+2 mod 3 = 2, mod 5 = 2!
    targets = [("high_comet_mult30", t_high), ("low_comet_coprime15", t_high + 2)]

    target_rows = []
    for label, two_n in targets:
        maj_sum = 0.0
        min_sum_signed = 0.0
        min_abs_triangle = 0.0
        maj_diff = 0.0
        min_diff_signed = 0.0
        for k in range(M):
            phase = complex(math.cos(2 * math.pi * k * two_n / M), math.sin(2 * math.pi * k * two_n / M))
            term_sum = (spec[k] * spec[k] * phase).real / M
            term_diff = ((abs(spec[k]) ** 2) * phase).real / M
            if mask[k]:
                maj_sum += term_sum
                maj_diff += term_diff
            else:
                min_sum_signed += term_sum
                min_abs_triangle += (abs(spec[k]) ** 2) / M
                min_diff_signed += term_diff

        exact_g = round(sum_conv[two_n].real)
        assert abs((maj_sum + min_sum_signed) - exact_g) < 1e-4, (
            f"DFT reconstruction mismatch at {two_n}: {maj_sum + min_sum_signed} vs {exact_g}"
        )
        target_rows.append(
            {
                "label": label,
                "two_n": two_n,
                "exact_G_ordered": int(exact_g),
                "major_arc_G": round(maj_sum, 3),
                "minor_arc_G_signed": round(min_sum_signed, 3),
                "minor_arc_triangle_bound": round(min_abs_triangle, 3),
                "triangle_bound_over_major": round(min_abs_triangle / max(1e-9, maj_sum), 3),
                "minor_cancellation_ratio": round(abs(min_sum_signed) / max(1e-9, min_abs_triangle), 6),
                "diff_major_at_target": round(maj_diff, 3),
                "diff_minor_signed_at_target": round(min_diff_signed, 3),
            }
        )

    # Reflection-circulant eigenvalue structure:
    # The Hankel/anti-circulant operator (J * C_f) on symmetric real f has eigenvalues:
    # +|S(k)| and -|S(k)| for conjugate pairs (k, M-k)!
    # Check exact fraction of positive vs negative eigenvalues of (J * C_vec) using FFT pairs:
    # For k in 1..M//2-1, the 2x2 subspace spanned by e^{2pi i k x/M} and e^{-2pi i k x/M}
    # under J*C_vec has eigenvalues +|S(k)| and -|S(k)|!
    pos_eig_energy = abs(spec[0].real) ** 2 + abs(spec[M // 2].real) ** 2
    indefinite_pairs = M // 2 - 1
    neg_eig_mass = sum(abs(spec[k]) for k in range(1, M // 2))
    pos_eig_mass = abs(spec[0].real) + abs(spec[M // 2].real) + neg_eig_mass

    return {
        "N": N,
        "M": M,
        "Q": Q,
        "targets": target_rows,
        "hankel_operator_indefinite_pairs": indefinite_pairs,
        "hankel_pos_L1_eig_mass": round(pos_eig_mass, 2),
        "hankel_neg_L1_eig_mass": round(neg_eig_mass, 2),
        "neg_to_pos_spectral_ratio": round(neg_eig_mass / max(1e-9, pos_eig_mass), 6),
    }


def main() -> None:
    t0 = time.time()
    scales = [16_384, 65_536, 262_144]
    max_n = max(scales)
    print(f"[Exp 25] Sieving primes up to {max_n:,}...", flush=True)
    _, _, _, _, _, primes = build_extended_tables(max_n)

    results = []
    for N in scales:
        print(f"[Exp 25] Analyzing Fourier positivity & Hankel spectrum at N={N:,}...", flush=True)
        res = analyze_sum_vs_diff(N, primes)
        results.append(res)
        for tr in res["targets"]:
            print(
                f"  N={N:,} {tr['label']:20s}: G_ord={tr['exact_G_ordered']}, "
                f"maj={tr['major_arc_G']:.1f}, min_signed={tr['minor_arc_G_signed']:+.1f}, "
                f"triangle_bound={tr['minor_arc_triangle_bound']:.1f} ({tr['triangle_bound_over_major']:.2f}x maj!)",
                flush=True,
            )
        print(
            f"  Hankel neg/pos spectral ratio = {res['neg_to_pos_spectral_ratio']:.6f}",
            flush=True,
        )

    out = {"elapsed_seconds": round(time.time() - t0, 2), "results": results}
    with open(str(__import__("pathlib").Path(__file__).resolve().parent / "exp25_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Exp 25] Saved exp25_results.json in {out['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
