"""Exp 21: Vaughan's identity, Type-I/Type-II bilinear sums & 2-prime vs 3-prime minor-arc deficit.

Demonstrates why Vinogradov's method (Vaughan's identity + Type-I/Type-II exponential sum bounds)
proves ternary (3-prime) Goldbach unconditionally yet CANNOT prove binary (2-prime) Goldbach:
  1. Decomposes Lambda(n) = T0 + T_I_log + T_I_comb + T_II up to N = 1,048,576 (exact identity).
  2. Computes major- vs minor-arc L^infinity and L^2 norms for each component via FFT (M = 2N).
  3. Compares the Cauchy-Schwarz minor-arc error budget against the 3-prime vs 2-prime main terms.
"""

from __future__ import annotations

import json
import math
import time
from typing import Dict, List

from barrier_lib import (
    build_extended_tables,
    major_arc_mask,
    vaughan_decomposition_exact,
)
from info_rigidity_lib import fft_radix2


def analyze_scale(N: int, mu, lam) -> Dict[str, object]:
    M = 2 * N
    U = int(round(N ** (1.0 / 3.0)))
    V = U
    t0_v = time.time()
    t0, t1, t2, t3 = vaughan_decomposition_exact(N, U, V, mu, lam)
    decomp_time = time.time() - t0_v

    # Verify exact reconstruction
    max_recon_err = max(abs((t0[n] + t1[n] + t2[n] + t3[n]) - lam[n]) for n in range(1, N + 1))

    # Zero-pad to M = 2N and compute FFT of Lambda and each Vaughan piece
    def pad_fft(arr: List[float]) -> List[complex]:
        vec = [0.0] * M
        for i in range(1, N + 1):
            vec[i] = arr[i]
        return fft_radix2(vec)

    spec_lam = pad_fft(lam)
    spec_t1 = pad_fft(t1)
    spec_t2 = pad_fft(t2)
    spec_t3 = pad_fft(t3)

    # Major-arc cutoff Q = max(4, int(log(N)**1.5))
    Q = max(4, int(math.log(N) ** 1.5))
    mask = major_arc_mask(M, Q, width_factor=1.0)
    minor_indices = [k for k in range(M) if not mask[k]]
    major_indices = [k for k in range(M) if mask[k]]

    # L^2 integrals: (1/M) sum |S(k)|^2 = sum |f(n)|^2
    l2_total_lam = sum(abs(spec_lam[k]) ** 2 for k in range(M)) / M
    l2_major_lam = sum(abs(spec_lam[k]) ** 2 for k in major_indices) / M
    l2_minor_lam = sum(abs(spec_lam[k]) ** 2 for k in minor_indices) / M

    # L^infty on minor arcs
    sup_min_lam = max(abs(spec_lam[k]) for k in minor_indices)
    sup_min_t1 = max(abs(spec_t1[k]) for k in minor_indices)
    sup_min_t2 = max(abs(spec_t2[k]) for k in minor_indices)
    sup_min_t3 = max(abs(spec_t3[k]) for k in minor_indices)

    # Exact L^3 minor-arc integral vs Cauchy-Schwarz bound sup|S| * L^2_minor
    l3_minor_actual = sum(abs(spec_lam[k]) ** 3 for k in minor_indices) / M
    l3_minor_cs_bound = sup_min_lam * l2_minor_lam

    # Main terms at n ~ N (for weighted von Mangoldt convolution):
    # 2-prime weighted main term ~ S_2(N) * N (actually (Lambda * Lambda)(N) ~ S_2(N) * N)
    # Wait: S_Lambda(0) ~ N, and sum_{n <= N} Lambda(n)^2 ~ N * ln N!
    # Main term for sum_{p1+p2=2n} Lambda(p1) Lambda(p2) is ~ S_2(2n) * 2n (for 2n ~ N, ~ N).
    # Main term for sum_{p1+p2+p3=N} Lambda(p1) Lambda(p2) Lambda(p3) is ~ S_3(N) * N^2 / 2.
    main_2prime_weighted = float(N)  # average singular factor ~ 1 for 2n ~ N
    main_3prime_weighted = 0.5 * (N ** 2)

    deficit_2prime = l2_minor_lam / main_2prime_weighted
    ratio_3prime_cs = l3_minor_cs_bound / main_3prime_weighted
    ratio_3prime_actual = l3_minor_actual / main_3prime_weighted

    return {
        "N": N,
        "M_fft": M,
        "U_V": U,
        "Q_major": Q,
        "decomp_seconds": round(decomp_time, 3),
        "max_vaughan_recon_err": max_recon_err,
        "major_bins": len(major_indices),
        "minor_bins": len(minor_indices),
        "L2_total_Lambda": round(l2_total_lam, 2),
        "L2_major_Lambda": round(l2_major_lam, 2),
        "L2_minor_Lambda": round(l2_minor_lam, 2),
        "minor_L2_fraction": round(l2_minor_lam / l2_total_lam, 6),
        "sup_minor_Lambda_over_N": round(sup_min_lam / N, 6),
        "sup_minor_TypeI_log_over_N": round(sup_min_t1 / N, 6),
        "sup_minor_TypeI_comb_over_N": round(sup_min_t2 / N, 6),
        "sup_minor_TypeII_over_N": round(sup_min_t3 / N, 6),
        "binary_CS_minor_L2_over_main_term": round(deficit_2prime, 4),
        "binary_deficit_over_lnN": round(deficit_2prime / math.log(N), 4),
        "ternary_CS_bound_over_main_term": round(ratio_3prime_cs, 6),
        "ternary_actual_L3_over_main_term": round(ratio_3prime_actual, 6),
    }


def main() -> None:
    t0 = time.time()
    scales = [16_384, 65_536, 262_144, 524_288]
    max_n = max(scales)
    print(f"[Exp 21] Building tables up to {max_n:,}...", flush=True)
    _, _, _, mu, lam, _ = build_extended_tables(max_n)

    rows = []
    for N in scales:
        print(f"[Exp 21] Analyzing Vaughan decomposition & minor-arc deficit at N={N:,}...", flush=True)
        row = analyze_scale(N, mu, lam)
        rows.append(row)
        print(
            f"  N={N:,} (U=V={row['U_V']}, Q={row['Q_major']}): "
            f"sup_min(Lam)/N={row['sup_minor_Lambda_over_N']:.4f}, "
            f"sup_min(TypeII)/N={row['sup_minor_TypeII_over_N']:.4f}, "
            f"2-prime L2/Main={row['binary_CS_minor_L2_over_main_term']:.2f}x (/{math.log(N):.2f}={row['binary_deficit_over_lnN']:.3f}), "
            f"3-prime CS/Main={row['ternary_CS_bound_over_main_term']:.5f}",
            flush=True,
        )

    elapsed = round(time.time() - t0, 2)
    out = {"elapsed_seconds": elapsed, "scales": rows}
    with open(str(__import__("pathlib").Path(__file__).resolve().parent / "exp21_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Exp 21] Saved exp21_results.json in {elapsed}s", flush=True)


if __name__ == "__main__":
    main()
