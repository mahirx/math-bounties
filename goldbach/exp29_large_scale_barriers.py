"""Exp 29: Large-scale barrier stress tests (10M Selberg parity, 4.19M GRH Parseval, 2.09M Hankel).

Pushes the core failure-proof measurements up by 4x-8x to verify asymptotic stability:
  1. Selberg parity-flipped w_+(a) = 1 + lambda(a) at 2n = 10,000,000 (theta = 1/3, 1/2).
  2. GRH Parseval minor-arc L^2 budget at N = 4,194,304 (M = 2^23 FFT).
  3. Hankel sum-vs-difference triangle deficit at N = 1,048,576 (M = 2^21 FFT).
"""

from __future__ import annotations

import json
import math
import time
from typing import Dict, List

from barrier_lib import build_extended_tables, major_arc_mask
from exp19_weak_arithmetic_models import _selberg_parity_worker
import exp19_weak_arithmetic_models as exp19_mod
from exp22_grh_circle_exceptional import grh_major_arc_mask
from info_rigidity_lib import fft_radix2


def main() -> None:
    t0 = time.time()
    max_n = 10_000_000
    print(f"[Exp 29] Building arithmetic tables up to {max_n:,}...", flush=True)
    _, omega, _, _, lam, primes = build_extended_tables(max_n)

    # 1. Selberg parity-flipped w_+ at 2n = 5,000,000 and 10,000,000
    exp19_mod._OMEGA = omega
    exp19_mod._PRIMES = primes
    selberg_rows = []
    for two_n in [5_000_000, 9_999_998]:
        for theta in [1.0 / 3.0, 0.5]:
            row = _selberg_parity_worker((two_n, theta))
            selberg_rows.append(row)
            print(
                f"  [Selberg 10M] 2n={two_n:,} theta={theta:.3f} (D={row['D']:,}): "
                f"G_true={row['true_goldbach_G']:,}, w+_primes={row['w_plus_prime_mass']}, "
                f"BV_rel_err={row['mean_bv_relative_discrepancy']:.6f}",
                flush=True,
            )

    # 2. GRH Parseval at N = 4,194,304 (M = 2^23) - single Lambda & 1_P pass
    N_grh = 4_194_304
    M_grh = 2 * N_grh
    print(f"[Exp 29] Running M=2^23 ({M_grh:,}) FFT for GRH Parseval budget at N={N_grh:,}...", flush=True)
    is_p = bytearray(N_grh + 1)
    for p in primes:
        if p <= N_grh:
            is_p[p] = 1
    vec_p = [0.0] * M_grh
    vec_lam = [0.0] * M_grh
    for n in range(2, N_grh + 1):
        if is_p[n]:
            vec_p[n] = 1.0
        vec_lam[n] = lam[n]

    spec_p = fft_radix2(vec_p)
    del vec_p
    spec_lam = fft_radix2(vec_lam)
    del vec_lam

    e_tot_p = sum(abs(v) ** 2 for v in spec_p) / M_grh
    e_tot_lam = sum(abs(v) ** 2 for v in spec_lam) / M_grh
    c2 = 0.6601618158
    main_p = 2.0 * c2 * N_grh / (math.log(N_grh) ** 2)
    main_lam = float(N_grh)

    grh_rows = []
    for label, Q in [
        ("classic_log2", int(math.log(N_grh) ** 2)),
        ("third_power", int(N_grh ** (1.0 / 3.0))),
        ("grh_N_0.45", int(N_grh ** 0.45)),
    ]:
        mask = grh_major_arc_mask(M_grh, N_grh, Q)
        maj_bins = sum(mask)
        e_maj_p = sum(abs(spec_p[k]) ** 2 for k in range(M_grh) if mask[k]) / M_grh
        e_min_p = e_tot_p - e_maj_p
        e_maj_lam = sum(abs(spec_lam[k]) ** 2 for k in range(M_grh) if mask[k]) / M_grh
        e_min_lam = e_tot_lam - e_maj_lam
        grh_rows.append(
            {
                "N": N_grh,
                "M_fft": M_grh,
                "regime": label,
                "Q": Q,
                "major_arc_measure": round(maj_bins / M_grh, 6),
                "unweighted_minor_L2_frac": round(e_min_p / e_tot_p, 6),
                "unweighted_minor_L2_over_main": round(e_min_p / main_p, 4),
                "weighted_minor_L2_frac": round(e_min_lam / e_tot_lam, 6),
                "weighted_minor_L2_over_main": round(e_min_lam / main_lam, 4),
            }
        )
        print(
            f"  [GRH 4.19M {label}] Q={Q}: unw_L2/Main={e_min_p/main_p:.2f}x, lam_L2/Main={e_min_lam/main_lam:.2f}x",
            flush=True,
        )

    del spec_p, spec_lam

    # 3. Hankel triangle deficit at N = 1,048,576 (M = 2^21)
    N_h = 1_048_576
    M_h = 2 * N_h
    print(f"[Exp 29] Running M=2^21 ({M_h:,}) Hankel sum-vs-diff check at N={N_h:,}...", flush=True)
    vec_h = [0.0] * M_h
    for p in primes:
        if 3 <= p <= N_h:
            vec_h[p] = 1.0
    spec_h = fft_radix2(vec_h)
    Q_h = max(4, int(math.log(N_h) ** 1.5))
    mask_h = major_arc_mask(M_h, Q_h, width_factor=1.0)
    hankel_rows = []
    for label, two_n in [("high_comet_mult30", 1_048_560), ("low_comet_coprime15", 1_048_562)]:
        maj_s = 0.0
        min_s = 0.0
        tri_b = 0.0
        for k in range(M_h):
            phase = complex(math.cos(2 * math.pi * k * two_n / M_h), math.sin(2 * math.pi * k * two_n / M_h))
            term = (spec_h[k] * spec_h[k] * phase).real / M_h
            if mask_h[k]:
                maj_s += term
            else:
                min_s += term
                tri_b += (abs(spec_h[k]) ** 2) / M_h
        hankel_rows.append(
            {
                "label": label,
                "two_n": two_n,
                "G_ordered_exact": round(maj_s + min_s),
                "major_arc": round(maj_s, 2),
                "minor_signed": round(min_s, 2),
                "minor_triangle_bound": round(tri_b, 2),
                "triangle_over_major": round(tri_b / maj_s, 3),
            }
        )
        print(
            f"  [Hankel 1M] {label}: G_ord={round(maj_s+min_s)}, maj={maj_s:.1f}, "
            f"tri={tri_b:.1f} ({tri_b/maj_s:.2f}x maj)",
            flush=True,
        )

    out = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "selberg_10m": selberg_rows,
        "grh_parseval_4m": grh_rows,
        "hankel_1m": hankel_rows,
    }
    with open(str(__import__("pathlib").Path(__file__).resolve().parent / "exp29_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Exp 29] Saved exp29_results.json in {out['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
