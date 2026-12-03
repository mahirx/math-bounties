"""Exp 31: Why RH + pair correlation gives short-interval Goldbach averages but stalls pointwise (H=1).

Reconstructs the Goldbach von Mangoldt convolution (Lambda_K * Lambda_K)(2n) from up to ~22,489
Riemann zeta zeros across N_max = 3,000, comparing:
  - Pointwise error (H = 1) vs short-interval averaged error (H = 5, 20, 50 consecutive evens)
    in [1,000, 3,000].
Demonstrates how sub-Nyquist zeta-zero oscillations cancel under short-interval averaging
(the Goldston / Languasco-Perelli-Zaccagnini RH + pair-correlation regime) while leaving
pointwise H=1 instability unresolved unless gamma_max >> pi * 2n.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import time
from typing import Dict, List

import exp14_zeta_zeros_explicit as exp14_mod
from exp14_zeta_zeros_explicit import _find_zeros_in_band, _recon_m_chunk
from info_rigidity_lib import build_arithmetic_tables


def main() -> None:
    t0 = time.time()
    t_start = 12.0
    t_end = 20000.0
    n_bands = 144
    band_w = (t_end - t_start) / n_bands
    bands = [(t_start + i * band_w, t_start + (i + 1) * band_w, 0.06) for i in range(n_bands)]

    ctx = mp.get_context("fork")
    all_zeros: List[float] = []
    with ctx.Pool(processes=12) as pool:
        for zs in pool.map(_find_zeros_in_band, bands):
            all_zeros.extend(zs)
    all_zeros.sort()
    dedup: List[float] = []
    for z in all_zeros:
        if not dedup or z - dedup[-1] > 1e-5:
            dedup.append(z)
    all_zeros = dedup

    N_max = 3_000
    _, _, _, primes = build_arithmetic_tables(N_max)
    lam_exact = [0.0] * (N_max + 1)
    for p in primes:
        pk = p
        ln_p = math.log(p)
        while pk <= N_max:
            lam_exact[pk] = ln_p
            pk *= p

    k_levels = [500, 2000, 6000, 14000, len(all_zeros)]
    exp14_mod._ALL_ZEROS = all_zeros
    exp14_mod._K_LEVELS = k_levels

    chunks = [(lo_m, min(N_max, lo_m + 50)) for lo_m in range(2, N_max, 50)]
    lam_spec = {k: [0.0] * (N_max + 1) for k in k_levels}
    with ctx.Pool(processes=12) as pool:
        for chunk_res in pool.map(_recon_m_chunk, chunks):
            for m, vals in chunk_res:
                for k_val, v in zip(k_levels, vals):
                    lam_spec[k_val][m] = v

    # Exact and spectral convolutions on all even 2n in [1000, 3000]
    evens = list(range(1000, N_max + 1, 2))
    exact_g = {}
    for two_n in evens:
        exact_g[two_n] = sum(lam_exact[m] * lam_exact[two_n - m] for m in range(2, two_n - 1))

    rows = []
    for k_val in k_levels:
        arr = lam_spec[k_val]
        spec_g = [
            sum(arr[m] * arr[two_n - m] for m in range(2, two_n - 1)) for two_n in evens
        ]
        ex_list = [exact_g[two_n] for two_n in evens]

        # Compare relative RMSE across window sizes H in [1, 5, 20, 50]
        h_stats = {}
        for H in [1, 5, 20, 50]:
            sq_errs = []
            sq_refs = []
            for idx in range(0, len(evens) - H + 1, max(1, H // 2)):
                avg_ex = sum(ex_list[idx : idx + H]) / H
                avg_sp = sum(spec_g[idx : idx + H]) / H
                sq_errs.append((avg_sp - avg_ex) ** 2)
                sq_refs.append(avg_ex ** 2)
            rel_rmse = math.sqrt(sum(sq_errs) / max(1e-12, sum(sq_refs)))
            h_stats[f"H_{H}"] = round(rel_rmse, 5)

        rows.append(
            {
                "K_zeros": k_val,
                "gamma_max": round(all_zeros[k_val - 1], 2),
                "nyquist_ratio_gamma_over_pi_3000": round(all_zeros[k_val - 1] / (math.pi * N_max), 4),
                "rel_RMSE_by_interval_H": h_stats,
            }
        )
        print(
            f"  K={k_val:5d} (gamma_max={all_zeros[k_val-1]:8.1f}, nyq={rows[-1]['nyquist_ratio_gamma_over_pi_3000']:.3f}): "
            f"H=1 rel_RMSE={h_stats['H_1']:.4f} -> H=5:{h_stats['H_5']:.4f} -> H=20:{h_stats['H_20']:.4f} -> H=50:{h_stats['H_50']:.4f}",
            flush=True,
        )

    out = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "zeros_computed": len(all_zeros),
        "range_two_n": [1000, N_max],
        "results": rows,
    }
    with open(str(__import__("pathlib").Path(__file__).resolve().parent / "exp31_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Exp 31] Saved exp31_results.json in {out['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
