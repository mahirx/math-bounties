"""Exp 22: Why the Circle Method fails even under GRH (Parseval L^2 energy conservation).

Under GRH, major arcs can be pushed to Q ~ N^{1/2 - eps} with half-width Q / (q * N).
Yet Parseval's identity forces:
  integral_0^1 |S(alpha)|^2 d(alpha) = sum_{n <= N} f(n)^2 ~ N / ln(N)  [for 1_P]
                                                      ~ N * ln(N)  [for Lambda].
Because the major arcs occupy total measure O(Q^2 / N) = o(1) and absorb only the singular
series L^2 mass O(N / ln^2 N) [for 1_P] or O(N) [for Lambda], almost 100% of Parseval energy
is trapped on the minor arcs m(Q) — exceeding the pointwise binary Goldbach main term by
a factor ~ ln(N) regardless of GRH!
"""

from __future__ import annotations

import json
import math
import time
from typing import Dict, List

from barrier_lib import build_extended_tables
from info_rigidity_lib import fft_radix2


def grh_major_arc_mask(M: int, N: int, Q: int) -> bytearray:
    """Major arcs M(Q) with standard circle-method half-width Q / (q * N)."""
    mask = bytearray(M)
    for q in range(1, Q + 1):
        half_w = Q / (q * N)
        span = int(math.ceil(half_w * M)) + 1
        for a in range(q):
            if math.gcd(a, q) != 1:
                continue
            center = a / q
            k_center = round(center * M)
            for dk in range(-span, span + 1):
                k = (k_center + dk) % M
                dist = abs(k / M - center)
                dist = min(dist, 1.0 - dist)
                if dist <= half_w + 1e-15:
                    mask[k] = 1
    return mask


def run_scale(N: int, lam: List[float], is_prime: bytearray) -> List[Dict[str, object]]:
    M = 2 * N
    vec_p = [0.0] * M
    vec_lam = [0.0] * M
    for n in range(2, N + 1):
        if is_prime[n]:
            vec_p[n] = 1.0
        vec_lam[n] = lam[n]

    spec_p = fft_radix2(vec_p)
    spec_lam = fft_radix2(vec_lam)

    e_tot_p = sum(abs(v) ** 2 for v in spec_p) / M
    e_tot_lam = sum(abs(v) ** 2 for v in spec_lam) / M

    # Main terms at 2n ~ N (order of magnitude for average singular factor = 1)
    # Unweighted: G(N) ~ C_2 * N / (ln N)^2; Weighted: sum Lambda(p)Lambda(N-p) ~ N
    c2 = 0.6601618158
    main_p = 2.0 * c2 * N / (math.log(N) ** 2)
    main_lam = float(N)

    # Test Q across classic (ln N)^2, N^{1/3}, and GRH-regime N^{0.45}
    q_configs = [
        ("classic_log2", max(3, int(math.log(N) ** 2))),
        ("third_power", max(4, int(N ** (1.0 / 3.0)))),
        ("grh_N_0.45", max(5, int(N ** 0.45))),
    ]

    rows = []
    for label, Q in q_configs:
        mask = grh_major_arc_mask(M, N, Q)
        maj_bins = sum(mask)
        e_maj_p = sum(abs(spec_p[k]) ** 2 for k in range(M) if mask[k]) / M
        e_min_p = e_tot_p - e_maj_p
        e_maj_lam = sum(abs(spec_lam[k]) ** 2 for k in range(M) if mask[k]) / M
        e_min_lam = e_tot_lam - e_maj_lam

        # Also measure maximum minor-arc amplitude |S(alpha)| vs sqrt(N)
        sup_min_p = max(abs(spec_p[k]) for k in range(M) if not mask[k])
        sup_min_lam = max(abs(spec_lam[k]) for k in range(M) if not mask[k])

        rows.append(
            {
                "N": N,
                "M_fft": M,
                "regime": label,
                "Q": Q,
                "major_arc_measure": round(maj_bins / M, 6),
                "unweighted_E_total": round(e_tot_p, 2),
                "unweighted_E_major": round(e_maj_p, 2),
                "unweighted_E_minor": round(e_min_p, 2),
                "unweighted_minor_L2_frac": round(e_min_p / e_tot_p, 6),
                "unweighted_minor_L2_over_main": round(e_min_p / main_p, 4),
                "unweighted_sup_minor_over_sqrtN": round(sup_min_p / math.sqrt(N), 4),
                "weighted_E_total": round(e_tot_lam, 2),
                "weighted_E_major": round(e_maj_lam, 2),
                "weighted_E_minor": round(e_min_lam, 2),
                "weighted_minor_L2_frac": round(e_min_lam / e_tot_lam, 6),
                "weighted_minor_L2_over_main": round(e_min_lam / main_lam, 4),
                "weighted_sup_minor_over_sqrtN": round(sup_min_lam / math.sqrt(N), 4),
            }
        )
    return rows


def main() -> None:
    t0 = time.time()
    scales = [16_384, 65_536, 262_144, 1_048_576]
    max_n = max(scales)
    print(f"[Exp 22] Building arithmetic tables up to {max_n:,}...", flush=True)
    _, _, _, _, lam, primes = build_extended_tables(max_n)
    is_prime = bytearray(max_n + 1)
    for p in primes:
        is_prime[p] = 1

    all_rows = []
    for N in scales:
        print(f"[Exp 22] Running GRH Parseval budget split at N={N:,}...", flush=True)
        rows = run_scale(N, lam, is_prime)
        all_rows.extend(rows)
        for r in rows:
            print(
                f"  N={N:7,d} [{r['regime']:12s} Q={r['Q']:4d}] maj_meas={r['major_arc_measure']:.4f} | "
                f"unw_min_frac={r['unweighted_minor_L2_frac']:.4f} (L2/Main={r['unweighted_minor_L2_over_main']:.2f}x) | "
                f"lam_min_frac={r['weighted_minor_L2_frac']:.4f} (L2/Main={r['weighted_minor_L2_over_main']:.2f}x)",
                flush=True,
            )

    elapsed = round(time.time() - t0, 2)
    out = {"elapsed_seconds": elapsed, "results": all_rows}
    with open(str(__import__("pathlib").Path(__file__).resolve().parent / "exp22_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Exp 22] Saved exp22_results.json in {elapsed}s", flush=True)


if __name__ == "__main__":
    main()
