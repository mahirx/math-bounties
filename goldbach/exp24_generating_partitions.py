"""Exp 24: Generating functions, Rademacher modular-form barrier & Pólya-Carlson natural boundary.

For ordinary integer partitions p(n), the generating function prod(1 - z^m)^{-1} is a weight -1/2
modular form with exact SL_2(Z) transformation laws at every cusp e^{2*pi*i*a/q}, enabling
Hardy-Ramanujan-Rademacher's convergent asymptotic series.

For Goldbach, P(z) = sum_{p} z^p has integer coefficients and radius of convergence 1, so by
Pólya-Carlson it has |z|=1 as a NATURAL BOUNDARY (cannot analytically continue past |z|=1)
and possesses ZERO modular symmetry. Instead, P(r * e^{2*pi*i*a/q}) blows up as
mu(q)/phi(q) * 1/((1-r)*ln(1/(1-r))) at EVERY rational cusp a/q, creating an everywhere-dense
fractal wall of singularities that prevents Rademacher/contour proofs.
"""

from __future__ import annotations

import json
import math
import time
from typing import Dict, List

from barrier_lib import build_extended_tables, eval_prime_power_series


def main() -> None:
    t0 = time.time()
    limit = 200_000
    print(f"[Exp 24] Sieving primes up to {limit:,}...", flush=True)
    _, _, _, mu, _, primes = build_extended_tables(limit)

    # Part A: Evaluate P(r * e^{2*pi*i*theta}) as r -> 1^- at rational cusps vs golden ratio
    phi_golden = (math.sqrt(5.0) - 1.0) / 2.0
    thetas = [
        ("0/1 (q=1)", 0.0, 1),
        ("1/2 (q=2)", 0.5, 2),
        ("1/3 (q=3)", 1.0 / 3.0, 3),
        ("1/4 (q=4, mu=0)", 0.25, 4),
        ("1/5 (q=5)", 0.2, 5),
        ("1/6 (q=6)", 1.0 / 6.0, 6),
        ("1/7 (q=7)", 1.0 / 7.0, 7),
        ("1/12 (q=12, mu=0)", 1.0 / 12.0, 12),
        ("1/30 (q=30)", 1.0 / 30.0, 30),
        ("golden_ratio", phi_golden, 0),
        ("sqrt(2)-1", math.sqrt(2.0) - 1.0, 0),
    ]

    radii = [0.99, 0.999, 0.9997]
    cusp_rows = []
    for r in radii:
        # Compare against leading PNT cusp formula: mu(q)/phi(q) * li(1/(1-r)) ~ (mu(q)/phi(q)) * (1/((1-r)*ln(1/(1-r))))
        eps = 1.0 - r
        base_scale = 1.0 / (eps * math.log(1.0 / eps))
        for label, theta, q in thetas:
            val = eval_prime_power_series(primes, r, theta)
            if q > 0:
                phi_q = sum(1 for a in range(1, q + 1) if math.gcd(a, q) == 1)
                pred_factor = mu[q] / phi_q
            else:
                pred_factor = 0.0
            cusp_rows.append(
                {
                    "r": r,
                    "theta_label": label,
                    "q": q,
                    "abs_P_over_base_scale": round(abs(val) / base_scale, 5),
                    "real_P_over_base_scale": round(val.real / base_scale, 5),
                    "predicted_mu_over_phi": round(pred_factor, 5),
                }
            )
            print(
                f"  r={r:.4f} {label:20s}: P/scale={val.real/base_scale:+.4f} (pred={pred_factor:+.4f}), |P|/scale={abs(val)/base_scale:.4f}",
                flush=True,
            )

    # Part B: Compare prime partition counts vs Goldbach counts (why generating function P(z)^2
    # cannot use modular transformation laws like ordinary partition Q(z) = prod(1-z^m)^{-1})
    # Compute exact G_ord(2n) for 2n in [10, 10000] vs ordinary partition growth
    is_p = bytearray(20_001)
    for p in primes:
        if p <= 20_000:
            is_p[p] = 1

    # Check fractal variation of |P(r * e^{2*pi*i*theta})| along 1000 points at r=0.999
    # Count local peaks exceeding 5x the irrational golden-ratio floor
    r_scan = 0.999
    golden_amp = abs(eval_prime_power_series(primes, r_scan, phi_golden))
    n_grid = 1000
    amps = [abs(eval_prime_power_series(primes, r_scan, k / n_grid)) for k in range(n_grid)]
    peaks_gt_3x = sum(1 for a in amps if a > 3.0 * golden_amp)
    peaks_gt_10x = sum(1 for a in amps if a > 10.0 * golden_amp)

    out = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "cusp_evaluations": cusp_rows,
        "natural_boundary_scan_r_0.999": {
            "grid_points": n_grid,
            "golden_ratio_amp": round(golden_amp, 4),
            "max_amp_at_0": round(amps[0], 4),
            "median_amp": round(sorted(amps)[n_grid // 2], 4),
            "points_gt_3x_golden": peaks_gt_3x,
            "points_gt_10x_golden": peaks_gt_10x,
        },
    }
    with open(str(__import__("pathlib").Path(__file__).resolve().parent / "exp24_results.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[Exp 24] Saved exp24_results.json in {out['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
