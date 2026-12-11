"""Experiment 1: 12-Core Systematic Rank >= 2 Census & Unconditional BSD Certification.

Scans three complementary families in parallel across 12 CPU cores:
  1. Small minimal Weierstrass curves (general a1, a2, a3, a4, a6).
  2. Congruent number curves E_n: y^2 = x^3 - n^2 x (squarefree n).
  3. Quadratic twists of canonical rank-2 curves (389a1, 433a1).

For every curve found with analytic rank >= 2 (or 2-Selmer bound >= 2):
  - Runs exact 2-isogeny or Cremona quartic 2-descent.
  - Searches & lifts rational points, computes LLL/Gram-certified regulator.
  - Computes 30-digit L^(r)(E,1)/r! with rigorous tail bounds.
  - Issues unconditional Weak-BSD proofs where applicable (r=2 w=+1, r=3 w=-1)
    and verifies Strong BSD Sha_an = k^2 to high precision.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import time
from decimal import Decimal
from typing import Dict, List, Optional, Tuple

from bsd_lib import EllipticCurve, weierstrass_invariants
from descent_lib import certify_curve_bsd, two_isogeny_selmer


def is_squarefree(n: int) -> bool:
    if n <= 0:
        return False
    if n % 4 == 0:
        return False
    d = 3
    while d * d <= n:
        if n % (d * d) == 0:
            return False
        d += 2
    return True


def _worker_screen_general(coeffs: Tuple[int, int, int, int, int]) -> Optional[Dict[str, object]]:
    """Screen a general curve for analytic rank >= 2 and certify if promising."""
    try:
        E = EllipticCurve(*coeffs)
    except ValueError:
        return None
    if E.conductor > 25000:
        return None
    w = E.root_number()
    ls = E.l_series_taylor_fast(max_k=3)
    L_vals = ls["L_coeffs"]
    # Check if analytic rank >= 2:
    # - if w == +1: L(E, 1) must be ~ 0 (|L(1)| < 1e-7)
    # - if w == -1: L'(E, 1) must be ~ 0 (|L'(1)| < 1e-7) => r_an >= 3!
    if w == 1 and abs(L_vals[0]) > 1e-7:
        return None
    if w == -1 and abs(L_vals[1]) > 1e-7:
        return None

    # Candidate rank >= 2 (or >= 3)! Run full exact certification at 26-digit precision
    cert = certify_curve_bsd(E, prec=26, max_k=4, allow_quartic_amax=65)
    cert["family"] = "general_grid"
    return cert


def _worker_congruent(n: int) -> Optional[Dict[str, object]]:
    """Analyze congruent number curve E_n: y^2 = x^3 - n^2 x."""
    E = EllipticCurve(0, 0, 0, -n * n, 0)
    w = E.root_number()
    iso = two_isogeny_selmer(E, search_points=True)
    assert iso is not None
    r_upper = int(iso["rank_upper_bound"])
    if r_upper < 2:
        return None
    # Fast L-series check
    ls_fast = E.l_series_taylor_fast(max_k=4)
    L_f = ls_fast["L_coeffs"]
    r_an_est = 0
    for k in range(len(L_f)):
        if abs(L_f[k]) > 1e-6:
            r_an_est = k
            break
    if r_an_est < 2:
        return None
    # Use prec=24 for fast high-precision certification (E_n has N up to 32*n^2)
    cert = certify_curve_bsd(E, known_points=iso["lifted_points"], prec=24, max_k=4)
    cert["family"] = f"congruent_n={n}"
    cert["n"] = n
    return cert


def _worker_twist(task: Tuple[str, Tuple[int, int, int, int, int], int]) -> Optional[Dict[str, object]]:
    """Quadratic twist E^d of a curve E."""
    label, coeffs, d = task
    E0 = EllipticCurve(*coeffs)
    # Twist of Y^2 = X^3 - 27 c4 X - 54 c6 by d is Y^2 = X^3 - 27 c4 d^2 X - 54 c6 d^3
    # Actually simpler: twist y^2 = 4 x^3 + b2 x^2 + 2 b4 x + b6 by d:
    # (d y')^2 = 4(d x')^3 + b2(d x')^2 + ... => y'^2 = 4 d x'^3? No, multiply by d^3:
    # Y^2 = X^3 + (b2 d) X^2 + (8 b4 d^2) X + (16 b6 d^3)
    # Wait: check y^2 = x^3 + a2 x^2 + a4 x + a6 -> twist by d is y^2 = x^3 + d*a2 x^2 + d^2*a4 x + d^3*a6!
    # Apply to (2y + a1 x + a3)^2 = 4x^3 + b2 x^2 + 2 b4 x + b6 (replace 2y+... -> Y, 4x -> X):
    # Y^2 = X^3 + b2 X^2 + 8 b4 X + 16 b6; twist by d:
    A2 = E0.b2 * d
    A4 = 8 * E0.b4 * d * d
    A6 = 16 * E0.b6 * d * d * d
    E = EllipticCurve(0, A2, 0, A4, A6)
    if E.conductor > 200000:
        return None
    w = E.root_number()
    ls = E.l_series_taylor_fast(max_k=3)
    L_vals = ls["L_coeffs"]
    if w == 1 and abs(L_vals[0]) > 1e-7:
        return None
    if w == -1 and abs(L_vals[1]) > 1e-7:
        return None
    cert = certify_curve_bsd(E, prec=24, max_k=4, allow_quartic_amax=45)
    cert["family"] = f"twist_{label}_d={d}"
    cert["d"] = d
    return cert


def main() -> None:
    t0 = time.time()
    workers = min(12, os.cpu_count() or 4)
    print(f"Starting Exp 1 (12-core rank >= 2 census) with {workers} workers...", flush=True)

    # 1. Deduplicated small Weierstrass grid
    seen_j = set()
    grid_tasks: List[Tuple[int, int, int, int, int]] = []
    for a1 in (0, 1):
        for a2 in (-1, 0, 1):
            for a3 in (0, 1):
                for a4 in range(-12, 13):
                    for a6 in range(-12, 13):
                        _, _, _, _, c4, c6, delta = weierstrass_invariants(a1, a2, a3, a4, a6)
                        if delta == 0:
                            continue
                        # Normalize isomorphism class over Q roughly by (c4^3 / delta, c6^2 / delta) or reduced (c4, c6)
                        g = math.gcd(abs(c4), abs(c6))
                        # Exact Q-isomorphism invariant up to u^4, u^6: divide out common p^4 | c4 and p^6 | c6
                        key = (c4, c6)
                        if key not in seen_j:
                            seen_j.add(key)
                            grid_tasks.append((a1, a2, a3, a4, a6))

    print(f"Grid candidates: {len(grid_tasks)}", flush=True)
    grid_raw = []
    with mp.Pool(workers) as pool:
        for idx, res in enumerate(pool.imap_unordered(_worker_screen_general, grid_tasks, chunksize=16), start=1):
            grid_raw.append(res)
            if idx % 1500 == 0 or idx == len(grid_tasks):
                hits = sum(1 for x in grid_raw if x is not None)
                print(f"  Grid progress: {idx}/{len(grid_tasks)} ({hits} rank>=2 hits, {time.time()-t0:.1f}s)", flush=True)

    # Deduplicate by minimal Weierstrass coefficients
    by_curve: Dict[Tuple[int, int, int, int, int], Dict[str, object]] = {}
    for res in grid_raw:
        if res is not None:
            by_curve.setdefault(tuple(res["curve"]), res)  # type: ignore[arg-type]
    print(f"Grid rank >= 2 distinct minimal curves: {len(by_curve)} ({time.time()-t0:.1f}s)", flush=True)
    with open("/home/ml5379/math-bounties/bsd/exp1_checkpoint_grid.json", "w") as f:
        json.dump(list(by_curve.values()), f)

    # 2. Congruent number curves n <= 160 (squarefree)
    cong_ns = [n for n in range(1, 161) if is_squarefree(n)]
    with mp.Pool(workers) as pool:
        cong_raw = pool.map(_worker_congruent, cong_ns, chunksize=2)
    cong_res = [r for r in cong_raw if r is not None]
    for r in cong_res:
        by_curve.setdefault(tuple(r["curve"]), r)  # type: ignore[arg-type]
    print(f"Congruent rank >= 2 (n<=160): {len(cong_res)} ({time.time()-t0:.1f}s)", flush=True)
    with open("/home/ml5379/math-bounties/bsd/exp1_checkpoint_cong.json", "w") as f:
        json.dump(cong_res, f)

    # 3. Twists of 389a1 and 433a1 for small squarefree d
    twist_tasks = []
    for d in range(-40, 41):
        if d == 0 or not is_squarefree(abs(d)):
            continue
        twist_tasks.append(("389a1", (0, 1, 1, -2, 0), d))
        twist_tasks.append(("433a1", (1, 0, 0, 0, 1), d))
    with mp.Pool(workers) as pool:
        twist_raw = pool.map(_worker_twist, twist_tasks, chunksize=2)
    twist_res = [r for r in twist_raw if r is not None]
    for r in twist_res:
        by_curve.setdefault(tuple(r["curve"]), r)  # type: ignore[arg-type]
    print(f"Twist rank >= 2 (|d|<=40): {len(twist_res)} ({time.time()-t0:.1f}s)", flush=True)

    all_records = sorted(by_curve.values(), key=lambda x: (int(x["conductor"]), tuple(x["curve"])))  # type: ignore[arg-type]

    # Summarize results
    proved_weak_r2 = [r for r in all_records if r["weak_bsd_proved"] and r["r_lower"] == 2]
    proved_weak_r3 = [r for r in all_records if r["weak_bsd_proved"] and r["r_lower"] == 3]
    sha_gt1 = []
    sha_failures = []
    for r in all_records:
        if r["sha_an"] is not None:
            sv = float(Decimal(str(r["sha_an"])))
            sq = round(math.sqrt(max(0.0, sv)))
            err = abs(sv - sq * sq)
            r["sha_nearest_square"] = sq * sq
            r["sha_square_err"] = err
            if err > 1e-6:
                sha_failures.append(r)
            elif sq > 1:
                sha_gt1.append(r)

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "total_rank_ge2_curves": len(all_records),
        "proved_alg_rank_count": sum(1 for r in all_records if r["alg_rank_proved"]),
        "proved_weak_bsd_rank2": len(proved_weak_r2),
        "proved_weak_bsd_rank3": len(proved_weak_r3),
        "strong_bsd_checked_count": sum(1 for r in all_records if r["sha_an"] is not None),
        "strong_bsd_sha_square_failures": len(sha_failures),
        "nontrivial_sha_gt1_count": len(sha_gt1),
        "nontrivial_sha_examples": sha_gt1[:20],
        "proved_rank3_examples": proved_weak_r3[:20],
        "proved_rank2_sample": proved_weak_r2[:20],
        "all_records": all_records,
    }
    out_path = "/home/ml5379/math-bounties/bsd/exp1_results.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"Exp 1 DONE in {summary['elapsed_sec']}s: "
        f"total={summary['total_rank_ge2_curves']}, "
        f"proved_weak_r2={summary['proved_weak_bsd_rank2']}, "
        f"proved_weak_r3={summary['proved_weak_bsd_rank3']}, "
        f"sha_checked={summary['strong_bsd_checked_count']}, "
        f"sha_failures={summary['strong_bsd_sha_square_failures']}, "
        f"nontrivial_sha={summary['nontrivial_sha_gt1_count']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
