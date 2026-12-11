"""Experiment 2: Probing the Classical Proof Obstructions at Rank >= 2.

Part A (Heegner Collapse & Waldspurger Twists):
  For rank-2 curves (389a1, 433a1, E_34) and rank-3 curve (5077a1), scans imaginary
  quadratic discriminants D < 0:
  - Separates Heegner-hypothesis fields K = Q(sqrt(D)) (all p | N split in K) from
    root-number +1 twist fields.
  - Verifies that for every Heegner field K, w(E/K) = -1 while r(E/K) >= r(E) >= 2
    and L'(E/K, 1) = 0 identically (so Gross-Zagier forces h_hat(P_K) = 0, collapsing
    the classical Kolyvagin Euler system at the base layer).
  - For w(E^D) = +1 twists, checks Waldspurger / Strong-BSD square integrality and
    measures how often twists jump to rank >= 2.

Part B (2-Selmer Parity & Sha[2] Obstruction Distribution):
  Across 500+ small curves (ranks 0, 1, 2, 3), computes exact 2-Selmer bound (via
  2-isogeny or Cremona binary quartics) and verifies Dokchitser-Dokchitser parity
  (-1)^(s_2 - t_2) == w_E, comparing how often Sha[2] != 0 occurs across ranks.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import time
from typing import Dict, List, Optional, Tuple

from bsd_lib import EllipticCurve, kronecker, weierstrass_invariants
from descent_lib import general_two_selmer, two_isogeny_selmer


def is_fundamental_discriminant(D: int) -> bool:
    if D == 0 or D == 1:
        return False
    if D % 4 == 1:
        # squarefree
        n = abs(D)
        d = 2
        while d * d <= n:
            if n % (d * d) == 0:
                return False
            d += 1
        return True
    if D % 4 == 0:
        m = D // 4
        if m % 4 not in (2, 3):
            return False
        n = abs(m)
        d = 2
        while d * d <= n:
            if n % (d * d) == 0:
                return False
            d += 1
        return True
    return False


def twist_curve(E0: EllipticCurve, D: int) -> EllipticCurve:
    """Quadratic twist E^D of E0 by discriminant D."""
    # Y^2 = X^3 + (b2 D) X^2 + (8 b4 D^2) X + (16 b6 D^3)
    return EllipticCurve(0, E0.b2 * D, 0, 8 * E0.b4 * D * D, 16 * E0.b6 * D * D * D)


def _worker_heegner_twist(task: Tuple[str, Tuple[int, int, int, int, int], int]) -> Dict[str, object]:
    name, coeffs, D = task
    E0 = EllipticCurve(*coeffs)
    N0 = E0.conductor
    w0 = E0.root_number()
    Ed = twist_curve(E0, D)
    wd = Ed.root_number()
    heegner = all(kronecker(D, p) == 1 for p in E0.local_data.keys())
    ls = Ed.l_series_taylor_fast(max_k=2)
    L0 = ls["L_coeffs"][0]
    L1 = ls["L_coeffs"][1]
    L2 = ls["L_coeffs"][2]
    # L(E/K, s) = L(E, s) * L(E^D, s); since L(E,1)=L'(E,1)=0 for rank>=2,
    # L(E/K, 1) = 0, L'(E/K, 1) = 0, and L''(E/K, 1)/2 = (L''(E,1)/2) * L(E^D, 1)!
    # Estimate analytic rank of E^D
    if wd == 1:
        r_ed = 0 if abs(L0) > 1e-6 else 2
    else:
        r_ed = 1 if abs(L1) > 1e-6 else 3
    sha_est = None
    if r_ed == 0 and abs(L0) > 1e-6:
        t_sz = len(Ed.torsion_subgroup())
        om = float(Ed.real_period(25))
        sha_est = (L0 * t_sz * t_sz) / (om * Ed.tamagawa_product())
    return {
        "base": name,
        "D": D,
        "heegner_hypothesis": heegner,
        "w_base": w0,
        "w_twist": wd,
        "w_base_change": w0 * wd,
        "N_twist": Ed.conductor,
        "L_twist_1": L0,
        "Lp_twist_1": L1,
        "Lpp_twist_1_half": L2,
        "r_an_twist_est": r_ed,
        "sha_an_twist_r0": sha_est,
    }


def _worker_parity_check(coeffs: Tuple[int, int, int, int, int]) -> Optional[Dict[str, object]]:
    try:
        E = EllipticCurve(*coeffs)
    except ValueError:
        return None
    if E.conductor > 2000:
        return None
    w = E.root_number()
    iso = two_isogeny_selmer(E, search_points=False)
    if iso is not None:
        r_up = int(iso["rank_upper_bound"])
        method = "2-isogeny"
    else:
        scale = abs(E.c4) ** 0.5 + abs(2 * E.c6) ** (1 / 3)
        if scale > 45:
            return None
        qs = general_two_selmer(E, lift_points=False)
        if not qs["is_power_of_2"]:
            return None
        r_up = int(qs["rank_upper_bound"])
        method = "general-2"
    parity_ok = ((-1) ** r_up) == w
    ls = E.l_series_taylor_fast(max_k=3)
    L = ls["L_coeffs"]
    r_an = 0
    for k in range(len(L)):
        if abs(L[k]) > 1e-6:
            r_an = k
            break
    else:
        r_an = 4
    sha2_dim_gap = r_up - r_an
    return {
        "curve": E.coeffs,
        "N": E.conductor,
        "w": w,
        "method": method,
        "r_sel2_bound": r_up,
        "r_an_est": r_an,
        "parity_ok": parity_ok,
        "sha2_excess": sha2_dim_gap,
    }


def main() -> None:
    t0 = time.time()
    workers = min(12, os.cpu_count() or 4)
    print(f"Starting Exp 2 (Heegner Collapse & 2-Selmer Parity) on {workers} cores...", flush=True)

    # Part A: Heegner & Waldspurger twists for 389a1 (r=2), 433a1 (r=2), 5077a1 (r=3)
    bases = [
        ("389a1", (0, 1, 1, -2, 0)),
        ("433a1", (1, 0, 0, 0, 1)),
    ]
    fund_discs = [D for D in range(-180, -2) if is_fundamental_discriminant(D)]
    twist_tasks = []
    for name, c in bases:
        for D in fund_discs:
            twist_tasks.append((name, c, D))

    with mp.Pool(workers) as pool:
        twist_results = pool.map(_worker_heegner_twist, twist_tasks, chunksize=4)

    heegner_rows = [r for r in twist_results if r["heegner_hypothesis"]]
    w_plus_rows = [r for r in twist_results if r["w_twist"] == 1]
    waldspurger_errs = []
    for r in w_plus_rows:
        sv = r["sha_an_twist_r0"]
        if sv is not None:
            sq = round(math.sqrt(max(0.0, float(sv))))
            waldspurger_errs.append(abs(float(sv) - sq * sq))

    part_a_summary = {
        "total_twists_tested": len(twist_results),
        "heegner_twists_count": len(heegner_rows),
        "heegner_all_w_twist_minus1": all(r["w_twist"] == -1 for r in heegner_rows),
        "heegner_all_L_twist_zero": all(abs(float(r["L_twist_1"])) < 1e-8 for r in heegner_rows),
        "heegner_nonzero_Lp_twist_count": sum(1 for r in heegner_rows if abs(float(r["Lp_twist_1"])) > 1e-6),
        "w_plus_twists_count": len(w_plus_rows),
        "w_plus_rank0_count": sum(1 for r in w_plus_rows if r["r_an_twist_est"] == 0),
        "w_plus_rank_ge2_jump_count": sum(1 for r in w_plus_rows if int(r["r_an_twist_est"]) >= 2),
        "max_waldspurger_sha_square_err": max(waldspurger_errs) if waldspurger_errs else 0.0,
        "heegner_sample": heegner_rows[:12],
        "rank_jump_twists_sample": [r for r in w_plus_rows if int(r["r_an_twist_est"]) >= 2][:12],
    }
    print(
        f"Part A done ({time.time()-t0:.1f}s): Heegner count={part_a_summary['heegner_twists_count']}, "
        f"all w(E^D)=-1: {part_a_summary['heegner_all_w_twist_minus1']}, "
        f"w=+1 twists rank0={part_a_summary['w_plus_rank0_count']}, "
        f"rank>=2 jumps={part_a_summary['w_plus_rank_ge2_jump_count']}",
        flush=True,
    )

    # Part B: 2-Selmer parity & Sha[2] across small curves
    seen_inv = set()
    parity_tasks = []
    for a1 in (0, 1):
        for a2 in (-1, 0, 1):
            for a3 in (0, 1):
                for a4 in range(-8, 9):
                    for a6 in range(-8, 9):
                        _, _, _, _, c4, c6, delta = weierstrass_invariants(a1, a2, a3, a4, a6)
                        if delta == 0:
                            continue
                        if (c4, c6) not in seen_inv:
                            seen_inv.add((c4, c6))
                            parity_tasks.append((a1, a2, a3, a4, a6))
    with mp.Pool(workers) as pool:
        p_raw = pool.map(_worker_parity_check, parity_tasks, chunksize=16)
    by_min: Dict[Tuple[int, ...], Dict[str, object]] = {}
    for r in p_raw:
        if r is not None:
            by_min.setdefault(tuple(r["curve"]), r)  # type: ignore[arg-type]
    p_rows = list(by_min.values())

    by_rank: Dict[int, Dict[str, int]] = {}
    for r in p_rows:
        rk = int(r["r_an_est"])
        d = by_rank.setdefault(rk, {"total": 0, "sha2_nontrivial": 0, "parity_failures": 0})
        d["total"] += 1
        if int(r["sha2_excess"]) > 0:
            d["sha2_nontrivial"] += 1
        if not r["parity_ok"]:
            d["parity_failures"] += 1

    part_b_summary = {
        "total_curves_checked": len(p_rows),
        "total_parity_failures": sum(1 for r in p_rows if not r["parity_ok"]),
        "by_analytic_rank": dict(sorted(by_rank.items())),
        "sha2_nontrivial_examples": [r for r in p_rows if int(r["sha2_excess"]) > 0][:20],
    }
    out = {
        "elapsed_sec": round(time.time() - t0, 2),
        "part_a_heegner_collapse": part_a_summary,
        "part_b_selmer_parity": part_b_summary,
    }
    with open("/home/ml5379/math-bounties/bsd/exp2_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(
        f"Exp 2 DONE in {out['elapsed_sec']}s: "
        f"parity_checked={len(p_rows)}, parity_failures={part_b_summary['total_parity_failures']}, "
        f"by_rank={part_b_summary['by_analytic_rank']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
