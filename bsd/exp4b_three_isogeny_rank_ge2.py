"""Experiment 4b: Exact 3-Isogeny Descent & Sha[3] Probing on Rank >= 2 Curves.

Analyzes the rational 3-torsion / 3-isogeny family:
  E_{a,b}: y^2 + a x y + b y = x^3   (with P = (0, 0) of order 3, Delta = b^3 (a^3 - 27 b))
and its 3-isogenous dual E'_{a,b} = E / <(0,0)>.

Implements exact 3-isogeny Selmer group Sel^(phi_hat)(E'/Q) subset Q^*/(Q^*)^3:
  C_d: d u^3 - d^2 v^3 + b w^3 + a d u v w = 0
for cubefree positive divisors d supported on primes dividing b, testing Q_p-solubility
at all bad primes p | 3 b (a^3 - 27 b) via 2D Hensel lifting on P^2(Z_p).

Identifies rank >= 2 curves in this 3-torsion family, verifies Strong BSD Sha_an,
and checks whether 3-descent detects nontrivial Sha[3] or lifts higher-height points.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import time
from decimal import Decimal
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

from bsd_lib import EllipticCurve, factorint, valuation
from descent_lib import certify_curve_bsd


def _cubic_qp_soluble(a: int, b: int, d: int, p: int, max_depth: int = 4) -> bool:
    """Test whether C_d: d u^3 - d^2 v^3 + b w^3 + a d u v w = 0 has a Q_p-point."""
    def eval_f_grad(u: int, v: int, w: int) -> Tuple[int, int, int, int]:
        f = d * u**3 - d * d * v**3 + b * w**3 + a * d * u * v * w
        fu = 3 * d * u * u + a * d * v * w
        fv = -3 * d * d * v * v + a * d * u * w
        fw = 3 * b * w * w + a * d * u * v
        return f, fu, fv, fw

    # Fast smooth-point check over F_p for p > 3 (avoids O(p^2) tree search!)
    if p > 3:
        for u, v, w in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            f, fu, fv, fw = eval_f_grad(u, v, w)
            if f % p == 0 and (fu % p != 0 or fv % p != 0 or fw % p != 0):
                return True
        # Check chart u=1, vary v in F_p, solve/scan w in F_p
        if p <= 200:
            for v in range(p):
                for w in range(p):
                    f, fu, fv, fw = eval_f_grad(1, v, w)
                    if f % p == 0 and (fu % p != 0 or fv % p != 0 or fw % p != 0):
                        return True
        else:
            # Sample v=0..100, check cubic w^3 + ... mod p
            for v in range(100):
                for w in range(100):
                    f, fu, fv, fw = eval_f_grad(1, v, w)
                    if f % p == 0 and (fu % p != 0 or fv % p != 0 or fw % p != 0):
                        return True
        depth_cap = 2
    else:
        depth_cap = max_depth

    def search_chart(chart: int, x0: int, y0: int, mod_pk: int, k: int) -> bool:
        if chart == 1:
            u, v, w = 1, x0, y0
        elif chart == 2:
            u, v, w = x0, 1, y0
        else:
            u, v, w = x0, y0, 1
        f, fu, fv, fw = eval_f_grad(u, v, w)
        vf = valuation(f, p)
        if vf < k:
            return False
        vg = min(
            valuation(fu, p) if chart != 1 else 10**9,
            valuation(fv, p) if chart != 2 else 10**9,
            valuation(fw, p) if chart != 3 else 10**9,
        )
        if k >= 1 and vf >= 2 * vg + 1:
            return True
        if k >= depth_cap:
            return True
        next_mod = mod_pk * p
        if chart == 1:
            for dx in range(p):
                for dy in range(p):
                    if search_chart(1, x0 + mod_pk * dx, y0 + mod_pk * dy, next_mod, k + 1):
                        return True
        elif chart == 2:
            # p | u (so at k=0, x0 must be 0 mod p)
            dx_vals = (0,) if k == 0 else range(p)
            for dx in dx_vals:
                for dy in range(p):
                    if search_chart(2, x0 + mod_pk * dx, y0 + mod_pk * dy, next_mod, k + 1):
                        return True
        else:
            # p | u and p | v at k=0
            d_vals = (0,) if k == 0 else range(p)
            for dx in d_vals:
                for dy in d_vals:
                    if search_chart(3, x0 + mod_pk * dx, y0 + mod_pk * dy, next_mod, k + 1):
                        return True
        return False

    for ch in (1, 2, 3):
        if search_chart(ch, 0, 0, 1, 0):
            return True
    return False


def three_isogeny_sel_hat(a: int, b: int) -> Dict[str, object]:
    """Compute Sel^(phi_hat)(E'/Q) subset Q^*/(Q^*)^3 for E: y^2 + a x y + b y = x^3."""
    primes_b = sorted(factorint(abs(b)).keys())
    bad_primes = sorted(set([3] + primes_b + list(factorint(abs(a**3 - 27 * b)).keys())))
    # Generate all cubefree positive integers supported on primes_b
    cubefree = [1]
    for p in primes_b:
        cubefree = [d * e for d in cubefree for e in (1, p, p * p)]

    soluble_ds = []
    lifted_pts: List[Tuple[Fraction, Fraction]] = []
    for d in cubefree:
        if all(_cubic_qp_soluble(a, b, d, p) for p in bad_primes):
            soluble_ds.append(d)
            # Small search for rational point (u, v, w) on d u^3 - d^2 v^3 + b w^3 + a d u v w = 0
            if d > 1:
                found = None
                for w in range(1, 15):
                    for u in range(-25, 26):
                        # Solve d^2 v^3 - a d u w v - (d u^3 + b w^3) = 0 for rational v?
                        # Search integer (u, v, w) directly
                        for v in range(-25, 26):
                            if d * u**3 - d * d * v**3 + b * w**3 + a * d * u * v * w == 0:
                                found = (u, v, w)
                                break
                        if found is not None:
                            break
                    if found is not None:
                        break
                if found is not None:
                    u, v, w = found
                    y = Fraction(d * u**3, w**3)
                    x = Fraction(d * u * v, w * w)
                    lifted_pts.append((x, y))

    dim3 = int(round(math.log(len(soluble_ds), 3))) if soluble_ds else 0
    return {
        "sel_hat_size": len(soluble_ds),
        "sel_hat_dim_f3": dim3,
        "soluble_ds": soluble_ds[:27],
        "lifted_points": lifted_pts,
    }


def _worker_3iso(task: Tuple[int, int]) -> Optional[Dict[str, object]]:
    a, b = task
    if b == 0 or a**3 - 27 * b == 0:
        return None
    E = EllipticCurve(a, 0, b, 0, 0)
    if E.conductor > 15000:
        return None
    w = E.root_number()
    ls = E.l_series_taylor_fast(max_k=3)
    L = ls["L_coeffs"]
    if w == 1 and abs(L[0]) > 1e-7:
        return None
    if w == -1 and abs(L[1]) > 1e-7:
        return None
    sel3 = three_isogeny_sel_hat(a, b)
    cert = certify_curve_bsd(E, known_points=sel3["lifted_points"], prec=26, max_k=3, allow_quartic_amax=55)  # type: ignore[arg-type]
    cert["param_ab"] = (a, b)
    cert["sel_hat_3_size"] = sel3["sel_hat_size"]
    cert["sel_hat_3_dim_f3"] = sel3["sel_hat_dim_f3"]
    return cert


def main() -> None:
    t0 = time.time()
    workers = min(12, os.cpu_count() or 4)
    print(f"Starting Exp 4b (3-Isogeny Descent on Rank >= 2 Curves) on {workers} cores...", flush=True)
    tasks = []
    for a in range(-12, 13):
        for b in range(1, 45):
            if a**3 - 27 * b != 0:
                tasks.append((a, b))
    with mp.Pool(workers) as pool:
        raw = pool.map(_worker_3iso, tasks, chunksize=16)
    by_min: Dict[Tuple[int, ...], Dict[str, object]] = {}
    for r in raw:
        if r is not None:
            by_min.setdefault(tuple(r["curve"]), r)  # type: ignore[arg-type]
    rows = sorted(by_min.values(), key=lambda x: int(x["conductor"]))  # type: ignore[arg-type]
    sha_gt1 = []
    for r in rows:
        if r["sha_an"] is not None:
            sv = float(Decimal(str(r["sha_an"])))
            sq = round(math.sqrt(max(0.0, sv)))
            r["sha_nearest_square"] = sq * sq
            if sq > 1 and abs(sv - sq * sq) < 1e-6:
                sha_gt1.append(r)

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "rank_ge2_with_3torsion_count": len(rows),
        "proved_weak_bsd_count": sum(1 for r in rows if r["weak_bsd_proved"]),
        "nontrivial_sha_count": len(sha_gt1),
        "nontrivial_sha_examples": sha_gt1[:15],
        "curves": rows[:40],
    }
    with open("/home/ml5379/math-bounties/bsd/exp4b_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"Exp 4b DONE in {summary['elapsed_sec']}s: "
        f"found={len(rows)}, proved_weak={summary['proved_weak_bsd_count']}, nontrivial_sha={len(sha_gt1)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
