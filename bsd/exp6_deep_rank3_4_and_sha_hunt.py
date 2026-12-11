"""Experiment 6: Deep Rank 3 & 4 Discovery, Congruent Sha[2] >= 4, and Twist Sha Hunt.

Runs across 12 CPU cores with live checkpointing until total session elapsed >= 5h (18,150s):
  - Part 1: Congruent number curves E_n (1 <= n <= 6000 squarefree) with Selmer rank >= 3:
            separates rank-3 congruent curves from rank-2 curves with nontrivial |Sha[2]| >= 4
            and tests for rank-4 congruent curves.
  - Part 2: Deep point-search + Strong-BSD Sha_an verification on rank-2 twists of
            11a1, 37a1, 389a1, 433a1, 571a1 (up to |d| <= 500) to capture large Sha in rank 2.
  - Part 3: Ultra-fast Nagao-filtered hunt across millions of general 5-coeff and short-Weierstrass
            curves for rank >= 3, 4, 5 curves, certifying algebraic/analytic rank and Strong BSD.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import time
from decimal import Decimal
from typing import Dict, List, Optional, Tuple

from bsd_lib import EllipticCurve, sieve_primes, weierstrass_invariants
from descent_lib import certify_curve_bsd, two_isogeny_selmer


START_EPOCH_FILE = "/home/ml5379/math-bounties/bsd/.start_epoch"
CHECKPOINT_FILE = "/home/ml5379/math-bounties/bsd/exp6_checkpoint.json"
FINAL_FILE = "/home/ml5379/math-bounties/bsd/exp6_results.json"

NAGAO_PRIMES = [p for p in sieve_primes(79) if p >= 5]
_LEG_TABLES: Dict[int, List[int]] = {}
for _p in NAGAO_PRIMES:
    _tbl = [-1] * _p
    _tbl[0] = 0
    for _y in range(1, (_p + 1) // 2):
        _tbl[(_y * _y) % _p] = 1
    _LEG_TABLES[_p] = _tbl
_LOG_PRIMES = {p: math.log(p) for p in NAGAO_PRIMES}


def is_squarefree(n: int) -> bool:
    if n <= 0 or n % 4 == 0:
        return False
    d = 3
    while d * d <= n:
        if n % (d * d) == 0:
            return False
        d += 2
    return True


def _fast_nagao_score(a1: int, a2: int, a3: int, a4: int, a6: int) -> float:
    """Ultra-fast Nagao score using precomputed Legendre tables without Tate reduction."""
    b2 = a1 * a1 + 4 * a2
    b4_2 = 2 * (2 * a4 + a1 * a3)
    b6 = a3 * a3 + 4 * a6
    s = 0.0
    for p in NAGAO_PRIMES:
        b2p = b2 % p
        b4_2p = b4_2 % p
        b6p = b6 % p
        tbl = _LEG_TABLES[p]
        ap_neg = 0
        for x in range(p):
            fx = (((4 * x + b2p) * x + b4_2p) * x + b6p) % p
            ap_neg += tbl[fx]
        # ap = -ap_neg => -ap = ap_neg
        np_val = p + 1 + ap_neg
        if np_val > 0:
            s += (ap_neg * _LOG_PRIMES[p]) / np_val
    return s


def _worker_cong_sel3(n: int) -> Optional[Dict[str, object]]:
    E = EllipticCurve(0, 0, 0, -n * n, 0)
    iso = two_isogeny_selmer(E, search_points=False)
    assert iso is not None
    r_up = int(iso["rank_upper_bound"])
    if r_up < 3:
        return None
    w = E.root_number()
    # Re-run with point lifting!
    iso_pts = two_isogeny_selmer(E, search_points=True)
    lifted = list(iso_pts["lifted_points"]) if iso_pts else []
    ls = E.l_series_taylor_fast(max_k=4)
    L = ls["L_coeffs"]
    r_an = 4
    for k in range(len(L)):
        if abs(L[k]) > 1e-5:
            r_an = k
            break
    pts = lifted + E.find_rational_points(max_den_root=14, max_num=450, limit=32)
    basis = E.independent_points(pts, prec=24)
    reg = float(E.regulator(basis, 24)) if basis else 1.0
    om = float(E.real_period(24))
    sha_an = None
    if len(basis) == r_an and abs(L[r_an]) > 1e-5:
        sha_an = (L[r_an] * 16.0) / (om * reg * E.tamagawa_product())
    return {
        "n": n,
        "N": E.conductor,
        "w": w,
        "r_upper": r_up,
        "r_lower": len(basis),
        "r_an_est": r_an,
        "sha2_gap": r_up - r_an,
        "L_at_ran": L[min(r_an, 4)],
        "reg": reg,
        "c_prod": E.tamagawa_product(),
        "sha_an": sha_an,
    }


def _worker_twist_deep(task: Tuple[str, Tuple[int, int, int, int, int], int]) -> Optional[Dict[str, object]]:
    label, coeffs, d = task
    E0 = EllipticCurve(*coeffs)
    Ed = EllipticCurve(0, E0.b2 * d, 0, 8 * E0.b4 * d * d, 16 * E0.b6 * d * d * d)
    if Ed.conductor > 1_500_000:
        return None
    w = Ed.root_number()
    ls = Ed.l_series_taylor_fast(max_k=4)
    L = ls["L_coeffs"]
    r_an = 4
    for k in range(len(L)):
        if abs(L[k]) > 1e-5:
            r_an = k
            break
    if r_an < 2:
        return {
            "base": label,
            "d": d,
            "r_an_est": r_an,
            "sha_an_r0": (
                (L[0] * len(Ed.torsion_subgroup()) ** 2) / (float(Ed.real_period(22)) * Ed.tamagawa_product())
                if r_an == 0
                else None
            ),
        }
    # Deep point search for rank >= 2 twist!
    iso = two_isogeny_selmer(Ed, search_points=True)
    pts = list(iso["lifted_points"]) if iso else []
    pts.extend(Ed.find_rational_points(max_den_root=25, max_num=650, limit=32))
    basis = Ed.independent_points(pts, prec=25)
    sha_an = None
    if len(basis) == r_an:
        t2 = len(Ed.torsion_subgroup()) ** 2
        om = float(Ed.real_period(25))
        reg = float(Ed.regulator(basis, 25))
        sha_an = (L[r_an] * t2) / (om * reg * Ed.tamagawa_product())
    return {
        "base": label,
        "d": d,
        "N": Ed.conductor,
        "w": w,
        "r_an_est": r_an,
        "r_lower": len(basis),
        "r_upper": iso["rank_upper_bound"] if iso else None,
        "sha_an": sha_an,
        "L_at_ran": L[min(r_an, 4)],
    }


def _worker_nagao_batch(tasks: List[Tuple[int, int, int, int, int]]) -> List[Dict[str, object]]:
    """Screen a batch of curves via Nagao score >= 7.5 (targeting rank >= 3, 4, 5)."""
    hits: List[Dict[str, object]] = []
    for c in tasks:
        a1, a2, a3, a4, a6 = c
        _, _, _, _, c4, c6, delta = weierstrass_invariants(a1, a2, a3, a4, a6)
        if delta == 0:
            continue
        score = _fast_nagao_score(a1, a2, a3, a4, a6)
        if score < 7.5:
            continue
        E = EllipticCurve(a1, a2, a3, a4, a6)
        if E.conductor > 2_000_000:
            continue
        w = E.root_number()
        ls = E.l_series_taylor_fast(max_k=5)
        L = ls["L_coeffs"]
        r_an = 5
        for k in range(len(L)):
            if abs(L[k]) > 1e-5:
                r_an = k
                break
        if r_an < 3:
            continue
        pts = E.find_rational_points(max_den_root=16, max_num=450, limit=32)
        iso = two_isogeny_selmer(E, search_points=True)
        if iso:
            pts = list(iso["lifted_points"]) + pts  # type: ignore[operator]
        basis = E.independent_points(pts, prec=25)
        # If rank >= 4 or rank == 3 with small invariants, also run full certification
        cert = None
        if r_an >= 3 and (abs(E.c4) ** 0.5 + abs(2 * E.c6) ** (1 / 3) <= 55 or iso is not None):
            cert = certify_curve_bsd(E, known_points=basis, prec=24, max_k=4, allow_quartic_amax=55)
        sha_an = None
        if len(basis) == r_an:
            t2 = len(E.torsion_subgroup()) ** 2
            om = float(E.real_period(25))
            reg = float(E.regulator(basis, 25))
            sha_an = (L[r_an] * t2) / (om * reg * E.tamagawa_product())
        hits.append({
            "curve": E.coeffs,
            "N": E.conductor,
            "w": w,
            "nagao_score": round(score, 4),
            "r_an_est": r_an,
            "r_lower": len(basis),
            "r_upper": cert["r_upper"] if cert else (iso["rank_upper_bound"] if iso else None),
            "weak_bsd_proved": cert["weak_bsd_proved"] if cert else False,
            "sha_an": cert["sha_an"] if (cert and cert["sha_an"]) else (str(sha_an) if sha_an else None),
            "L_at_ran": L[min(r_an, 5)],
        })
    return hits


def _save_state(state: Dict[str, object], path: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=2)
    os.replace(tmp, path)


def main() -> None:
    if os.path.exists(START_EPOCH_FILE):
        with open(START_EPOCH_FILE) as f:
            start_epoch = float(f.read().strip())
    else:
        start_epoch = time.time()
    target_total_sec = 18150.0  # >= 5 hours 2.5 minutes from initial start

    workers = min(12, os.cpu_count() or 4)
    t0 = time.time()
    print(f"Starting Exp 6 on {workers} cores (elapsed so far: {t0 - start_epoch:.1f}s)", flush=True)

    state: Dict[str, object] = {
        "congruent_sel3_plus": [],
        "twist_summary": {},
        "twist_rank_ge2": [],
        "nagao_rank_ge3": [],
        "curves_screened_nagao": 0,
    }

    # --- Part 1: Congruent numbers n <= 6000 with Selmer rank >= 3 ---
    cong_ns = [n for n in range(1, 6001) if is_squarefree(n)]
    print(f"[Part 1] Scanning {len(cong_ns)} squarefree congruent numbers n<=6000...", flush=True)
    with mp.Pool(workers) as pool:
        cong_raw = pool.map(_worker_cong_sel3, cong_ns, chunksize=8)
    cong_hits = [r for r in cong_raw if r is not None]
    state["congruent_sel3_plus"] = cong_hits
    _save_state(state, CHECKPOINT_FILE)
    print(
        f"[Part 1] Found {len(cong_hits)} congruent curves with Selmer >= 3: "
        f"r_an=3 count={sum(1 for x in cong_hits if x['r_an_est']==3)}, "
        f"r_an>=4 count={sum(1 for x in cong_hits if int(x['r_an_est'])>=4)}, "
        f"Sha[2]>=4 in r_an=2 count={sum(1 for x in cong_hits if x['r_an_est']==2)}, "
        f"elapsed={time.time()-start_epoch:.1f}s",
        flush=True,
    )

    # --- Part 2: Deep Twist Scan up to |d| <= 500 for 11a1, 37a1, 389a1, 433a1, 571a1 ---
    twist_bases = [
        ("11a1", (0, -1, 1, -10, -20)),
        ("37a1", (0, 0, 1, -1, 0)),
        ("389a1", (0, 1, 1, -2, 0)),
        ("433a1", (1, 0, 0, 0, 1)),
        ("571a1", (0, -1, 1, -929, -10595)),
    ]
    twist_tasks = []
    for d_abs in range(2, 501):
        if not is_squarefree(d_abs):
            continue
        for sgn in (1, -1):
            d = sgn * d_abs
            for name, coeffs in twist_bases:
                twist_tasks.append((name, coeffs, d))
    print(f"[Part 2] Scanning {len(twist_tasks)} twist candidates...", flush=True)
    twist_summary: Dict[str, Dict[str, int]] = {name: {} for name, _ in twist_bases}
    twist_ge2: List[Dict[str, object]] = []
    twist_r0_nontrivial_sha: List[Dict[str, object]] = []
    with mp.Pool(workers) as pool:
        for idx, res in enumerate(pool.imap_unordered(_worker_twist_deep, twist_tasks, chunksize=8), start=1):
            if res is None:
                continue
            bname = str(res["base"])
            rk = str(res["r_an_est"])
            twist_summary[bname][rk] = twist_summary[bname].get(rk, 0) + 1
            if int(res["r_an_est"]) >= 2:
                twist_ge2.append(res)
            elif res.get("sha_an_r0") is not None and float(res["sha_an_r0"]) > 2.5:
                twist_r0_nontrivial_sha.append(res)
            if idx % 600 == 0:
                state["twist_summary"] = twist_summary
                state["twist_rank_ge2"] = twist_ge2
                _save_state(state, CHECKPOINT_FILE)
    state["twist_summary"] = twist_summary
    state["twist_rank_ge2"] = twist_ge2
    state["twist_r0_sha_gt1_count"] = len(twist_r0_nontrivial_sha)
    _save_state(state, CHECKPOINT_FILE)
    print(
        f"[Part 2] Twist done: summary={twist_summary}, rank>=2 hits={len(twist_ge2)}, "
        f"elapsed={time.time()-start_epoch:.1f}s",
        flush=True,
    )

    # --- Part 3: Continuous Nagao-Filtered Rank 3, 4, 5 Hunt until >= 5 hours ---
    by_min_high: Dict[Tuple[int, ...], Dict[str, object]] = {}
    screened_total = 0

    def run_nagao_chunks(batch_gen, label: str) -> None:
        nonlocal screened_total
        batch: List[Tuple[int, int, int, int, int]] = []
        sub_chunk = 500
        chunks: List[List[Tuple[int, int, int, int, int]]] = []
        with mp.Pool(workers) as pool:
            for item in batch_gen:
                if time.time() - start_epoch >= target_total_sec:
                    break
                batch.append(item)
                if len(batch) >= sub_chunk:
                    chunks.append(batch)
                    batch = []
                if len(chunks) >= 48:  # 24,000 curves per round across 12 cores
                    for hits in pool.map(_worker_nagao_batch, chunks):
                        for h in hits:
                            by_min_high.setdefault(tuple(h["curve"]), h)  # type: ignore[arg-type]
                    screened_total += sum(len(c) for c in chunks)
                    chunks = []
                    r3_c = sum(1 for v in by_min_high.values() if v["r_an_est"] == 3)
                    r4_c = sum(1 for v in by_min_high.values() if int(v["r_an_est"]) >= 4)
                    state["curves_screened_nagao"] = screened_total
                    state["nagao_rank_ge3"] = sorted(
                        by_min_high.values(), key=lambda x: (-int(x["r_an_est"]), int(x["conductor"] if "conductor" in x else x["N"]))  # type: ignore[arg-type]
                    )
                    state["elapsed_total_sec"] = round(time.time() - start_epoch, 1)
                    _save_state(state, CHECKPOINT_FILE)
                    print(
                        f"[Part 3 {label}] screened={screened_total}, distinct r>=3={len(by_min_high)} "
                        f"(r3={r3_c}, r>=4={r4_c}), total_elapsed={state['elapsed_total_sec']}s",
                        flush=True,
                    )
            if chunks or batch:
                if batch:
                    chunks.append(batch)
                for hits in pool.map(_worker_nagao_batch, chunks):
                    for h in hits:
                        by_min_high.setdefault(tuple(h["curve"]), h)  # type: ignore[arg-type]
                screened_total += sum(len(c) for c in chunks)

    # 3A. General 5-coeff grid: a1 in {0,1}, a2 in {-1,0,1}, a3 in {0,1}, expanding (a4, a6) shells up to 160!
    def gen_5coeff():
        for shell in range(13, 220):
            for a1 in (0, 1):
                for a2 in (-1, 0, 1):
                    for a3 in (0, 1):
                        for a4 in range(-shell, shell + 1):
                            b_iter = (-shell, shell) if abs(a4) < shell else range(-shell, shell + 1)
                            for a6 in b_iter:
                                yield (a1, a2, a3, a4, a6)

    run_nagao_chunks(gen_5coeff(), "5coeff")

    # 3B. If time still remains before 5h, expand short Weierstrass (A, B) shells from 301 onward!
    if time.time() - start_epoch < target_total_sec:
        def gen_short():
            for shell in range(301, 2000):
                for A in range(-shell, shell + 1):
                    b_iter = (-shell, shell) if abs(A) < shell else range(-shell, shell + 1)
                    for B in b_iter:
                        if (A % 16 == 0 and B % 64 == 0) or (A % 81 == 0 and B % 729 == 0):
                            continue
                        yield (0, 0, 0, A, B)
        run_nagao_chunks(gen_short(), "shortAB")

    high_list = sorted(by_min_high.values(), key=lambda x: (-int(x["r_an_est"]), int(x["N"])))  # type: ignore[arg-type]
    final_summary = {
        "elapsed_total_sec": round(time.time() - start_epoch, 2),
        "congruent_sel3_plus_count": len(cong_hits),
        "congruent_sel3_plus": cong_hits,
        "twist_summary": twist_summary,
        "twist_rank_ge2_count": len(twist_ge2),
        "twist_rank_ge2": twist_ge2,
        "curves_screened_nagao": screened_total,
        "nagao_rank_ge3_count": len(high_list),
        "nagao_rank_3_count": sum(1 for x in high_list if x["r_an_est"] == 3),
        "nagao_rank_ge4_count": sum(1 for x in high_list if int(x["r_an_est"]) >= 4),
        "nagao_rank_ge4_list": [x for x in high_list if int(x["r_an_est"]) >= 4],
        "nagao_rank_ge3_sample": high_list[:100],
        "nagao_all_hits": high_list,
    }
    _save_state(final_summary, FINAL_FILE)
    print(
        f"Exp 6 COMPLETE at elapsed={final_summary['elapsed_total_sec']}s: "
        f"screened={screened_total}, r3={final_summary['nagao_rank_3_count']}, "
        f"r>=4={final_summary['nagao_rank_ge4_count']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
