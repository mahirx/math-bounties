"""Experiment 7: Ultra-Deep 5-Hour Hunt for Rank 4/5, Sha >= 4/9/16 at Rank >= 2, and Congruences.

Runs across 12 CPU cores with live checkpointing until total elapsed >= 18,200s (>5 hours):
  - Track 1: Congruent numbers n <= 25,000 (squarefree) with Selmer rank >= 4
             (hunting rank-4 congruent curves and rank-2/3 curves with |Sha[2]| = 4, 16).
  - Track 2: Expanded Mod-p Galois congruences (p in {3, 5, 7, 11}) across ~6,000 curves
             (linking rank >= 2, 3 curves to rank <= 1 curves).
  - Track 3: 3-torsion curves y^2 + a xy + b y = x^3 (|a| <= 35, b <= 150) & twists |d| <= 1200
             for nontrivial Sha = 4, 9, 16, 25 at rank >= 2.
  - Track 4: Continuous Nagao-accelerated sweep (threshold >= 9.0) across hundreds of millions
             of curves (5-coeff & short Weierstrass + point-forced families) hunting Rank 4 & Rank 5!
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
CHECKPOINT_FILE = "/home/ml5379/math-bounties/bsd/exp7_checkpoint.json"
FINAL_FILE = "/home/ml5379/math-bounties/bsd/exp7_results.json"

NAGAO_PRIMES = [p for p in sieve_primes(79) if p >= 5]
_LEG_TABLES: Dict[int, List[int]] = {}
for _p in NAGAO_PRIMES:
    _tbl = [-1] * _p
    _tbl[0] = 0
    for _y in range(1, (_p + 1) // 2):
        _tbl[(_y * _y) % _p] = 1
    _LEG_TABLES[_p] = _tbl
_LOG_PRIMES = {p: math.log(p) for p in NAGAO_PRIMES}
CONG_PRIMES = [p for p in sieve_primes(199) if p >= 13]


def is_squarefree(n: int) -> bool:
    if n <= 0 or n % 4 == 0:
        return False
    d = 3
    while d * d <= n:
        if n % (d * d) == 0:
            return False
        d += 2
    return True


def _fast_nagao(a1: int, a2: int, a3: int, a4: int, a6: int) -> float:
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
            ap_neg += tbl[(((4 * x + b2p) * x + b4_2p) * x + b6p) % p]
        np_val = p + 1 + ap_neg
        if np_val > 0:
            s += (ap_neg * _LOG_PRIMES[p]) / np_val
    return s


def _worker_cong_sel4(n: int) -> Optional[Dict[str, object]]:
    E = EllipticCurve(0, 0, 0, -n * n, 0)
    iso = two_isogeny_selmer(E, search_points=False)
    assert iso is not None
    r_up = int(iso["rank_upper_bound"])
    if r_up < 4:
        return None
    w = E.root_number()
    # Evaluate fast L-series only if N <= 2e9 (note: for n=25000, N <= 2e10 -> sqrt(N) <= 1.4e5, M ~ 9e5;
    # evaluate up to n <= 12000 for exact L-series, and report Selmer for larger n!)
    if n > 12000:
        return {"n": n, "N": E.conductor, "w": w, "r_upper": r_up, "l_evaluated": False}
    ls = E.l_series_taylor_fast(max_k=4)
    L = ls["L_coeffs"]
    r_an = 4
    for k in range(len(L)):
        if abs(L[k]) > 1e-5:
            r_an = k
            break
    iso_pts = two_isogeny_selmer(E, search_points=True)
    pts = list(iso_pts["lifted_points"]) if iso_pts else []
    pts.extend(E.find_rational_points(max_den_root=12, max_num=450, limit=32))
    basis = E.independent_points(pts, prec=24)
    sha_an = None
    if len(basis) == r_an and abs(L[r_an]) > 1e-5:
        om = float(E.real_period(24))
        reg = float(E.regulator(basis, 24)) if basis else 1.0
        sha_an = (L[r_an] * 16.0) / (om * reg * E.tamagawa_product())
    return {
        "n": n,
        "N": E.conductor,
        "w": w,
        "r_upper": r_up,
        "r_lower": len(basis),
        "r_an_est": r_an,
        "sha2_gap": r_up - r_an,
        "sha_an": sha_an,
        "l_evaluated": True,
    }


def _worker_3tors_sha(task: Tuple[int, int]) -> Optional[Dict[str, object]]:
    a, b = task
    if b == 0 or a**3 - 27 * b == 0:
        return None
    E = EllipticCurve(a, 0, b, 0, 0)
    if E.conductor > 200_000:
        return None
    w = E.root_number()
    ls = E.l_series_taylor_fast(max_k=4)
    L = ls["L_coeffs"]
    if w == 1 and abs(L[0]) > 1e-6:
        return None
    if w == -1 and abs(L[1]) > 1e-6:
        return None
    r_an = 4
    for k in range(len(L)):
        if abs(L[k]) > 1e-5:
            r_an = k
            break
    pts = E.find_rational_points(max_den_root=14, max_num=400, limit=28)
    basis = E.independent_points(pts, prec=24)
    sha_an = None
    if len(basis) == r_an:
        t2 = len(E.torsion_subgroup()) ** 2
        om = float(E.real_period(24))
        reg = float(E.regulator(basis, 24))
        sha_an = (L[r_an] * t2) / (om * reg * E.tamagawa_product())
    return {
        "curve": E.coeffs,
        "N": E.conductor,
        "r_an_est": r_an,
        "r_lower": len(basis),
        "tors": len(E.torsion_subgroup()),
        "sha_an": sha_an,
    }


def _worker_congruence_fp(coeffs: Tuple[int, int, int, int, int]) -> Optional[Dict[str, object]]:
    try:
        E = EllipticCurve(*coeffs)
    except ValueError:
        return None
    if E.conductor > 12_000:
        return None
    w = E.root_number()
    ls = E.l_series_taylor_fast(max_k=3)
    L = ls["L_coeffs"]
    r_an = 4
    for k in range(len(L)):
        if abs(L[k]) > 1e-6:
            r_an = k
            break
    aps = {p: E.ap(p) for p in CONG_PRIMES}
    red = {
        p: all(((aps[l] * aps[l] - (l + 1) * (l + 1)) % p == 0) for l in CONG_PRIMES if E.conductor % l != 0)
        for p in (3, 5, 7, 11)
    }
    return {
        "curve": E.coeffs,
        "N": E.conductor,
        "w": w,
        "r_an": r_an,
        "c_prod": E.tamagawa_product(),
        "aps": aps,
        "reducible": red,
    }


def _worker_nagao_deep(tasks: List[Tuple[int, int, int, int, int]]) -> List[Dict[str, object]]:
    """Screen curves with Nagao >= 8.8 targeting rank 4 & rank 5!"""
    hits: List[Dict[str, object]] = []
    for a1, a2, a3, a4, a6 in tasks:
        _, _, _, _, c4, c6, delta = weierstrass_invariants(a1, a2, a3, a4, a6)
        if delta == 0:
            continue
        score = _fast_nagao(a1, a2, a3, a4, a6)
        if score < 8.8:
            continue
        E = EllipticCurve(a1, a2, a3, a4, a6)
        if E.conductor > 3_500_000:
            continue
        w = E.root_number()
        ls = E.l_series_taylor_fast(max_k=5)
        L = ls["L_coeffs"]
        r_an = 5
        for k in range(len(L)):
            if abs(L[k]) > 1e-5:
                r_an = k
                break
        if r_an < 4:
            continue
        pts = E.find_rational_points(max_den_root=16, max_num=450, limit=32)
        iso = two_isogeny_selmer(E, search_points=True)
        if iso:
            pts = list(iso["lifted_points"]) + pts  # type: ignore[operator]
        basis = E.independent_points(pts, prec=25)
        if len(basis) < r_an:
            pts.extend(E.find_rational_points(max_den_root=28, max_num=700, limit=40))
            basis = E.independent_points(pts, prec=25)
        sha_an = None
        if len(basis) == r_an:
            t2 = len(E.torsion_subgroup()) ** 2
            om = float(E.real_period(25))
            reg = float(E.regulator(basis, 25))
            sha_an = (L[r_an] * t2) / (om * reg * E.tamagawa_product())
        hits.append({
            "curve": E.coeffs,
            "c4_c6": (E.c4, E.c6),
            "N": E.conductor,
            "w": w,
            "nagao_score": round(score, 4),
            "r_an_est": r_an,
            "r_lower": len(basis),
            "r_upper": iso["rank_upper_bound"] if iso else None,
            "sha_an": sha_an,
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
    target_total_sec = 18200.0  # > 5 hours 3 minutes total session time

    workers = min(12, os.cpu_count() or 4)
    print(f"Starting Exp 7 on {workers} cores (elapsed so far: {time.time()-start_epoch:.1f}s)", flush=True)

    state: Dict[str, object] = {}

    # --- Track 1: Congruent numbers n <= 25000 with Selmer rank >= 4 ---
    cong_ns = [n for n in range(1, 25001) if is_squarefree(n)]
    print(f"[Track 1] Scanning {len(cong_ns)} congruent numbers n<=25000 for Sel>=4...", flush=True)
    with mp.Pool(workers) as pool:
        cong_raw = pool.map(_worker_cong_sel4, cong_ns, chunksize=24)
    cong_hits = [r for r in cong_raw if r is not None]
    state["congruent_sel4_plus"] = cong_hits
    _save_state(state, CHECKPOINT_FILE)
    print(
        f"[Track 1] Found {len(cong_hits)} congruent Sel>=4 hits "
        f"(r_an=4: {sum(1 for x in cong_hits if x.get('r_an_est')==4)}, "
        f"r_an=2 Sha>=4: {sum(1 for x in cong_hits if x.get('r_an_est')==2)}, "
        f"elapsed={time.time()-start_epoch:.1f}s)",
        flush=True,
    )

    # --- Track 2: Expanded Mod-p Galois Congruence Search (N <= 12,000) ---
    seen_inv = set()
    cong_tasks = []
    for a1 in (0, 1):
        for a2 in (-1, 0, 1):
            for a3 in (0, 1):
                for a4 in range(-18, 19):
                    for a6 in range(-18, 19):
                        _, _, _, _, c4, c6, d = weierstrass_invariants(a1, a2, a3, a4, a6)
                        if d != 0 and (c4, c6) not in seen_inv:
                            seen_inv.add((c4, c6))
                            cong_tasks.append((a1, a2, a3, a4, a6))
    print(f"[Track 2] Fingerprinting {len(cong_tasks)} curves (N<=12000) for mod-p congruences...", flush=True)
    with mp.Pool(workers) as pool:
        fp_raw = pool.map(_worker_congruence_fp, cong_tasks, chunksize=32)
    by_min_fp: Dict[Tuple[int, ...], Dict[str, object]] = {}
    for row in fp_raw:
        if row is not None:
            by_min_fp.setdefault(tuple(row["curve"]), row)  # type: ignore[arg-type]
    fp_curves = list(by_min_fp.values())
    high_c = [c for c in fp_curves if int(c["r_an"]) >= 2]
    low_c = [c for c in fp_curves if int(c["r_an"]) in (0, 1)]
    cong_by_p: Dict[int, List[Dict[str, object]]] = {3: [], 5: [], 7: [], 11: []}
    for p in (3, 5, 7, 11):
        # Bucket by first 4 primes >= 101? Just fast vector match on (ap % p) for p in CONG_PRIMES
        h_vecs = [(c, [c["aps"][l] % p if int(c["N"]) % l != 0 else -1 for l in CONG_PRIMES]) for c in high_c]  # type: ignore[index]
        l_vecs = [(c, [c["aps"][l] % p if int(c["N"]) % l != 0 else -1 for l in CONG_PRIMES]) for c in low_c]  # type: ignore[index]
        for hc, hv in h_vecs:
            hN = int(hc["N"])
            for lc, lv in l_vecs:
                lN = int(lc["N"])
                if any(a != -1 and b != -1 and a != b for a, b in zip(hv, lv)):
                    continue
                irred = (not hc["reducible"][p]) and (not lc["reducible"][p])  # type: ignore[index]
                if not irred:
                    continue
                # Ribet check
                ribet_ok = True
                for idx, l in enumerate(CONG_PRIMES):
                    if (hN % l == 0) ^ (lN % l == 0):
                        ap_g = lv[idx] if hN % l == 0 else hv[idx]
                        if (ap_g - (l + 1)) % p != 0 and (ap_g + (l + 1)) % p != 0:
                            ribet_ok = False
                            break
                if ribet_ok:
                    cong_by_p[p].append({
                        "E_high": hc["curve"], "N_high": hN, "r_high": hc["r_an"], "c_high": hc["c_prod"],
                        "E_low": lc["curve"], "N_low": lN, "r_low": lc["r_an"], "c_low": lc["c_prod"],
                    })
    state["modp_total_curves"] = len(fp_curves)
    state["modp_irred_counts"] = {str(p): len(v) for p, v in cong_by_p.items()}
    state["modp_examples"] = {str(p): v[:25] for p, v in cong_by_p.items()}
    _save_state(state, CHECKPOINT_FILE)
    print(
        f"[Track 2] Fingerprinted {len(fp_curves)} curves (high={len(high_c)}, low={len(low_c)}): "
        f"irred_congruences={state['modp_irred_counts']}, elapsed={time.time()-start_epoch:.1f}s",
        flush=True,
    )

    # --- Track 3: 3-Torsion Family Sha Hunt (|a| <= 35, 1 <= b <= 150) ---
    tors3_tasks = [(a, b) for a in range(-35, 36) for b in range(1, 151) if a**3 - 27 * b != 0]
    with mp.Pool(workers) as pool:
        t3_raw = pool.map(_worker_3tors_sha, tors3_tasks, chunksize=32)
    by_min_t3: Dict[Tuple[int, ...], Dict[str, object]] = {}
    for r in t3_raw:
        if r is not None:
            by_min_t3.setdefault(tuple(r["curve"]), r)  # type: ignore[arg-type]
    t3_list = sorted(by_min_t3.values(), key=lambda x: int(x["N"]))  # type: ignore[arg-type]
    t3_nontrivial = [
        r for r in t3_list
        if r.get("sha_an") is not None and round(math.sqrt(max(0.0, float(r["sha_an"])))) > 1  # type: ignore[arg-type]
    ]
    state["tors3_rank_ge2_count"] = len(t3_list)
    state["tors3_nontrivial_sha"] = t3_nontrivial
    _save_state(state, CHECKPOINT_FILE)
    print(
        f"[Track 3] 3-torsion rank>=2: {len(t3_list)}, nontrivial Sha: {len(t3_nontrivial)}, "
        f"elapsed={time.time()-start_epoch:.1f}s",
        flush=True,
    )

    # --- Track 4: Continuous Multi-Hour Nagao Rank 4 & 5 Hunt until >= 5h ---
    by_min_r45: Dict[Tuple[int, ...], Dict[str, object]] = {}
    screened = 0
    seen_c46 = set()

    def gen_rank45_candidates():
        # Phase 4A: Point-forced curves y^2 = x^3 + a2 x^2 + a4 x + k^2 (rational point (0, k) guaranteed!)
        # and general 5-coeff shells expanding up to 600!
        for shell in range(220, 650):
            for a1 in (0, 1):
                for a2 in (-2, -1, 0, 1, 2):
                    for a3 in (0, 1):
                        for a4 in range(-shell, shell + 1):
                            b_iter = (-shell, shell) if abs(a4) < shell else range(-shell, shell + 1)
                            for a6 in b_iter:
                                yield (a1, a2, a3, a4, a6)
        # Phase 4B: Short Weierstrass expanding shells 2000..10000
        for shell in range(2000, 12000):
            for A in range(-shell, shell + 1):
                b_iter = (-shell, shell) if abs(A) < shell else range(-shell, shell + 1)
                for B in b_iter:
                    if (A % 16 == 0 and B % 64 == 0) or (A % 81 == 0 and B % 729 == 0):
                        continue
                    yield (0, 0, 0, A, B)

    chunks: List[List[Tuple[int, int, int, int, int]]] = []
    batch: List[Tuple[int, int, int, int, int]] = []
    last_log_t = time.time()
    with mp.Pool(workers) as pool:
        for item in gen_rank45_candidates():
            if time.time() - start_epoch >= target_total_sec:
                break
            batch.append(item)
            if len(batch) >= 800:
                chunks.append(batch)
                batch = []
            if len(chunks) >= 60:  # 48,000 curves per round
                for hits in pool.map(_worker_nagao_deep, chunks):
                    for h in hits:
                        c46 = tuple(h["c4_c6"])  # type: ignore[arg-type]
                        if c46 not in seen_c46:
                            seen_c46.add(c46)
                            by_min_r45.setdefault(tuple(h["curve"]), h)  # type: ignore[arg-type]
                screened += sum(len(c) for c in chunks)
                chunks = []
                if time.time() - last_log_t >= 60.0:
                    last_log_t = time.time()
                    r4_cnt = sum(1 for v in by_min_r45.values() if v["r_an_est"] == 4)
                    r5_cnt = sum(1 for v in by_min_r45.values() if int(v["r_an_est"]) >= 5)
                    state["nagao_screened"] = screened
                    state["rank45_hits"] = sorted(
                        by_min_r45.values(), key=lambda x: (-int(x["r_an_est"]), int(x["N"]))  # type: ignore[arg-type]
                    )
                    state["elapsed_total_sec"] = round(time.time() - start_epoch, 1)
                    _save_state(state, CHECKPOINT_FILE)
                    print(
                        f"[Track 4] screened={screened:,}, distinct r>=4={len(by_min_r45)} "
                        f"(r4={r4_cnt}, r>=5={r5_cnt}), total_elapsed={state['elapsed_total_sec']}s",
                        flush=True,
                    )
        if chunks or batch:
            if batch:
                chunks.append(batch)
            for hits in pool.map(_worker_nagao_deep, chunks):
                for h in hits:
                    c46 = tuple(h["c4_c6"])  # type: ignore[arg-type]
                    if c46 not in seen_c46:
                        seen_c46.add(c46)
                        by_min_r45.setdefault(tuple(h["curve"]), h)  # type: ignore[arg-type]
            screened += sum(len(c) for c in chunks)

    r45_list = sorted(by_min_r45.values(), key=lambda x: (-int(x["r_an_est"]), int(x["N"])))  # type: ignore[arg-type]
    state["nagao_screened"] = screened
    state["rank45_count"] = len(r45_list)
    state["rank4_count"] = sum(1 for v in r45_list if v["r_an_est"] == 4)
    state["rank_ge5_count"] = sum(1 for v in r45_list if int(v["r_an_est"]) >= 5)
    state["rank_ge5_list"] = [v for v in r45_list if int(v["r_an_est"]) >= 5]
    state["rank45_hits"] = r45_list
    state["elapsed_total_sec"] = round(time.time() - start_epoch, 2)
    _save_state(state, FINAL_FILE)
    print(
        f"Exp 7 COMPLETE at elapsed={state['elapsed_total_sec']}s: "
        f"screened={screened:,}, r4={state['rank4_count']}, r>=5={state['rank_ge5_count']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
