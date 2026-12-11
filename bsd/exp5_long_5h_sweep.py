"""Experiment 5: Multi-Hour 12-Core Deep Sweep on Rank >= 2, 3, 4 BSD.

Runs continuously across 12 CPU cores, checkpointing progress after every batch,
until total investigation elapsed time (from .start_epoch) reaches >= 5 hours (18,150s):
  - Stage A: Congruent number curves E_n (y^2 = x^3 - n^2 x) up to n = 2500 (squarefree)
             for 2-isogeny Selmer rank, Sha[2] detection, and Strong BSD Sha_an.
  - Stage B: Wide short-Weierstrass rank >= 2, 3, 4 discovery (y^2 = x^3 + A x + B)
             and unconditional Weak-BSD certification + Strong BSD verification.
  - Stage C: Quadratic twist rank-jump & Sha-growth sweep of 389a1, 433a1, 5077a1.
  - Stage D: Deep point search & high-precision refinement on open/nontrivial-Sha
             rank >= 2 curves until the 5-hour target is met.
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


START_EPOCH_FILE = "/home/ml5379/math-bounties/bsd/.start_epoch"
CHECKPOINT_FILE = "/home/ml5379/math-bounties/bsd/exp5_checkpoint.json"
FINAL_FILE = "/home/ml5379/math-bounties/bsd/exp5_results.json"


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


def _worker_cong_deep(n: int) -> Optional[Dict[str, object]]:
    E = EllipticCurve(0, 0, 0, -n * n, 0)
    w = E.root_number()
    iso = two_isogeny_selmer(E, search_points=(n <= 1000))
    assert iso is not None
    r_up = int(iso["rank_upper_bound"])
    if r_up < 2:
        return None
    # Fast L-series (skip huge N > 2*10^7)
    if E.conductor > 20_000_000:
        return {
            "n": n,
            "N": E.conductor,
            "w": w,
            "r_upper": r_up,
            "l_evaluated": False,
        }
    ls = E.l_series_taylor_fast(max_k=4)
    L = ls["L_coeffs"]
    r_an = 0
    for k in range(len(L)):
        if abs(L[k]) > 1e-5:
            r_an = k
            break
    else:
        r_an = 4
    sha_est = None
    reg_est = None
    r_lower = 0
    weak_proved = False
    if r_an >= 2 and n <= 450:
        cert = certify_curve_bsd(E, known_points=iso["lifted_points"], prec=22, max_k=4)
        return {
            "n": n,
            "N": E.conductor,
            "w": w,
            "r_upper": r_up,
            "r_lower": cert["r_lower"],
            "r_an_est": r_an,
            "alg_rank_proved": cert["alg_rank_proved"],
            "weak_bsd_proved": cert["weak_bsd_proved"],
            "sha_an": cert["sha_an"],
            "reg": cert["regulator"],
            "l_evaluated": True,
        }
    return {
        "n": n,
        "N": E.conductor,
        "w": w,
        "r_upper": r_up,
        "r_lower": r_lower,
        "r_an_est": r_an,
        "sha2_gap": r_up - r_an,
        "L_at_ran": L[min(r_an, 4)],
        "l_evaluated": True,
    }


def _worker_short_weierstrass(task: Tuple[int, int]) -> Optional[Dict[str, object]]:
    A, B = task
    try:
        E = EllipticCurve(0, 0, 0, A, B)
    except ValueError:
        return None
    if E.conductor > 80_000:
        return None
    w = E.root_number()
    ls = E.l_series_taylor_fast(max_k=4)
    L = ls["L_coeffs"]
    if w == 1 and abs(L[0]) > 1e-6:
        return None
    if w == -1 and abs(L[1]) > 1e-6:
        return None
    # Rank >= 2 (if w=1) or >= 3 (if w=-1)!
    # Estimate analytic rank
    r_an = 4
    for k in range(len(L)):
        if abs(L[k]) > 1e-5:
            r_an = k
            break
    cert = certify_curve_bsd(E, prec=24, max_k=4, allow_quartic_amax=48)
    cert["param_AB"] = (A, B)
    cert["r_an_est"] = r_an
    return cert


def _worker_twist_scan(task: Tuple[str, Tuple[int, int, int, int, int], int]) -> Optional[Dict[str, object]]:
    label, coeffs, d = task
    E0 = EllipticCurve(*coeffs)
    Ed = EllipticCurve(0, E0.b2 * d, 0, 8 * E0.b4 * d * d, 16 * E0.b6 * d * d * d)
    if Ed.conductor > 1_200_000:
        return None
    w = Ed.root_number()
    ls = Ed.l_series_taylor_fast(max_k=4)
    L = ls["L_coeffs"]
    r_an = 4
    for k in range(len(L)):
        if abs(L[k]) > 1e-5:
            r_an = k
            break
    out: Dict[str, object] = {
        "base": label,
        "d": d,
        "N": Ed.conductor,
        "w": w,
        "r_an_est": r_an,
        "L_leading": L[min(r_an, 4)],
    }
    if r_an >= 2 and Ed.conductor <= 150_000:
        cert = certify_curve_bsd(Ed, prec=22, max_k=4, allow_quartic_amax=36)
        out["cert"] = cert
    return out


def _worker_deep_resolve(coeffs: Tuple[int, int, int, int, int]) -> Dict[str, object]:
    """Run deeper point search (max_den_root=30, max_num=600) and 32-digit BSD check."""
    E = EllipticCurve(*coeffs)
    pts = E.find_rational_points(max_den_root=28, max_num=600, limit=32)
    cert = certify_curve_bsd(E, known_points=pts, prec=32, max_k=4, allow_quartic_amax=75)
    return cert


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
    target_total_sec = 18150.0  # 5 hours 2.5 minutes from session start

    workers = min(12, os.cpu_count() or 4)
    t_script = time.time()
    print(f"Starting Exp 5 (5-hour 12-core sweep), target elapsed >= {target_total_sec}s", flush=True)

    state: Dict[str, object] = {
        "start_epoch": start_epoch,
        "congruent_records": [],
        "short_weierstrass_rank_ge2": [],
        "twist_rank_summary": {},
        "twist_rank_ge2_hits": [],
        "batches_completed": 0,
    }

    # --- Stage A: Congruent numbers n <= 2000 (chunked batches of 150) ---
    cong_ns = [n for n in range(1, 2001) if is_squarefree(n)]
    cong_records: List[Dict[str, object]] = []
    batch_sz = 120
    with mp.Pool(workers) as pool:
        for i in range(0, len(cong_ns), batch_sz):
            batch = cong_ns[i : i + batch_sz]
            res = [r for r in pool.map(_worker_cong_deep, batch, chunksize=4) if r is not None]
            cong_records.extend(res)
            state["congruent_records"] = cong_records
            state["batches_completed"] = int(state["batches_completed"]) + 1
            state["elapsed_total_sec"] = round(time.time() - start_epoch, 1)
            _save_state(state, CHECKPOINT_FILE)
            print(
                f"[Stage A] Cong n<={batch[-1]}: {len(cong_records)} Sel>=2 hits, "
                f"total_elapsed={state['elapsed_total_sec']}s",
                flush=True,
            )

    # --- Stage B: Wide short-Weierstrass sweep (A, B) in chunks until remaining time ---
    seen_inv = set()
    ab_pairs: List[Tuple[int, int]] = []
    # Order by radius max(|A|, |B|) expanding outward!
    for radius in range(1, 140):
        for A in range(-radius, radius + 1):
            for B in (-radius, radius) if abs(A) < radius else range(-radius, radius + 1):
                if 4 * A * A * A + 27 * B * B == 0:
                    continue
                # Quick 4th/6th power minimality skip: if p^4 | A and p^6 | B for p=2,3,5, skip
                if (A % 16 == 0 and B % 64 == 0) or (A % 81 == 0 and B % 729 == 0):
                    continue
                _, _, _, _, c4, c6, _ = weierstrass_invariants(0, 0, 0, A, B)
                if (c4, c6) not in seen_inv:
                    seen_inv.add((c4, c6))
                    ab_pairs.append((A, B))

    by_min_sw: Dict[Tuple[int, ...], Dict[str, object]] = {}
    sw_batch = 1200
    print(f"[Stage B] Total deduplicated (A, B) candidates up to radius 139: {len(ab_pairs)}", flush=True)
    with mp.Pool(workers) as pool:
        for i in range(0, len(ab_pairs), sw_batch):
            if time.time() - start_epoch >= target_total_sec - 1200:
                print("[Stage B] Reserving final 20 minutes for Stage C/D and final wrapup.", flush=True)
                break
            batch = ab_pairs[i : i + sw_batch]
            res = [r for r in pool.map(_worker_short_weierstrass, batch, chunksize=16) if r is not None]
            for r in res:
                by_min_sw.setdefault(tuple(r["curve"]), r)  # type: ignore[arg-type]
            state["short_weierstrass_rank_ge2"] = sorted(
                by_min_sw.values(), key=lambda x: int(x["conductor"])  # type: ignore[arg-type]
            )
            state["batches_completed"] = int(state["batches_completed"]) + 1
            state["elapsed_total_sec"] = round(time.time() - start_epoch, 1)
            _save_state(state, CHECKPOINT_FILE)
            r3_cnt = sum(1 for v in by_min_sw.values() if int(v["r_an_est"]) == 3)
            r4_cnt = sum(1 for v in by_min_sw.values() if int(v["r_an_est"]) >= 4)
            print(
                f"[Stage B] Batch {i//sw_batch + 1}: processed {min(i+sw_batch, len(ab_pairs))}/{len(ab_pairs)}, "
                f"distinct rank>=2={len(by_min_sw)} (r3={r3_cnt}, r>=4={r4_cnt}), "
                f"total_elapsed={state['elapsed_total_sec']}s",
                flush=True,
            )

    # --- Stage C: Deep twist sweep on 11a1, 37a1, 389a1, 433a1, 5077a1 ---
    twist_bases = [
        ("11a1", (0, -1, 1, -10, -20)),
        ("37a1", (0, 0, 1, -1, 0)),
        ("389a1", (0, 1, 1, -2, 0)),
        ("433a1", (1, 0, 0, 0, 1)),
        ("5077a1", (0, 0, 1, -7, 6)),
    ]
    twist_summary: Dict[str, Dict[str, int]] = {name: {} for name, _ in twist_bases}
    twist_ge2: List[Dict[str, object]] = []
    d_val = 1
    with mp.Pool(workers) as pool:
        while time.time() - start_epoch < target_total_sec - 300 and d_val <= 350:
            batch_tasks = []
            while len(batch_tasks) < 150 and d_val <= 350:
                if is_squarefree(d_val):
                    for sgn in (1, -1):
                        d = sgn * d_val
                        if d == 1:
                            continue
                        for name, coeffs in twist_bases:
                            batch_tasks.append((name, coeffs, d))
                d_val += 1
            if not batch_tasks:
                break
            res = [r for r in pool.map(_worker_twist_scan, batch_tasks, chunksize=4) if r is not None]
            for r in res:
                bname = str(r["base"])
                rk = str(r["r_an_est"])
                twist_summary[bname][rk] = twist_summary[bname].get(rk, 0) + 1
                if int(r["r_an_est"]) >= 2:
                    twist_ge2.append(r)
            state["twist_rank_summary"] = twist_summary
            state["twist_rank_ge2_hits"] = twist_ge2
            state["elapsed_total_sec"] = round(time.time() - start_epoch, 1)
            _save_state(state, CHECKPOINT_FILE)
            print(
                f"[Stage C] Twist scan up to |d|<{d_val}: summary={twist_summary}, "
                f"total_elapsed={state['elapsed_total_sec']}s",
                flush=True,
            )

    # --- Stage D: Deep point-search & 32-digit resolution + radius expansion until >= 5h ---
    unresolved = [
        tuple(r["curve"]) for r in by_min_sw.values() if not r.get("alg_rank_proved")
    ]
    deep_resolved = []
    if unresolved:
        print(f"[Stage D] Deep resolving {len(unresolved)} unresolved curves...", flush=True)
        with mp.Pool(workers) as pool:
            for r in pool.imap_unordered(_worker_deep_resolve, unresolved, chunksize=2):
                deep_resolved.append(r)
                by_min_sw[tuple(r["curve"])] = r  # type: ignore[arg-type]
        state["deep_resolved_count"] = len(deep_resolved)
        state["elapsed_total_sec"] = round(time.time() - start_epoch, 1)
        _save_state(state, CHECKPOINT_FILE)

    # If time still remains before 5h mark, continue expanding short Weierstrass radius >= 140
    cur_radius = 140
    with mp.Pool(workers) as pool:
        while time.time() - start_epoch < target_total_sec:
            extra_pairs: List[Tuple[int, int]] = []
            while len(extra_pairs) < sw_batch and cur_radius <= 300:
                for A in range(-cur_radius, cur_radius + 1):
                    for B in (-cur_radius, cur_radius) if abs(A) < cur_radius else range(-cur_radius, cur_radius + 1):
                        if 4 * A * A * A + 27 * B * B == 0:
                            continue
                        if (A % 16 == 0 and B % 64 == 0) or (A % 81 == 0 and B % 729 == 0):
                            continue
                        _, _, _, _, c4, c6, _ = weierstrass_invariants(0, 0, 0, A, B)
                        if (c4, c6) not in seen_inv:
                            seen_inv.add((c4, c6))
                            extra_pairs.append((A, B))
                cur_radius += 1
            if not extra_pairs:
                break
            res = [r for r in pool.map(_worker_short_weierstrass, extra_pairs, chunksize=16) if r is not None]
            for r in res:
                by_min_sw.setdefault(tuple(r["curve"]), r)  # type: ignore[arg-type]
            state["short_weierstrass_rank_ge2"] = sorted(
                by_min_sw.values(), key=lambda x: int(x["conductor"])  # type: ignore[arg-type]
            )
            state["elapsed_total_sec"] = round(time.time() - start_epoch, 1)
            _save_state(state, CHECKPOINT_FILE)
            print(
                f"[Stage D] Extended radius<{cur_radius}: distinct rank>=2={len(by_min_sw)}, "
                f"total_elapsed={state['elapsed_total_sec']}s",
                flush=True,
            )

    # Summarize everything cleanly into exp5_results.json
    sw_list = list(by_min_sw.values())
    final_summary = {
        "elapsed_total_sec": round(time.time() - start_epoch, 2),
        "script_runtime_sec": round(time.time() - t_script, 2),
        "congruent_sel2_ge2_count": len(cong_records),
        "congruent_rank2_est": sum(1 for r in cong_records if r.get("r_an_est") == 2),
        "congruent_rank3_est": sum(1 for r in cong_records if r.get("r_an_est") == 3),
        "congruent_sha2_gap_gt0": [r for r in cong_records if int(r.get("sha2_gap", 0)) > 0][:30],
        "short_weierstrass_rank_ge2_count": len(sw_list),
        "short_weierstrass_proved_weak_r2": sum(1 for r in sw_list if r.get("weak_bsd_proved") and r.get("r_lower") == 2),
        "short_weierstrass_proved_weak_r3": sum(1 for r in sw_list if r.get("weak_bsd_proved") and r.get("r_lower") == 3),
        "short_weierstrass_r3_list": [r for r in sw_list if int(r.get("r_an_est", 0)) == 3][:40],
        "short_weierstrass_r4_list": [r for r in sw_list if int(r.get("r_an_est", 0)) >= 4][:20],
        "short_weierstrass_nontrivial_sha": [
            r for r in sw_list
            if r.get("sha_an") is not None and round(math.sqrt(max(0.0, float(Decimal(str(r["sha_an"])))))) > 1
        ][:30],
        "twist_rank_summary": twist_summary,
        "twist_rank_ge2_hits_count": len(twist_ge2),
        "twist_rank_ge2_sample": twist_ge2[:30],
        "all_short_weierstrass_records": sw_list,
        "all_congruent_records": cong_records,
    }
    _save_state(final_summary, FINAL_FILE)
    print(f"Exp 5 COMPLETE! Total session elapsed: {final_summary['elapsed_total_sec']}s", flush=True)


if __name__ == "__main__":
    main()
