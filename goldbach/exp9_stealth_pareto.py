"""Experiment 9: Multi-Objective Stealth Counterexample Pareto Frontier (12-Core Parallel SA)."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

from info_rigidity_lib import build_arithmetic_tables
from exp6_zero_counterexample import _major_arc_bins
from exp7_entropy_rigidity_mix import _evaluate_joint_metrics

LOG_PATH = (Path(__file__).resolve().parent / "experiment_3h.log")


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [Exp 9] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def _run_stealth_sa_task(task: Tuple[int, int, int, int, float, float, int, int]) -> Dict[str, object]:
    """Run SA optimizing G(T) + beta_lam * |sum_lam - target_lam| + gamma_nbr * nbr_err."""
    T, M, Q, delta, beta_lam, gamma_nbr, max_steps, seed = task
    W = 30
    spf, omega, _, primes = build_arithmetic_tables(T + 20)
    orig_primes = [p for p in primes if 3 <= p <= T - 3]
    n_p = len(orig_primes)
    rng = random.Random(seed)

    # Precompute integer arrays for O(1) incremental updates
    lam_val = [(-1 if (omega[m] & 1) else 1) for m in range(T + 20)]
    in_set = bytearray(T)
    for p in orig_primes:
        in_set[p] = 1
    pos = list(orig_primes)

    # Baseline metrics
    orig_g = sum(1 for p in orig_primes if in_set[T - p])
    orig_sum_lam = sum(lam_val[T - p] for p in orig_primes)
    nbr_offsets = (-6, -4, -2, 2, 4, 6)
    orig_nbrs = {}
    cur_nbrs = {}
    for off in nbr_offsets:
        t2 = T + off
        c = sum(1 for p in orig_primes if 3 <= t2 - p < T and in_set[t2 - p])
        orig_nbrs[off] = c
        cur_nbrs[off] = c

    cur_g = orig_g
    cur_sum_lam = orig_sum_lam

    def _cost(g: int, slam: int, nbr_dict: Dict[int, int]) -> float:
        lam_pen = abs(slam - orig_sum_lam) / max(1.0, n_p)
        nbr_pen = sum(abs(nbr_dict[off] - orig_nbrs[off]) for off in nbr_offsets) / max(1.0, orig_g)
        return float(g) + beta_lam * n_p * lam_pen + gamma_nbr * orig_g * nbr_pen

    cur_cost = _cost(cur_g, cur_sum_lam, cur_nbrs)
    best_g = cur_g
    best_zero_cost = float("inf")
    best_pos = list(pos)

    # Cooling schedule: warm -> cold
    t_start = 4.0
    t_end = 0.02

    for step in range(1, max_steps + 1):
        frac = step / max_steps
        temp = t_start * ((t_end / t_start) ** frac)

        # Bias selection toward colliding primes early or when cur_g > 0
        idx = rng.randrange(n_p)
        p = pos[idx]
        if cur_g > 0 and (step & 3) != 0 and not in_set[T - p]:
            for _ in range(8):
                ci = rng.randrange(n_p)
                if in_set[T - pos[ci]]:
                    idx = ci
                    p = pos[idx]
                    break

        orig_p = orig_primes[idx]
        lo = max(3, orig_p - delta)
        hi = min(T - 3, orig_p + delta)
        start = lo + ((orig_p - lo) % W)
        span = (hi - start) // W + 1
        if span <= 1:
            continue
        q = start + rng.randrange(span) * W
        if in_set[q]:
            continue

        # Incremental G(T) delta
        loss_g = 1 if (p == T - p) else (2 if in_set[T - p] else 0)
        in_set[p] = 0
        gain_g = 1 if (q == T - q) else (2 if in_set[T - q] else 0)
        new_g = cur_g + gain_g - loss_g

        # Incremental sum_lam delta
        new_slam = cur_sum_lam - lam_val[T - p] + lam_val[T - q]

        # Incremental neighbor counts (only if gamma_nbr > 0)
        if gamma_nbr > 0.0:
            new_nbrs = {}
            for off in nbr_offsets:
                t2 = T + off
                dp = 0
                tp = t2 - p
                if tp == p:
                    dp -= 1
                elif 3 <= tp < T and in_set[tp]:
                    dp -= 2
                tq = t2 - q
                if tq == q:
                    dp += 1
                elif 3 <= tq < T and in_set[tq]:
                    dp += 2
                new_nbrs[off] = cur_nbrs[off] + dp
        else:
            new_nbrs = cur_nbrs

        new_cost = _cost(new_g, new_slam, new_nbrs)
        dc = new_cost - cur_cost
        if dc <= 0.0 or (temp > 1e-9 and rng.random() < math.exp(-dc / temp)):
            in_set[q] = 1
            pos[idx] = q
            cur_g = new_g
            cur_sum_lam = new_slam
            cur_nbrs = new_nbrs
            cur_cost = new_cost

            if cur_g == 0 and new_cost < best_zero_cost:
                best_zero_cost = new_cost
                best_g = 0
                best_pos = list(pos)
            elif best_g > 0 and cur_g < best_g:
                best_g = cur_g
                best_pos = list(pos)
        else:
            in_set[p] = 1

    # Reconstruct best indicator and evaluate full Exp 7 joint info-spectral metrics
    best_ind = bytearray(T)
    for p in best_pos:
        best_ind[p] = 1

    major_bins = _major_arc_bins(M, T, Q)
    metrics = _evaluate_joint_metrics(
        f"sa_b{beta_lam}_g{gamma_nbr}_d{delta}",
        best_ind,
        omega,
        T,
        M,
        Q,
        major_bins,
    )
    moved = sum(1 for a, b in zip(orig_primes, best_pos) if a != b)
    nbr_l1 = sum(
        abs(sum(1 for p in best_pos if 3 <= (T + off) - p < T and best_ind[(T + off) - p]) - orig_nbrs[off])
        for off in nbr_offsets
    )
    # Count Omega distribution of T - p
    om_counts = {"omega1": 0, "omega2": 0, "omega3": 0, "omega4p": 0}
    for p in best_pos:
        om = omega[T - p]
        if om == 1:
            om_counts["omega1"] += 1
        elif om == 2:
            om_counts["omega2"] += 1
        elif om == 3:
            om_counts["omega3"] += 1
        else:
            om_counts["omega4p"] += 1

    return {
        "2n": T,
        "delta": delta,
        "beta_lam": beta_lam,
        "gamma_nbr": gamma_nbr,
        "max_steps": max_steps,
        "orig_G_ord": orig_g,
        "orig_mean_shifted_lambda": round(orig_sum_lam / max(1, n_p), 6),
        "frac_primes_moved": round(moved / max(1, n_p), 5),
        "neighbor_L1_drift": nbr_l1,
        "partner_omega_dist": om_counts,
        "metrics": metrics,
    }


def main() -> None:
    t0 = time.perf_counter()
    # Build Pareto grid across 4 targets x multiple (delta, beta_lam, gamma_nbr) regimes
    # 36 tasks run across 12 CPU cores
    tasks: List[Tuple[int, int, int, int, float, float, int, int]] = []
    target_specs = [
        (16_382, 32_768, 12, 800_000),
        (16_380, 32_768, 12, 800_000),
        (65_534, 131_072, 16, 1_200_000),
        (65_520, 131_072, 16, 1_200_000),
    ]
    regimes = [
        (420, 0.0, 0.0),    # Pure zero-Goldbach
        (420, 0.5, 0.0),    # Light parity suppression
        (420, 2.0, 0.0),    # Moderate parity suppression
        (420, 8.0, 0.0),    # Strong parity suppression
        (840, 2.0, 0.0),    # Wider shift + parity suppression
        (840, 8.0, 0.0),    # Wider shift + strong parity suppression
        (420, 2.0, 0.5),    # Joint parity + neighbor stealth
        (840, 4.0, 1.0),    # Wide shift + strong joint stealth
        (840, 12.0, 1.0),   # Extreme stealth penalty
    ]
    seed_base = 7000
    for t_idx, (T, M, Q, steps) in enumerate(target_specs):
        for r_idx, (delta, b_lam, g_nbr) in enumerate(regimes):
            tasks.append((T, M, Q, delta, b_lam, g_nbr, steps, seed_base + t_idx * 100 + r_idx))

    log(f"Launching {len(tasks)} parallel SA Pareto runs across 12 CPU cores...")
    ctx = mp.get_context("fork")
    results_list = []
    with ctx.Pool(processes=12) as pool:
        for res in pool.imap_unordered(_run_stealth_sa_task, tasks):
            results_list.append(res)
            m = res["metrics"]
            log(
                f"  Done T={res['2n']} d={res['delta']} beta={res['beta_lam']} gamma={res['gamma_nbr']}: "
                f"G={m['G_ord_exact']}, MI={m['sifted_MI_U210_bits']:.4f}, "
                f"lam={m['mean_shifted_lambda']:.4f} (orig {res['orig_mean_shifted_lambda']:.4f}), "
                f"H_ph={m['H_phase_power_weighted']:.4f}, om3={res['partner_omega_dist']['omega3']}"
            )

    results_list.sort(key=lambda r: (r["2n"], r["delta"], r["beta_lam"], r["gamma_nbr"]))
    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "elapsed_seconds": elapsed,
        "num_runs": len(results_list),
        "pareto_runs": results_list,
    }
    out_path = (Path(__file__).resolve().parent / "exp9_results.json")
    out_path.write_text(json.dumps(out, indent=2))
    log(f"Saved {out_path} in {elapsed}s")


if __name__ == "__main__":
    main()
