"""Experiment 11: 50M-Scale Omega1 vs Omega2 Parity, MaxEnt von Mises Phase Ceiling, and M=2^22 FFTs."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

from info_rigidity_lib import (
    build_arithmetic_tables,
    fft_radix2,
    normalized_spectral_entropy,
    pack_bits_lsb,
)
from exp6_zero_counterexample import _major_arc_bins
from exp7_entropy_rigidity_mix import _evaluate_joint_metrics

LOG_PATH = (Path(__file__).resolve().parent / "experiment_3h.log")
MAX_N = 50_000_000


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [Exp 11] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


# Global read-only state for forked 50M workers
_P = 0
_P_REV = 0
_O2 = 0
_O2_REV = 0
_B = 0
_B_REV = 0
_L = 0
_IS_PRIME = bytearray()


def _d1_50m_batch_worker(even_list: List[int]) -> List[Tuple[int, int, int, int, int, int]]:
    """Compute exact C_lambda, prime-shifted lambda, and Omega=2-shifted lambda up to 50M."""
    L = _L
    P = _P
    O2 = _O2
    B, B_rev = _B, _B_REV
    out: List[Tuple[int, int, int, int, int, int]] = []
    for T in even_list:
        shift = L - T
        mask = (1 << T) - 2
        P_t = P & mask
        O2_t = O2 & mask
        pi_t = P_t.bit_count()
        om2_t = O2_t.bit_count()

        B_t = B & mask
        B_s = (B_rev >> shift) & mask
        sum_lam = (T - 1) - 2 * ((B_t ^ B_s).bit_count())

        p_lam_neg = (P_t & B_s).bit_count()
        sum_p_lam = pi_t - 2 * p_lam_neg

        om2_lam_neg = (O2_t & B_s).bit_count()
        sum_om2_lam = om2_t - 2 * om2_lam_neg

        out.append((T, pi_t, om2_t, sum_lam, sum_p_lam, sum_om2_lam))
    return out


def von_mises_maxent_phase_entropy(target_rho: float, n_bins: int = 36) -> Dict[str, float]:
    """Compute theoretical MaxEnt von Mises phase entropy H_phase / log2(n_bins) for <cos theta> = target_rho."""
    # Find kappa such that E_{p(theta) ~ exp(kappa cos theta)}[cos theta] == target_rho
    lo, hi = -25.0, 25.0
    m_pts = 720
    dtheta = 2.0 * math.pi / m_pts
    thetas = [-math.pi + (i + 0.5) * dtheta for i in range(m_pts)]
    cos_t = [math.cos(t) for t in thetas]

    def _mean_cos(kap: float) -> float:
        ws = [math.exp(kap * c) for c in cos_t]
        z = sum(ws)
        return sum(w * c for w, c in zip(ws, cos_t)) / z

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _mean_cos(mid) < target_rho:
            lo = mid
        else:
            hi = mid
    kappa = 0.5 * (lo + hi)

    # Discretize into n_bins
    bin_probs = [0.0] * n_bins
    step_sub = m_pts // n_bins
    ws = [math.exp(kappa * c) for c in cos_t]
    z = sum(ws)
    for b in range(n_bins):
        bin_probs[b] = sum(ws[b * step_sub : (b + 1) * step_sub]) / z
    h = -sum(p * math.log2(p) for p in bin_probs if p > 0.0)
    return {
        "kappa": round(kappa, 5),
        "target_rho": round(target_rho, 6),
        "maxent_H_phase_norm": round(h / math.log2(n_bins), 6),
    }


def _d2_fft_worker(task: Tuple[int, int, int]) -> Dict[str, object]:
    T, M, Q = task
    is_p = _IS_PRIME
    arr = [0.0] * M
    pi_t = 0
    for m in range(2, T):
        if is_p[m]:
            arr[m] = 1.0
            pi_t += 1
    spec = fft_radix2(arr, inverse=False)
    h_spec = normalized_spectral_entropy(spec, exclude_dc=True)
    major_bins = _major_arc_bins(M, T, Q)

    g_major = 0.0
    g_minor = 0.0
    e_minor = 0.0
    phase_power_bins = [0.0] * 36
    for k in range(M):
        s_k = spec[k]
        ang = 2.0 * math.pi * ((k * T) % M) / M
        z = (s_k * s_k) * complex(math.cos(ang), math.sin(ang))
        contrib = z.real / M
        pow_k = abs(s_k) ** 2
        if k in major_bins:
            g_major += contrib
        else:
            g_minor += contrib
            e_minor += pow_k / M
            theta = math.atan2(z.imag, z.real)
            b = min(35, max(0, int((theta + math.pi) / (2.0 * math.pi) * 36)))
            phase_power_bins[b] += pow_k

    g_exact = sum(1 for m in range(2, T) if is_p[m] and is_p[T - m])
    tot_pp = sum(phase_power_bins)
    inv_pp = 1.0 / max(1e-12, tot_pp)
    h_phase_pw = (
        -sum((p * inv_pp) * math.log2(p * inv_pp) for p in phase_power_bins if p > 0.0)
        / math.log2(36)
    )
    req_rho = -g_major / max(1e-12, e_minor)
    maxent = von_mises_maxent_phase_entropy(max(-0.99, min(0.99, req_rho)))
    return {
        "2n": T,
        "gcd_2n_210": math.gcd(T, 210),
        "fft_M": M,
        "G_ord_exact": g_exact,
        "G_major": round(g_major, 2),
        "G_minor": round(g_minor, 2),
        "actual_minor_phase_alignment": round(g_minor / max(1e-12, e_minor), 6),
        "required_rho_for_zero": round(req_rho, 6),
        "H_phase_actual": round(h_phase_pw, 6),
        "von_mises_maxent_H_phase_for_zero": maxent["maxent_H_phase_norm"],
        "H_spec_full": round(h_spec, 6),
    }


def _d3_phase_stealth_sa_worker(task: Tuple[int, int, int, int, int, int]) -> Dict[str, object]:
    """Run SA at T=16380/16382 explicitly optimizing phase uniformity across sampled minor-arc modes."""
    T, M, Q, delta, max_steps, seed = task
    spf, omega, _, primes = build_arithmetic_tables(T)
    orig_primes = [p for p in primes if 3 <= p <= T - 3]
    n_p = len(orig_primes)
    rng = random.Random(seed)
    W = 30

    in_set = bytearray(T)
    for p in orig_primes:
        in_set[p] = 1
    pos = list(orig_primes)
    cur_g = sum(1 for p in orig_primes if in_set[T - p])

    # Precompute 128 representative minor-arc frequencies for O(128) incremental DFT update per step
    major_bins = _major_arc_bins(M, T, Q)
    minor_k = [k for k in range(1, M // 2) if k not in major_bins]
    rng_f = random.Random(999 + T)
    sample_k = rng_f.sample(minor_k, min(128, len(minor_k)))
    n_f = len(sample_k)

    # Precompute exp(-2pi i k x / M) and target shift exp(+2pi i k T / M)
    tw_m = [[complex(math.cos(-2.0 * math.pi * k * m / M), math.sin(-2.0 * math.pi * k * m / M)) for m in range(T)] for k in sample_k]
    shift_ph = [complex(math.cos(2.0 * math.pi * k * T / M), math.sin(2.0 * math.pi * k * T / M)) for k in sample_k]

    s_vec = [complex(0.0, 0.0)] * n_f
    for j in range(n_f):
        row = tw_m[j]
        acc = 0j
        for p in pos:
            acc += row[p]
        s_vec[j] = acc

    def _phase_crest_cost(sv: List[complex]) -> float:
        # Penalize concentration of real(s_k^2 * shift_ph) + crest power max |s_k|^2
        pows = [abs(z) ** 2 for z in sv]
        mean_p = sum(pows) / n_f
        var_p = sum((pw - mean_p) ** 2 for pw in pows) / (n_f * mean_p * mean_p + 1e-9)
        return var_p

    cur_var = _phase_crest_cost(s_vec)
    cur_cost = float(cur_g) + 5.0 * cur_var
    best_g = cur_g
    best_zero_cost = float("inf")
    best_pos = list(pos)

    for step in range(1, max_steps + 1):
        temp = 3.0 * ((0.02 / 3.0) ** (step / max_steps))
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

        loss_g = 1 if (p == T - p) else (2 if in_set[T - p] else 0)
        in_set[p] = 0
        gain_g = 1 if (q == T - q) else (2 if in_set[T - q] else 0)
        new_g = cur_g + gain_g - loss_g

        # Update sampled DFT modes
        new_sv = [s_vec[j] - tw_m[j][p] + tw_m[j][q] for j in range(n_f)]
        new_var = _phase_crest_cost(new_sv)
        new_cost = float(new_g) + 5.0 * new_var
        dc = new_cost - cur_cost

        if dc <= 0.0 or rng.random() < math.exp(-dc / temp):
            in_set[q] = 1
            pos[idx] = q
            cur_g = new_g
            s_vec = new_sv
            cur_var = new_var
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

    best_ind = bytearray(T)
    for p in best_pos:
        best_ind[p] = 1
    metrics = _evaluate_joint_metrics(f"phase_stealth_d{delta}", best_ind, omega, T, M, Q, major_bins)
    req_rho = -metrics["G_major"] / max(1e-12, (metrics["G_minor"] / metrics["signed_minor_phase_alignment"]) if abs(metrics["signed_minor_phase_alignment"]) > 1e-9 else 1.0)
    maxent = von_mises_maxent_phase_entropy(max(-0.99, min(0.99, req_rho)))
    return {
        "2n": T,
        "delta": delta,
        "max_steps": max_steps,
        "metrics": metrics,
        "von_mises_maxent_ceiling": maxent,
    }


def main() -> None:
    global _P, _P_REV, _O2, _O2_REV, _B, _B_REV, _L, _IS_PRIME
    t0 = time.perf_counter()
    log(f"Building 50M-scale tables & bitmasks (Omega=1, Omega=2, Liouville)...")
    spf, omega, mu, primes = build_arithmetic_tables(MAX_N)
    is_prime = bytearray(MAX_N + 1)
    for p in primes:
        is_prime[p] = 1
    om2_bits = bytearray(1 if omega[m] == 2 else 0 for m in range(MAX_N + 1))
    liou_bits = bytearray(1 if (omega[m] & 1) else 0 for m in range(MAX_N + 1))
    liou_bits[0] = 0

    _P, _P_REV, _L = pack_bits_lsb(is_prime)
    _O2, _O2_REV, _ = pack_bits_lsb(om2_bits)
    _B, _B_REV, _ = pack_bits_lsb(liou_bits)
    _IS_PRIME = is_prime
    del spf, omega, mu, om2_bits, liou_bits, primes

    t_prep = time.perf_counter()
    log(f"50M tables & bitmasks packed in {t_prep - t0:.2f}s")
    ctx = mp.get_context("fork")

    # Part D1: 50M-scale Omega1 vs Omega2 shifted parity across 8 windows (2,001 evens each = 16,008 evens)
    windows = [
        (100_000, 104_000),
        (500_000, 504_000),
        (2_000_000, 2_004_000),
        (5_000_000, 5_004_000),
        (10_000_000, 10_004_000),
        (20_000_000, 20_004_000),
        (35_000_000, 35_004_000),
        (49_996_000, 50_000_000),
    ]
    all_evens: List[int] = []
    win_meta = []
    for lo, hi in windows:
        vals = list(range(lo, hi + 1, 2))
        win_meta.append((lo, hi, len(vals)))
        all_evens.extend(vals)

    batches = [all_evens[i : i + 64] for i in range(0, len(all_evens), 64)]
    log(f"Running Part D1: {len(all_evens):,} even integers (50M-bit ops) across 12 forked cores...")
    by_T = {}
    done_cnt = 0
    with ctx.Pool(processes=12) as pool:
        for res in pool.imap_unordered(_d1_50m_batch_worker, batches):
            for row in res:
                by_T[row[0]] = row
            done_cnt += 1
            if done_cnt % 50 == 0 or done_cnt == len(batches):
                log(f"  Part D1 progress: {done_cnt}/{len(batches)} batches complete")

    d1_summaries = []
    for lo, hi, cnt in win_meta:
        c_lams, p_lams, om2_lams = [], [], []
        for T in range(lo, hi + 1, 2):
            _, pi_t, om2_t, s_lam, sp_lam, som2_lam = by_T[T]
            c_lams.append(s_lam / (T - 1))
            p_lams.append(sp_lam / pi_t)
            om2_lams.append(som2_lam / om2_t)
        rms_lam = math.sqrt(sum(x * x for x in c_lams) / cnt)
        mean_p = sum(p_lams) / cnt
        mean_om2 = sum(om2_lams) / cnt
        rms_p = math.sqrt(sum(x * x for x in p_lams) / cnt)
        rms_om2 = math.sqrt(sum(x * x for x in om2_lams) / cnt)
        row_s = {
            "window": [lo, hi],
            "count_2n": cnt,
            "rms_C_lambda_scaled_sqrtN": round(rms_lam * math.sqrt(lo), 4),
            "mean_omega1_prime_shifted_lambda": round(mean_p, 7),
            "mean_omega1_scaled_sqrtN": round(mean_p * math.sqrt(lo), 3),
            "mean_omega2_semiprime_shifted_lambda": round(mean_om2, 7),
            "mean_omega2_scaled_sqrtN": round(mean_om2 * math.sqrt(lo), 3),
            "rms_omega1_shifted_lambda": round(rms_p, 7),
            "rms_omega2_shifted_lambda": round(rms_om2, 7),
        }
        d1_summaries.append(row_s)
        log(
            f"  [{lo:,}, {hi:,}]: C_lam*sqrtN={row_s['rms_C_lambda_scaled_sqrtN']}, "
            f"Om1_lam*sqrtN={row_s['mean_omega1_scaled_sqrtN']}, Om2_lam*sqrtN={row_s['mean_omega2_scaled_sqrtN']}"
        )

    t_d1 = time.perf_counter()
    log(f"Part D1 finished in {t_d1 - t_prep:.2f}s")

    # Part D2: M=2^22 FFTs + 24-target ensemble across residue classes at M=2^17
    fft_tasks = [
        (2_097_146, 1 << 22, 32),
        (2_097_060, 1 << 22, 32),
    ]
    # Add 24 diverse even targets around 65,000..65,520 covering all gcd(2n, 210)
    for k in range(24):
        fft_tasks.append((65_000 + 20 * k, 1 << 17, 16))
    log(f"Running Part D2: 2x M=2^22 (4,194,304) + 24x M=2^17 FFTs & MaxEnt von Mises bounds...")
    with ctx.Pool(processes=12) as pool:
        d2_results = pool.map(_d2_fft_worker, fft_tasks)
    t_d2 = time.perf_counter()
    log(f"Part D2 finished in {t_d2 - t_d1:.2f}s")
    for f in d2_results[:2]:
        log(
            f"  2n={f['2n']:,} (M={f['fft_M']:,}): G={f['G_ord_exact']:,}, "
            f"H_phase_act={f['H_phase_actual']} vs MaxEnt_zero={f['von_mises_maxent_H_phase_for_zero']}"
        )

    # Free 50M arrays before D3 workers build small 16K tables
    _P = _P_REV = _O2 = _O2_REV = _B = _B_REV = 0
    _IS_PRIME = bytearray()

    # Part D3: Direct DFT-mode Stealth SA at 16,380 and 16,382
    d3_tasks = [
        (16_382, 32_768, 12, 420, 120_000, 101),
        (16_382, 32_768, 12, 840, 120_000, 102),
        (16_380, 32_768, 12, 420, 120_000, 103),
        (16_380, 32_768, 12, 840, 120_000, 104),
    ]
    log(f"Running Part D3: Direct Spectral-Uniformity Stealth SA on 4 tasks...")
    with ctx.Pool(processes=4) as pool:
        d3_results = pool.map(_d3_phase_stealth_sa_worker, d3_tasks)
    t_end = time.perf_counter()
    log(f"Part D3 finished in {t_end - t_d2:.2f}s")
    for r in d3_results:
        m = r["metrics"]
        log(
            f"  T={r['2n']} d={r['delta']}: G={m['G_ord_exact']}, H_phase={m['H_phase_power_weighted']} "
            f"(von Mises MaxEnt ceiling={r['von_mises_maxent_ceiling']['maxent_H_phase_norm']}), "
            f"MI={m['sifted_MI_U210_bits']:.4f}"
        )

    out = {
        "elapsed_seconds": round(t_end - t0, 2),
        "max_n": MAX_N,
        "part_d1_50m_omega1_vs_omega2": d1_summaries,
        "part_d2_fft_2p22_and_maxent": d2_results,
        "part_d3_phase_stealth_vs_maxent": d3_results,
    }
    out_path = (Path(__file__).resolve().parent / "exp11_results.json")
    out_path.write_text(json.dumps(out, indent=2))
    log(f"Saved {out_path} in {out['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
