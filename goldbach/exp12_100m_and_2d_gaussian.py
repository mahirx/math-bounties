"""Experiment 12: 100M-Scale Omega1/Omega2 Parity, M=2^23 FFT, 131K Stealth Pareto, & 2D Gaussian Goldbach."""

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
    mutual_information_2x2,
    normalized_spectral_entropy,
    pack_bits_lsb,
)
from exp6_zero_counterexample import _major_arc_bins
from exp7_entropy_rigidity_mix import _evaluate_joint_metrics
from exp9_stealth_pareto import _run_stealth_sa_task
from exp11_adaptive_deep_dive import von_mises_maxent_phase_entropy

LOG_PATH = (Path(__file__).resolve().parent / "experiment_3h.log")
MAX_N = 100_000_000


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [Exp 12] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


_P = 0
_O2 = 0
_B = 0
_B_REV = 0
_L = 0
_IS_PRIME = bytearray()


def _e1_100m_batch_worker(even_list: List[int]) -> List[Tuple[int, int, int, int, int, int]]:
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
        sum_p_lam = pi_t - 2 * ((P_t & B_s).bit_count())
        sum_om2_lam = om2_t - 2 * ((O2_t & B_s).bit_count())
        out.append((T, pi_t, om2_t, sum_lam, sum_p_lam, sum_om2_lam))
    return out


def _e2_fft_2p23_worker(task: Tuple[int, int, int]) -> Dict[str, object]:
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
        "kl_gap_below_uniform_bits": round((1.0 - maxent["maxent_H_phase_norm"]) * math.log2(36), 6),
        "H_spec_full": round(h_spec, 6),
    }


def _gaussian_2d_goldbach_analysis(radius: int = 250) -> Dict[str, object]:
    """Verify 2D Gaussian-integer Goldbach in [-R, R]^2 and measure 2D Mutual Information & 2D pair counts."""
    max_norm = 2 * radius * radius + 10
    spf, _, _, _ = build_arithmetic_tables(max_norm)

    # Gaussian integer z = a + b i is a Gaussian prime iff:
    # 1) a != 0 and b != 0 and a^2 + b^2 is a rational prime (necessarily 2 or 1 mod 4)
    # 2) one of a, b is 0 and |other| is a rational prime p == 3 (mod 4)
    size = 2 * radius + 1
    is_gp = bytearray(size * size)
    gp_coords: List[Tuple[int, int]] = []
    for a in range(-radius, radius + 1):
        row_off = (a + radius) * size
        for b in range(-radius, radius + 1):
            norm = a * a + b * b
            if norm <= 1:
                continue
            prime_flag = False
            if a == 0:
                ab = abs(b)
                if ab % 4 == 3 and spf[ab] == ab:
                    prime_flag = True
            elif b == 0:
                aa = abs(a)
                if aa % 4 == 3 and spf[aa] == aa:
                    prime_flag = True
            else:
                if spf[norm] == norm:
                    prime_flag = True
            if prime_flag:
                is_gp[row_off + (b + radius)] = 1
                gp_coords.append((a, b))

    # Verify Gaussian Goldbach on all even z = u + v*i (u == v mod 2) with 1 <= |u|, |v| <= 100 and N(z) > 2
    # Wait: check ALL even z in [-100, 100]^2 with N(z) > 2 (excluding z=0, and note z=2 = (1+i)+(1-i), z=2i = (1+i)+(-1+i))
    checked = 0
    failures = 0
    min_count = 10**18
    min_z = None
    max_count = 0
    max_z = None
    sum_counts = 0

    for u in range(-80, 81):
        for v in range(-80, 81):
            if (u + v) & 1:
                continue
            if u * u + v * v <= 2:
                continue
            checked += 1
            cnt = 0
            for a, b in gp_coords:
                da = u - a
                db = v - b
                if -radius <= da <= radius and -radius <= db <= radius:
                    if is_gp[(da + radius) * size + (db + radius)]:
                        cnt += 1
            if cnt == 0:
                failures += 1
            sum_counts += cnt
            if cnt < min_count:
                min_count = cnt
                min_z = [u, v]
            if cnt > max_count:
                max_count = cnt
                max_z = [u, v]

    # Measure 2D Mutual Information I(X(z); Y(T - z)) both raw and conditioned on (1+i) & (2+i) mod-5 divisibility!
    # Pick two test targets T = 100 + 100i (divisible by 1+i and 2+i) vs T = 102 + 100i (coprime to 2+i, 1+2i)
    mi_2d = []
    for tu, tv in [(100, 100), (102, 100), (120, 120), (122, 118)]:
        raw = [0, 0, 0, 0]
        sift_1pi = [0, 0, 0, 0]  # (1+i) does not divide z or T-z
        sift_norm5 = [0, 0, 0, 0]  # coprime to (1+i) and (2+i) and (2-i)
        for a in range(-radius, radius + 1):
            da = tu - a
            if da < -radius or da > radius:
                continue
            for b in range(-radius, radius + 1):
                db = tv - b
                if db < -radius or db > radius:
                    continue
                x = is_gp[(a + radius) * size + (b + radius)]
                y = is_gp[(da + radius) * size + (db + radius)]
                idx = (x << 1) | y
                raw[idx] += 1
                if ((a + b) & 1) and ((da + db) & 1):
                    sift_1pi[idx] += 1
                    n1 = a * a + b * b
                    n2 = da * da + db * db
                    if (n1 % 5) and (n2 % 5) and (n1 % 3) and (n2 % 3):
                        sift_norm5[idx] += 1

        mi_raw = mutual_information_2x2(*raw)["I_XY"]
        mi_1pi = mutual_information_2x2(*sift_1pi)["I_XY"]
        mi_n5 = mutual_information_2x2(*sift_norm5)["I_XY"]
        tot_s = sum(sift_norm5)
        px = (sift_norm5[2] + sift_norm5[3]) / max(1, tot_s)
        py = (sift_norm5[1] + sift_norm5[3]) / max(1, tot_s)
        ce_mi = mutual_information_2x2(
            max(0, tot_s - (sift_norm5[2] + sift_norm5[3]) - (sift_norm5[1] + sift_norm5[3])),
            sift_norm5[1] + sift_norm5[3],
            sift_norm5[2] + sift_norm5[3],
            0,
        )["I_XY"]
        mi_2d.append(
            {
                "T": [tu, tv],
                "norm_T": tu * tu + tv * tv,
                "G_2d_ordered": raw[3],
                "I_raw_bits": round(mi_raw, 6),
                "I_sift_1plusi_bits": round(mi_1pi, 6),
                "I_sift_norm15_bits": round(mi_n5, 6),
                "I_ce_min_bits": round(ce_mi, 6),
                "ratio_ce_to_actual": round(ce_mi / max(1e-12, mi_n5), 2),
            }
        )

    return {
        "disk_box_radius": radius,
        "gaussian_primes_in_box": len(gp_coords),
        "even_targets_checked": checked,
        "failures": failures,
        "mean_G_2d_ordered": round(sum_counts / max(1, checked), 2),
        "min_G_2d": [min_z, min_count],
        "max_G_2d": [max_z, max_count],
        "gaussian_2d_mutual_information": mi_2d,
    }


def main() -> None:
    global _P, _O2, _B, _B_REV, _L, _IS_PRIME
    t0 = time.perf_counter()

    # Phase E0: 2D Gaussian Goldbach & 2D MI
    log("Part E0: Running 2D Gaussian-integer Z[i] Goldbach & 2D Mutual Information analysis...")
    gauss_res = _gaussian_2d_goldbach_analysis(radius=220)
    log(
        f"Part E0 finished: checked={gauss_res['even_targets_checked']:,} even Z[i], "
        f"failures={gauss_res['failures']}, mean_G2d={gauss_res['mean_G_2d_ordered']}"
    )

    # Phase E1: 100M-scale tables & bitmasks
    log("Part E1: Building 100M-scale tables & bitmasks (Omega=1, Omega=2, Liouville)...")
    spf, omega, _, primes = build_arithmetic_tables(MAX_N)
    is_prime = bytearray(MAX_N + 1)
    for p in primes:
        is_prime[p] = 1
    om2_bits = bytearray(1 if omega[m] == 2 else 0 for m in range(MAX_N + 1))
    liou_bits = bytearray(1 if (omega[m] & 1) else 0 for m in range(MAX_N + 1))
    liou_bits[0] = 0
    del spf, omega, primes

    _P, _, _L = pack_bits_lsb(is_prime)
    _O2, _, _ = pack_bits_lsb(om2_bits)
    _B, _B_REV, _ = pack_bits_lsb(liou_bits)
    _IS_PRIME = is_prime
    del om2_bits, liou_bits

    t_prep = time.perf_counter()
    log(f"100M bitmasks packed in {t_prep - t0:.2f}s")
    ctx = mp.get_context("fork")

    windows = [
        (100_000, 102_000),
        (500_000, 502_000),
        (2_000_000, 2_002_000),
        (10_000_000, 10_002_000),
        (25_000_000, 25_002_000),
        (50_000_000, 50_002_000),
        (75_000_000, 75_002_000),
        (99_998_000, 100_000_000),
    ]
    all_evens: List[int] = []
    win_meta = []
    for lo, hi in windows:
        vals = list(range(lo, hi + 1, 2))
        win_meta.append((lo, hi, len(vals)))
        all_evens.extend(vals)

    batches = [all_evens[i : i + 32] for i in range(0, len(all_evens), 32)]
    log(f"Running Part E1: {len(all_evens):,} even integers (100M-bit ops, {len(batches)} batches) across 12 cores...")
    by_T = {}
    done_cnt = 0
    with ctx.Pool(processes=12) as pool:
        for res in pool.imap_unordered(_e1_100m_batch_worker, batches):
            for row in res:
                by_T[row[0]] = row
            done_cnt += 1
            if done_cnt % 50 == 0 or done_cnt == len(batches):
                log(f"  Part E1 progress: {done_cnt}/{len(batches)} batches complete")

    e1_summaries = []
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
        row_s = {
            "window": [lo, hi],
            "count_2n": cnt,
            "rms_C_lambda_scaled_sqrtN": round(rms_lam * math.sqrt(lo), 4),
            "mean_omega1_scaled_sqrtN": round(mean_p * math.sqrt(lo), 3),
            "mean_omega2_scaled_sqrtN": round(mean_om2 * math.sqrt(lo), 3),
            "mean_omega1_shifted_lambda": round(mean_p, 8),
            "mean_omega2_shifted_lambda": round(mean_om2, 8),
        }
        e1_summaries.append(row_s)
        log(
            f"  [{lo:,}, {hi:,}]: C_lam*sqrtN={row_s['rms_C_lambda_scaled_sqrtN']}, "
            f"Om1*sqrtN={row_s['mean_omega1_scaled_sqrtN']}, Om2*sqrtN={row_s['mean_omega2_scaled_sqrtN']}"
        )

    t_e1 = time.perf_counter()
    log(f"Part E1 (100M scan) finished in {t_e1 - t_prep:.2f}s")

    # Part E2: M=2^23 (8,388,608) Exact FFTs at 2n ~ 4,194,000
    log("Part E2: Running 2x M=2^23 (8,388,608) exact FFTs at 2n ~ 4.19M...")
    fft_tasks = [
        (4_194_302, 1 << 23, 36),
        (4_194_120, 1 << 23, 36),
    ]
    with ctx.Pool(processes=2) as pool:
        e2_results = pool.map(_e2_fft_2p23_worker, fft_tasks)
    t_e2 = time.perf_counter()
    log(f"Part E2 (M=2^23 FFTs) finished in {t_e2 - t_e1:.2f}s")
    for f in e2_results:
        log(
            f"  2n={f['2n']:,} (M={f['fft_M']:,}): G={f['G_ord_exact']:,}, "
            f"H_phase_act={f['H_phase_actual']} vs MaxEnt_zero={f['von_mises_maxent_H_phase_for_zero']}"
        )

    # Free 100M state before 131K SA workers
    _P = _O2 = _B = _B_REV = 0
    _IS_PRIME = bytearray()

    # Part E3: High-scale 131K Stealth Pareto SA (12 parallel 2.5M-step runs)
    log("Part E3: Running 12 parallel 2.5M-step Stealth Pareto SA runs at 2n=131,040 & 131,066...")
    sa_tasks = [
        (131_066, 262_144, 20, 420, 0.0, 0.0, 2_500_000, 9001),
        (131_066, 262_144, 20, 420, 2.0, 0.0, 2_500_000, 9002),
        (131_066, 262_144, 20, 420, 8.0, 0.0, 2_500_000, 9003),
        (131_066, 262_144, 20, 840, 4.0, 0.5, 2_500_000, 9004),
        (131_066, 262_144, 20, 840, 10.0, 1.0, 2_500_000, 9005),
        (131_066, 262_144, 20, 420, 4.0, 1.0, 2_500_000, 9006),
        (131_040, 262_144, 20, 420, 0.0, 0.0, 2_500_000, 9007),
        (131_040, 262_144, 20, 420, 2.0, 0.0, 2_500_000, 9008),
        (131_040, 262_144, 20, 420, 8.0, 0.0, 2_500_000, 9009),
        (131_040, 262_144, 20, 840, 4.0, 0.5, 2_500_000, 9010),
        (131_040, 262_144, 20, 840, 10.0, 1.0, 2_500_000, 9011),
        (131_040, 262_144, 20, 420, 4.0, 1.0, 2_500_000, 9012),
    ]
    e3_results = []
    with ctx.Pool(processes=12) as pool:
        for res in pool.imap_unordered(_run_stealth_sa_task, sa_tasks):
            e3_results.append(res)
            m = res["metrics"]
            log(
                f"  SA T={res['2n']} d={res['delta']} b={res['beta_lam']} g={res['gamma_nbr']}: "
                f"G={m['G_ord_exact']}, nbr_L1={res['neighbor_L1_drift']}, "
                f"lam={m['mean_shifted_lambda']:.5f} (orig {res['orig_mean_shifted_lambda']:.5f}), "
                f"MI={m['sifted_MI_U210_bits']:.4f}, H_ph={m['H_phase_power_weighted']:.5f}"
            )

    t_end = time.perf_counter()
    out = {
        "elapsed_seconds": round(t_end - t0, 2),
        "max_n": MAX_N,
        "part_e0_gaussian_2d_goldbach": gauss_res,
        "part_e1_100m_omega1_vs_omega2": e1_summaries,
        "part_e2_fft_2p23_rigidity": e2_results,
        "part_e3_131k_stealth_pareto": sorted(
            e3_results, key=lambda r: (r["2n"], r["delta"], r["beta_lam"], r["gamma_nbr"])
        ),
    }
    out_path = (Path(__file__).resolve().parent / "exp12_results.json")
    out_path.write_text(json.dumps(out, indent=2))
    log(f"Saved {out_path} in {out['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
