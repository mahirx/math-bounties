"""Experiment 8: 20M-Scale Chowla-Goldbach, W=510510 Stratified MI, and M=2^21 FFT Rigidity."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

from info_rigidity_lib import (
    build_arithmetic_tables,
    entropy_from_counts,
    fft_radix2,
    kl_divergence_bits,
    mutual_information_2x2,
    normalized_spectral_entropy,
    pack_bits_lsb,
)
from exp6_zero_counterexample import _major_arc_bins

LOG_PATH = (Path(__file__).resolve().parent / "experiment_3h.log")
MAX_N = 20_000_000


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [Exp 8] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


# Global read-only state shared via fork COW
_P = 0
_P_REV = 0
_B = 0
_B_REV = 0
_MP = 0
_MP_REV = 0
_MN = 0
_MN_REV = 0
_O2 = 0
_O2_REV = 0
_L = 0
_IS_PRIME = bytearray()
_PRIMES: List[int] = []


def _chowla_batch_worker(even_list: List[int]) -> List[Tuple[int, int, int, int, int, int, int, int]]:
    L = _L
    P, P_rev = _P, _P_REV
    B, B_rev = _B, _B_REV
    Mp, Mp_rev = _MP, _MP_REV
    Mn, Mn_rev = _MN, _MN_REV
    O2, O2_rev = _O2, _O2_REV

    out: List[Tuple[int, int, int, int, int, int, int, int]] = []
    # Incremental mask reuse within sorted batch speeds up shift masking
    for T in even_list:
        shift = L - T
        mask = (1 << T) - 2
        P_t = P & mask
        pi_t = P_t.bit_count()

        g1_ord = (P_t & (P_rev >> shift)).bit_count()
        g_p_om2 = (P_t & (O2_rev >> shift)).bit_count()

        B_t = B & mask
        B_s = (B_rev >> shift) & mask
        diff_b = (B_t ^ B_s).bit_count()
        sum_lam = (T - 1) - 2 * diff_b

        Mp_t = Mp & mask
        Mn_t = Mn & mask
        Mp_s = (Mp_rev >> shift) & mask
        Mn_s = (Mn_rev >> shift) & mask
        sum_mu = (Mp_t & Mp_s).bit_count() + (Mn_t & Mn_s).bit_count() - 2 * (Mp_t & Mn_s).bit_count()

        p_lam_neg = (P_t & B_s).bit_count()
        sum_p_lam = pi_t - 2 * p_lam_neg
        sum_p_mu = (P_t & Mp_s).bit_count() - (P_t & Mn_s).bit_count()

        out.append((T, pi_t, g1_ord, g_p_om2, sum_lam, sum_mu, sum_p_lam, sum_p_mu))
    return out


def _stratified_mi_worker(T: int) -> Dict[str, object]:
    """Compute sifted MI up to W=510510 AND spatial-stratified MI (removing 1/ln^2 curvature)."""
    is_p = _IS_PRIME
    moduli = [2, 6, 30, 210, 2310, 30030, 510510]
    counts_by_W = {W: [0, 0, 0, 0] for W in moduli}

    # Also compute 16-bin spatial-stratified MI on U_2310 and U_30030
    n_bins = 16
    strat_2310 = [[0, 0, 0, 0] for _ in range(n_bins)]
    strat_30030 = [[0, 0, 0, 0] for _ in range(n_bins)]

    # Fast loop over odd m only (even m can't both be odd prime for T >= 6)
    # Also precompute gcd(m, 510510) using step-wise checks!
    # Even faster: test divisibility by primes <= 17 directly in Python (avoids math.gcd calls)
    for m in range(3, T - 2, 2):
        r = T - m
        x = is_p[m]
        y = is_p[r]
        idx = (x << 1) | y
        counts_by_W[2][idx] += 1

        if (m % 3) and (r % 3):
            counts_by_W[6][idx] += 1
            if (m % 5) and (r % 5):
                counts_by_W[30][idx] += 1
                if (m % 7) and (r % 7):
                    counts_by_W[210][idx] += 1
                    if (m % 11) and (r % 11):
                        counts_by_W[2310][idx] += 1
                        b = min(n_bins - 1, (m * n_bins) // T)
                        strat_2310[b][idx] += 1
                        if (m % 13) and (r % 13):
                            counts_by_W[30030][idx] += 1
                            strat_30030[b][idx] += 1
                            if (m % 17) and (r % 17):
                                counts_by_W[510510][idx] += 1

    crt_summary = {}
    for W in moduli:
        n00, n01, n10, n11 = counts_by_W[W]
        tot = n00 + n01 + n10 + n11
        mi = mutual_information_2x2(n00, n01, n10, n11)
        px = (n10 + n11) / max(1, tot)
        py = (n01 + n11) / max(1, tot)
        ce = mutual_information_2x2(
            max(0, tot - (n10 + n11) - (n01 + n11)),
            n01 + n11,
            n10 + n11,
            0,
        )
        crt_summary[str(W)] = {
            "support": tot,
            "n11": n11,
            "expected_indep": round(tot * px * py, 2),
            "I_actual_bits": mi["I_XY"],
            "I_ce_min_bits": ce["I_XY"],
            "ratio_ce_to_actual": round(ce["I_XY"] / max(1e-15, mi["I_XY"]), 1),
        }

    def _cond_strat_mi(bins: List[List[int]]) -> float:
        tot_s = sum(sum(c) for c in bins)
        acc = 0.0
        for c in bins:
            bt = sum(c)
            if bt > 0:
                acc += (bt / tot_s) * mutual_information_2x2(c[0], c[1], c[2], c[3])["I_XY"]
        return acc

    return {
        "2n": T,
        "gcd_2n_210": math.gcd(T, 210),
        "crt_levels": crt_summary,
        "stratified_16bin_I_U2310_bits": _cond_strat_mi(strat_2310),
        "stratified_16bin_I_U30030_bits": _cond_strat_mi(strat_30030),
    }


def _fft_worker(task: Tuple[int, int, int]) -> Dict[str, object]:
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
    sum_pow2 = 0.0
    minor_powers: List[float] = []
    phase_power_bins = [0.0] * 36

    for k in range(M):
        s_k = spec[k]
        ang = 2.0 * math.pi * ((k * T) % M) / M
        z = (s_k * s_k) * complex(math.cos(ang), math.sin(ang))
        contrib = z.real / M
        pow_k = abs(s_k) ** 2
        sum_pow2 += pow_k * pow_k
        if k in major_bins:
            g_major += contrib
        else:
            g_minor += contrib
            e_minor += pow_k / M
            minor_powers.append(pow_k)
            theta = math.atan2(z.imag, z.real)
            b = min(35, max(0, int((theta + math.pi) / (2.0 * math.pi) * 36)))
            phase_power_bins[b] += pow_k

    g_exact = sum(1 for m in range(2, T) if is_p[m] and is_p[T - m])
    if abs((g_major + g_minor) - g_exact) > 1e-2:
        raise AssertionError(f"FFT mismatch at T={T}: {g_major+g_minor} vs {g_exact}")

    tot_pp = sum(phase_power_bins)
    inv_pp = 1.0 / max(1e-12, tot_pp)
    h_phase_pw = (
        -sum((p * inv_pp) * math.log2(p * inv_pp) for p in phase_power_bins if p > 0.0)
        / math.log2(36)
    )
    tot_mp = sum(minor_powers)
    inv_mp = 1.0 / max(1e-12, tot_mp)
    h_minor_amp = (
        -sum((p * inv_mp) * math.log2(p * inv_mp) for p in minor_powers if p > 0.0)
        / math.log2(max(2, len(minor_powers)))
    )
    add_e = sum_pow2 / M
    exp_tri = (pi_t ** 4) / (1.5 * T) + 2.0 * (pi_t ** 2)

    return {
        "2n": T,
        "gcd_2n_210": math.gcd(T, 210),
        "fft_M": M,
        "Q_major": Q,
        "pi_lt_2n": pi_t,
        "G_ord_exact": g_exact,
        "G_major": round(g_major, 2),
        "G_minor": round(g_minor, 2),
        "minor_arc_L2_energy": round(e_minor, 2),
        "actual_minor_phase_alignment": round(g_minor / max(1e-12, e_minor), 6),
        "required_minor_phase_alignment_for_zero": round(g_major / max(1e-12, e_minor), 6),
        "H_spec_full": round(h_spec, 6),
        "H_spec_minor_amp": round(h_minor_amp, 6),
        "H_phase_power_weighted": round(h_phase_pw, 6),
        "additive_energy_ratio_vs_tri": round(add_e / max(1.0, exp_tri), 4),
    }


def main() -> None:
    global _P, _P_REV, _B, _B_REV, _MP, _MP_REV, _MN, _MN_REV, _O2, _O2_REV, _L, _IS_PRIME, _PRIMES
    t0 = time.perf_counter()
    log(f"Starting 20M-scale build & bitmask packing...")
    spf, omega, mu, primes = build_arithmetic_tables(MAX_N)
    is_prime = bytearray(MAX_N + 1)
    for p in primes:
        is_prime[p] = 1

    liou_bits = bytearray(1 if (omega[m] & 1) else 0 for m in range(MAX_N + 1))
    liou_bits[0] = 0
    mu_pos = bytearray(1 if mu[m] == 1 else 0 for m in range(MAX_N + 1))
    mu_neg = bytearray(1 if mu[m] == -1 else 0 for m in range(MAX_N + 1))
    om2_bits = bytearray(1 if omega[m] == 2 else 0 for m in range(MAX_N + 1))

    _P, _P_REV, _L = pack_bits_lsb(is_prime)
    _B, _B_REV, _ = pack_bits_lsb(liou_bits)
    _MP, _MP_REV, _ = pack_bits_lsb(mu_pos)
    _MN, _MN_REV, _ = pack_bits_lsb(mu_neg)
    _O2, _O2_REV, _ = pack_bits_lsb(om2_bits)
    _IS_PRIME = is_prime
    _PRIMES = primes

    # Free large intermediate arrays no longer needed before forking
    del spf, omega, mu, liou_bits, mu_pos, mu_neg, om2_bits

    t_prep = time.perf_counter()
    log(f"Tables & 20M-bit masks ready in {t_prep - t0:.2f}s (primes={len(primes):,})")

    ctx = mp.get_context("fork")

    # Part A1: 20M-scale Chowla-Goldbach scan across 8 windows (5,000 evens each = 40,000 evens)
    windows = [
        (50_000, 60_000),
        (200_000, 210_000),
        (500_000, 510_000),
        (1_000_000, 1_010_000),
        (2_000_000, 2_010_000),
        (5_000_000, 5_010_000),
        (10_000_000, 10_010_000),
        (19_990_000, 20_000_000),
    ]
    all_evens: List[int] = []
    win_meta = []
    for lo, hi in windows:
        # 5,001 evens per window
        vals = list(range(lo, hi + 1, 2))
        win_meta.append((lo, hi, len(vals)))
        all_evens.extend(vals)

    batches = [all_evens[i : i + 128] for i in range(0, len(all_evens), 128)]
    log(f"Running Part A1: {len(all_evens):,} even integers across 12 forked cores ({len(batches)} batches)...")
    by_T = {}
    with ctx.Pool(processes=12) as pool:
        for res in pool.imap_unordered(_chowla_batch_worker, batches):
            for row in res:
                by_T[row[0]] = row

    chowla_summaries = []
    for lo, hi, cnt in win_meta:
        c_lams, c_mus, p_lams, p_mus, om2_ratios = [], [], [], [], []
        for T in range(lo, hi + 1, 2):
            _, pi_t, g1, g_om2, s_lam, s_mu, sp_lam, sp_mu = by_T[T]
            c_lams.append(s_lam / (T - 1))
            c_mus.append(s_mu / (T - 1))
            p_lams.append(sp_lam / pi_t)
            p_mus.append(sp_mu / pi_t)
            if g1 > 0:
                om2_ratios.append(g_om2 / g1)

        rms_lam = math.sqrt(sum(x * x for x in c_lams) / cnt)
        rms_mu = math.sqrt(sum(x * x for x in c_mus) / cnt)
        rms_plam = math.sqrt(sum(x * x for x in p_lams) / cnt)
        rms_pmu = math.sqrt(sum(x * x for x in p_mus) / cnt)
        mean_plam = sum(p_lams) / cnt
        row_sum = {
            "window": [lo, hi],
            "count_2n": cnt,
            "mean_C_lambda": round(sum(c_lams) / cnt, 7),
            "rms_C_lambda": round(rms_lam, 7),
            "rms_C_lambda_scaled_sqrtN": round(rms_lam * math.sqrt(lo), 4),
            "mean_C_mu": round(sum(c_mus) / cnt, 7),
            "rms_C_mu": round(rms_mu, 7),
            "mean_prime_shifted_lambda": round(mean_plam, 7),
            "mean_prime_shifted_lambda_scaled_sqrtN": round(mean_plam * math.sqrt(lo), 3),
            "rms_prime_shifted_lambda": round(rms_plam, 7),
            "rms_prime_shifted_lambda_scaled_sqrt_pi": round(rms_plam * math.sqrt(lo / math.log(lo)), 4),
            "mean_prime_shifted_mu": round(sum(p_mus) / cnt, 7),
            "rms_prime_shifted_mu": round(rms_pmu, 7),
            "mean_G_om2_over_G1": round(sum(om2_ratios) / len(om2_ratios), 4),
        }
        chowla_summaries.append(row_sum)
        log(
            f"  Window [{lo:,}, {hi:,}]: rms_C_lam*sqrtN={row_sum['rms_C_lambda_scaled_sqrtN']}, "
            f"mean_p_lam={row_sum['mean_prime_shifted_lambda']} (x sqrtN={row_sum['mean_prime_shifted_lambda_scaled_sqrtN']})"
        )

    t_a1 = time.perf_counter()
    log(f"Part A1 finished in {t_a1 - t_prep:.2f}s")

    # Part A2: Stratified MI up to W=510510 & 20M
    mi_targets = [
        200_002, 200_130,
        1_000_002, 1_000_230,
        5_000_002, 5_000_100,
        10_000_002, 10_000_230,
        19_999_998, 19_999_830,
    ]
    log(f"Running Part A2: W=510510 & 16-bin spatial-stratified MI on {len(mi_targets)} targets...")
    with ctx.Pool(processes=10) as pool:
        mi_results = pool.map(_stratified_mi_worker, mi_targets)
    t_a2 = time.perf_counter()
    log(f"Part A2 finished in {t_a2 - t_a1:.2f}s")
    for r in mi_results:
        log(
            f"  2n={r['2n']:,} (gcd210={r['gcd_2n_210']}): "
            f"I(U510510)={r['crt_levels']['510510']['I_actual_bits']:.2e} vs CE_min={r['crt_levels']['510510']['I_ce_min_bits']:.4f} "
            f"({r['crt_levels']['510510']['ratio_ce_to_actual']}x), strat16_U30030={r['stratified_16bin_I_U30030_bits']:.2e}"
        )

    # Part A3: M=2^20 and M=2^21 FFT Spectral Rigidity
    fft_tasks = [
        (524_282, 1 << 20, 24),
        (524_160, 1 << 20, 24),
        (1_048_570, 1 << 21, 28),
        (1_048_530, 1 << 21, 28),
    ]
    log(f"Running Part A3: High-resolution FFTs up to M=2^21 (2,097,152) on {len(fft_tasks)} targets...")
    with ctx.Pool(processes=4) as pool:
        fft_results = pool.map(_fft_worker, fft_tasks)
    t_a3 = time.perf_counter()
    log(f"Part A3 finished in {t_a3 - t_a2:.2f}s")
    for f in fft_results:
        log(
            f"  2n={f['2n']:,} (M={f['fft_M']:,}): G={f['G_ord_exact']:,}, "
            f"actual_align={f['actual_minor_phase_alignment']}, req_zero={f['required_minor_phase_alignment_for_zero']}, "
            f"H_phase_pw={f['H_phase_power_weighted']}"
        )

    results = {
        "elapsed_seconds": round(t_a3 - t0, 2),
        "max_n": MAX_N,
        "part_a1_chowla_20m": chowla_summaries,
        "part_a2_stratified_mi_510510": mi_results,
        "part_a3_fft_2p21_rigidity": fft_results,
    }
    out_path = (Path(__file__).resolve().parent / "exp8_results.json")
    out_path.write_text(json.dumps(results, indent=2))
    log(f"Saved {out_path} (total {results['elapsed_seconds']}s)")


if __name__ == "__main__":
    main()
