"""Experiment 5: Entropy, Mutual Information, and Chowla-Goldbach Parity Leakage."""

from __future__ import annotations

import json
import math
import random
import time
import zlib
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Tuple

from info_rigidity_lib import (
    binary_entropy,
    build_arithmetic_tables,
    entropy_from_counts,
    kl_divergence_bits,
    mutual_information_2x2,
    pack_bits_lsb,
)

MAX_N = 2_000_000

# Worker globals (initialized via fork / initializer)
_G_PRIME_MASK = 0
_G_PRIME_REV = 0
_G_LIOUVILLE_BIT = 0
_G_LIOUVILLE_REV = 0
_G_MU_POS = 0
_G_MU_POS_REV = 0
_G_MU_NEG = 0
_G_MU_NEG_REV = 0
_G_OMEGA2_MASK = 0
_G_OMEGA2_REV = 0
_G_L = 0
_G_IS_PRIME = bytearray()


def _init_worker(
    prime_mask: int,
    prime_rev: int,
    liou_bit: int,
    liou_rev: int,
    mu_pos: int,
    mu_pos_rev: int,
    mu_neg: int,
    mu_neg_rev: int,
    om2_mask: int,
    om2_rev: int,
    limit: int,
    is_prime: bytearray,
) -> None:
    global _G_PRIME_MASK, _G_PRIME_REV
    global _G_LIOUVILLE_BIT, _G_LIOUVILLE_REV
    global _G_MU_POS, _G_MU_POS_REV, _G_MU_NEG, _G_MU_NEG_REV
    global _G_OMEGA2_MASK, _G_OMEGA2_REV, _G_L, _G_IS_PRIME
    _G_PRIME_MASK = prime_mask
    _G_PRIME_REV = prime_rev
    _G_LIOUVILLE_BIT = liou_bit
    _G_LIOUVILLE_REV = liou_rev
    _G_MU_POS = mu_pos
    _G_MU_POS_REV = mu_pos_rev
    _G_MU_NEG = mu_neg
    _G_MU_NEG_REV = mu_neg_rev
    _G_OMEGA2_MASK = om2_mask
    _G_OMEGA2_REV = om2_rev
    _G_L = limit
    _G_IS_PRIME = is_prime


def _bitmask_chowla_batch(even_list: List[int]) -> List[Tuple[int, int, int, int, int, int, int]]:
    """Compute exact G1, G_om2, pi(T-1), sum_lambda, sum_mu, sum_p_lambda, sum_p_mu for batch."""
    L = _G_L
    P = _G_PRIME_MASK
    P_rev = _G_PRIME_REV
    B = _G_LIOUVILLE_BIT
    B_rev = _G_LIOUVILLE_REV
    Mp = _G_MU_POS
    Mp_rev = _G_MU_POS_REV
    Mn = _G_MU_NEG
    Mn_rev = _G_MU_NEG_REV
    O2 = _G_OMEGA2_MASK
    O2_rev = _G_OMEGA2_REV

    out: List[Tuple[int, int, int, int, int, int, int]] = []
    for T in even_list:
        shift = L - T
        mask = (1 << T) - 2  # bits 1..T-1
        P_t = P & mask
        pi_t = P_t.bit_count()

        # 1. Exact ordered Goldbach pairs G1_ord(T) and P + Omega2 pairs
        g1_ord = (P_t & (P_rev >> shift)).bit_count()
        g_p_om2 = (P_t & (O2_rev >> shift)).bit_count()

        # 2. Full Chowla Liouville: sum_{m=1}^{T-1} lambda(m) lambda(T-m)
        B_t = B & mask
        B_shift = (B_rev >> shift) & mask
        diff_b = (B_t ^ B_shift).bit_count()
        sum_lam = (T - 1) - 2 * diff_b

        # 3. Full Chowla Mobius: sum_{m=1}^{T-1} mu(m) mu(T-m)
        Mp_t = Mp & mask
        Mn_t = Mn & mask
        Mp_s = (Mp_rev >> shift) & mask
        Mn_s = (Mn_rev >> shift) & mask
        sum_mu = (Mp_t & Mp_s).bit_count() + (Mn_t & Mn_s).bit_count() - 2 * (Mp_t & Mn_s).bit_count()

        # 4. Prime-shifted Liouville & Mobius: sum_{p < T} lambda(T-p), sum_{p < T} mu(T-p)
        p_lam_neg = (P_t & B_shift).bit_count()
        sum_p_lam = pi_t - 2 * p_lam_neg
        sum_p_mu = (P_t & Mp_s).bit_count() - (P_t & Mn_s).bit_count()

        out.append((T, pi_t, g1_ord, g_p_om2, sum_lam, sum_mu, sum_p_lam, sum_p_mu))
    return out


def compute_crt_mi_for_target(T: int, is_prime: bytearray, moduli: List[int]) -> Dict[str, object]:
    """Compute raw MI, CRT-conditioned MI, sifted-support MI, and counterexample lower bound."""
    # Evaluate over m in 1..T-1
    n00 = n01 = n10 = n11 = 0
    for m in range(1, T):
        x = is_prime[m]
        y = is_prime[T - m]
        if x:
            if y:
                n11 += 1
            else:
                n10 += 1
        else:
            if y:
                n01 += 1
            else:
                n00 += 1

    raw_mi = mutual_information_2x2(n00, n01, n10, n11)
    tot = T - 1

    # Hypothetical counterexample MI if n11 -> 0 with same marginals px, py
    px = (n10 + n11) / tot
    py = (n01 + n11) / tot
    # Force p11 = 0, p10 = px, p01 = py, p00 = 1 - px - py (when px + py <= 1)
    ce_raw_mi = mutual_information_2x2(tot - (n10 + n11) - (n01 + n11), n01 + n11, n10 + n11, 0)

    crt_levels = {}
    for W in moduli:
        # Conditional MI I(X; Y | m mod W): sum_r P(r) I(X; Y | m == r mod W)
        # Plus sifted-support MI where gcd(m, W) == 1 and gcd(T - m, W) == 1
        by_res = [[0, 0, 0, 0] for _ in range(W)]
        sift_00 = sift_01 = sift_10 = sift_11 = 0
        for m in range(1, T):
            x = is_prime[m]
            y = is_prime[T - m]
            r = m % W
            cell = by_res[r]
            idx = (x << 1) | y
            cell[idx] += 1
            if math.gcd(r, W) == 1 and math.gcd((T - m) % W, W) == 1:
                if x:
                    if y:
                        sift_11 += 1
                    else:
                        sift_10 += 1
                else:
                    if y:
                        sift_01 += 1
                    else:
                        sift_00 += 1

        cond_mi = 0.0
        for cell in by_res:
            c_tot = cell[0] + cell[1] + cell[2] + cell[3]
            if c_tot > 0:
                mi_r = mutual_information_2x2(cell[0], cell[1], cell[2], cell[3])["I_XY"]
                cond_mi += (c_tot / tot) * mi_r

        sift_mi = mutual_information_2x2(sift_00, sift_01, sift_10, sift_11)
        sift_tot = sift_00 + sift_01 + sift_10 + sift_11
        sift_px = (sift_10 + sift_11) / max(1, sift_tot)
        sift_py = (sift_01 + sift_11) / max(1, sift_tot)
        ce_sift = mutual_information_2x2(
            max(0, sift_tot - (sift_10 + sift_11) - (sift_01 + sift_11)),
            sift_01 + sift_11,
            sift_10 + sift_11,
            0,
        )
        # KL divergence D_KL(counterexample || independent) on sifted support
        p_ind = [
            (1.0 - sift_px) * (1.0 - sift_py),
            (1.0 - sift_px) * sift_py,
            sift_px * (1.0 - sift_py),
            sift_px * sift_py,
        ]
        p_act = [sift_00 / sift_tot, sift_01 / sift_tot, sift_10 / sift_tot, sift_11 / sift_tot]
        p_ce = [max(0.0, 1.0 - sift_px - sift_py), sift_py, sift_px, 0.0]

        crt_levels[str(W)] = {
            "I_cond_mod_W_bits": cond_mi,
            "sifted_support_size": sift_tot,
            "sifted_n11": sift_11,
            "sifted_expected_indep": round(sift_tot * sift_px * sift_py, 2),
            "sifted_I_actual_bits": sift_mi["I_XY"],
            "sifted_I_counterexample_min_bits": ce_sift["I_XY"],
            "ratio_ce_to_actual": round(ce_sift["I_XY"] / max(1e-15, sift_mi["I_XY"]), 2),
            "KL_actual_vs_indep_bits": kl_divergence_bits(p_act, p_ind),
            "KL_counterexample_vs_indep_bits": kl_divergence_bits(p_ce, p_ind),
        }

    return {
        "2n": T,
        "gcd_2n_210": math.gcd(T, 210),
        "raw_n11_ordered": n11,
        "raw_I_bits": raw_mi["I_XY"],
        "raw_I_counterexample_min_bits": ce_raw_mi["I_XY"],
        "H_X_bits": raw_mi["H_X"],
        "crt_levels": crt_levels,
    }


def block_entropy_and_compression(T: int, is_prime: bytearray, omega: bytearray, primes: List[int]) -> Dict[str, object]:
    """Measure block Shannon entropies and zlib compressibility of Y(T-p) along primes p < T."""
    seq_y = bytearray(is_prime[T - p] for p in primes if p < T)
    seq_lam = bytearray(1 if (omega[T - p] & 1) else 0 for p in primes if p < T)
    n_p = len(seq_y)

    # Shuffled baseline with exact same count of 1s
    rng = random.Random(42 + T)
    shuf_y = bytearray(seq_y)
    rng.shuffle(shuf_y)
    shuf_lam = bytearray(seq_lam)
    rng.shuffle(shuf_lam)

    def _kmer_rates(seq: bytearray) -> Dict[str, float]:
        out = {}
        for k in (1, 2, 4, 8):
            counts: Dict[int, int] = {}
            mask = (1 << k) - 1
            val = 0
            for idx, b in enumerate(seq):
                val = ((val << 1) | b) & mask
                if idx >= k - 1:
                    counts[val] = counts.get(val, 0) + 1
            h_k = entropy_from_counts(counts.values())
            out[f"H_{k}_per_bit"] = round(h_k / k, 6)
        return out

    # Pack bits to bytes for meaningful zlib compression
    def _pack_bytes(seq: bytearray) -> bytes:
        pad = (-len(seq)) % 8
        padded = seq + bytearray(pad)
        out = bytearray(len(padded) // 8)
        for i in range(0, len(padded), 8):
            byte = 0
            for j in range(8):
                byte = (byte << 1) | padded[i + j]
            out[i // 8] = byte
        return bytes(out)

    raw_bytes_y = _pack_bytes(seq_y)
    shuf_bytes_y = _pack_bytes(shuf_y)
    raw_bytes_lam = _pack_bytes(seq_lam)
    shuf_bytes_lam = _pack_bytes(shuf_lam)

    comp_y = len(zlib.compress(raw_bytes_y, level=9)) / len(raw_bytes_y)
    comp_y_shuf = len(zlib.compress(shuf_bytes_y, level=9)) / len(shuf_bytes_y)
    comp_lam = len(zlib.compress(raw_bytes_lam, level=9)) / len(raw_bytes_lam)
    comp_lam_shuf = len(zlib.compress(shuf_bytes_lam, level=9)) / len(shuf_bytes_lam)

    return {
        "2n": T,
        "gcd_2n_210": math.gcd(T, 210),
        "num_primes_lt_2n": n_p,
        "prime_reflection_Y": {
            "ones": sum(seq_y),
            "kmer_actual": _kmer_rates(seq_y),
            "kmer_shuffled": _kmer_rates(shuf_y),
            "zlib_ratio_actual": round(comp_y, 5),
            "zlib_ratio_shuffled": round(comp_y_shuf, 5),
        },
        "parity_reflection_lambda": {
            "ones_odd_Omega": sum(seq_lam),
            "kmer_actual": _kmer_rates(seq_lam),
            "kmer_shuffled": _kmer_rates(shuf_lam),
            "zlib_ratio_actual": round(comp_lam, 5),
            "zlib_ratio_shuffled": round(comp_lam_shuf, 5),
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    spf, omega, mu, primes = build_arithmetic_tables(MAX_N)
    is_prime = bytearray(MAX_N + 1)
    for p in primes:
        is_prime[p] = 1

    liou_bits = bytearray(1 if (omega[m] & 1) else 0 for m in range(MAX_N + 1))
    liou_bits[0] = 0
    mu_pos_bits = bytearray(1 if mu[m] == 1 else 0 for m in range(MAX_N + 1))
    mu_neg_bits = bytearray(1 if mu[m] == -1 else 0 for m in range(MAX_N + 1))
    om2_bits = bytearray(1 if omega[m] == 2 else 0 for m in range(MAX_N + 1))

    P, P_rev, L = pack_bits_lsb(is_prime)
    B, B_rev, _ = pack_bits_lsb(liou_bits)
    Mp, Mp_rev, _ = pack_bits_lsb(mu_pos_bits)
    Mn, Mn_rev, _ = pack_bits_lsb(mu_neg_bits)
    O2, O2_rev, _ = pack_bits_lsb(om2_bits)
    t_prep = time.perf_counter()
    print(f"[Exp 5] Prepared tables & bitmasks up to {MAX_N:,} in {t_prep - t0:.2f}s")

    # Part A: CRT Mutual Information across scales and residue classes
    mi_targets = [
        10_002, 10_080,
        50_002, 50_190,
        200_002, 200_130,
        500_002, 500_010,
        1_000_002, 1_000_230,
        2_000_000, 1_999_830,
    ]
    moduli = [2, 6, 30, 210, 2310]
    mi_results = [compute_crt_mi_for_target(T, is_prime, moduli) for T in mi_targets]
    t_mi = time.perf_counter()
    print(f"[Exp 5] Part A (CRT MI) finished in {t_mi - t_prep:.2f}s")

    # Part B: 12-core bitmask Chowla-Goldbach parity scan across scales
    scale_windows = [
        (10_000, 12_000, 2),
        (50_000, 52_000, 2),
        (200_000, 202_000, 2),
        (500_000, 502_000, 2),
        (1_000_000, 1_002_000, 2),
        (1_998_000, 2_000_000, 2),
    ]
    all_tasks: List[int] = []
    window_ranges = []
    for lo, hi, step in scale_windows:
        vals = list(range(lo, hi + 1, step))
        window_ranges.append((lo, hi, len(vals)))
        all_tasks.extend(vals)

    # Split into fine batches for 12 cores
    batch_size = 64
    batches = [all_tasks[i : i + batch_size] for i in range(0, len(all_tasks), batch_size)]
    raw_rows: List[Tuple[int, int, int, int, int, int, int, int]] = []
    with Pool(
        processes=12,
        initializer=_init_worker,
        initargs=(P, P_rev, B, B_rev, Mp, Mp_rev, Mn, Mn_rev, O2, O2_rev, L, is_prime),
    ) as pool:
        for res in pool.map(_bitmask_chowla_batch, batches):
            raw_rows.extend(res)

    by_T = {row[0]: row for row in raw_rows}
    chowla_summaries = []
    for lo, hi, count in window_ranges:
        c_lam_vals = []
        c_mu_vals = []
        p_lam_vals = []
        p_mu_vals = []
        mod4_0_clam = []
        mod4_2_clam = []
        gcd3_clam = []
        nogcd3_clam = []
        g1_to_om2_ratios = []
        for T in range(lo, hi + 1, 2):
            _, pi_t, g1_ord, g_p_om2, sum_lam, sum_mu, sum_p_lam, sum_p_mu = by_T[T]
            c_lam = sum_lam / (T - 1)
            c_mu = sum_mu / (T - 1)
            p_lam = sum_p_lam / pi_t
            p_mu = sum_p_mu / pi_t
            c_lam_vals.append(c_lam)
            c_mu_vals.append(c_mu)
            p_lam_vals.append(p_lam)
            p_mu_vals.append(p_mu)
            if T % 4 == 0:
                mod4_0_clam.append(c_lam)
            else:
                mod4_2_clam.append(c_lam)
            if T % 3 == 0:
                gcd3_clam.append(c_lam)
            else:
                nogcd3_clam.append(c_lam)
            if g1_ord > 0:
                g1_to_om2_ratios.append(g_p_om2 / g1_ord)

        def _rms(xs: List[float]) -> float:
            return math.sqrt(sum(x * x for x in xs) / len(xs))

        chowla_summaries.append(
            {
                "window": [lo, hi],
                "count_2n": count,
                "mean_C_lambda": round(sum(c_lam_vals) / count, 6),
                "rms_C_lambda": round(_rms(c_lam_vals), 6),
                "rms_C_lambda_scaled_sqrtN": round(_rms(c_lam_vals) * math.sqrt(lo), 4),
                "mean_C_lambda_mod4_0": round(sum(mod4_0_clam) / len(mod4_0_clam), 6),
                "mean_C_lambda_mod4_2": round(sum(mod4_2_clam) / len(mod4_2_clam), 6),
                "mean_C_lambda_div3": round(sum(gcd3_clam) / len(gcd3_clam), 6),
                "mean_C_lambda_ndiv3": round(sum(nogcd3_clam) / len(nogcd3_clam), 6),
                "mean_C_mu": round(sum(c_mu_vals) / count, 6),
                "rms_C_mu": round(_rms(c_mu_vals), 6),
                "mean_prime_shifted_lambda": round(sum(p_lam_vals) / count, 6),
                "rms_prime_shifted_lambda": round(_rms(p_lam_vals), 6),
                "rms_prime_shifted_lambda_scaled_sqrt_pi": round(
                    _rms(p_lam_vals) * math.sqrt(lo / math.log(lo)), 4
                ),
                "mean_prime_shifted_mu": round(sum(p_mu_vals) / count, 6),
                "rms_prime_shifted_mu": round(_rms(p_mu_vals), 6),
                "mean_G_om2_over_G1": round(sum(g1_to_om2_ratios) / len(g1_to_om2_ratios), 4),
            }
        )
    t_chowla = time.perf_counter()
    print(f"[Exp 5] Part B (12-core Chowla-Goldbach scan) finished in {t_chowla - t_mi:.2f}s")

    # Part C: Block-entropy and zlib compressibility along primes
    comp_targets = [100_002, 500_010, 1_000_002, 2_000_000]
    compression_results = [block_entropy_and_compression(T, is_prime, omega, primes) for T in comp_targets]
    t_end = time.perf_counter()

    results = {
        "elapsed_seconds": round(t_end - t0, 2),
        "max_n": MAX_N,
        "part_a_crt_mutual_information": mi_results,
        "part_b_chowla_goldbach_parity": chowla_summaries,
        "part_c_block_entropy_and_compression": compression_results,
    }
    out_path = (Path(__file__).resolve().parent / "exp5_results.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"[Exp 5] Complete in {results['elapsed_seconds']}s -> {out_path}")


if __name__ == "__main__":
    main()
