"""Experiment 7: Mixing Information Theory (MI, Entropy) and Zero-Counterexample Spectral Rigidity."""

from __future__ import annotations

import json
import math
import random
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from info_rigidity_lib import (
    build_arithmetic_tables,
    entropy_from_counts,
    fft_radix2,
    kl_divergence_bits,
    mutual_information_2x2,
    normalized_spectral_entropy,
)
from exp6_zero_counterexample import _adversarial_minimize_goldbach, _major_arc_bins


def _build_adversarial_zero_set(T: int, W: int, delta: int, primes: List[int], seed: int) -> Tuple[bytearray, Dict[str, object]]:
    """Return indicator bytearray of size T (0..T-1) for an adversarial Zero-Goldbach perturbation."""
    rng = random.Random(seed)
    orig_primes = [p for p in primes if 3 <= p <= T - 3]
    in_set = bytearray(T)
    for p in orig_primes:
        in_set[p] = 1

    cur_g_ord = sum(1 for p in orig_primes if in_set[T - p])
    pos = list(orig_primes)
    n_p = len(pos)

    indices = list(range(n_p))
    rng.shuffle(indices)
    for idx in indices:
        p = pos[idx]
        if not in_set[T - p]:
            continue
        orig_p = orig_primes[idx]
        lo = max(3, orig_p - delta)
        hi = min(T - 3, orig_p + delta)
        start = lo + ((orig_p - lo) % W)
        span = (hi - start) // W + 1
        if span <= 1:
            continue
        best_q = -1
        for _ in range(min(32, span)):
            q = start + rng.randrange(span) * W
            if q != T - q and not in_set[q] and not in_set[T - q]:
                best_q = q
                break
        if best_q != -1:
            in_set[p] = 0
            in_set[best_q] = 1
            pos[idx] = best_q
            cur_g_ord -= 1 if p == T - p else 2
            if cur_g_ord <= 0:
                break

    step = 0
    while cur_g_ord > 0 and step < 250_000:
        step += 1
        idx = rng.randrange(n_p)
        p = pos[idx]
        if step % 4 != 0 and not in_set[T - p]:
            for _ in range(12):
                cand_idx = rng.randrange(n_p)
                if in_set[T - pos[cand_idx]]:
                    idx = cand_idx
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
        old_hit = 1 if in_set[T - p] else 0
        in_set[p] = 0
        loss = 1 if (p == T - p) else (2 if old_hit else 0)
        gain = 1 if (q == T - q) else (2 if in_set[T - q] else 0)
        dg = gain - loss
        if dg < 0 or (dg == 0 and (old_hit or (p != orig_p and abs(q - orig_p) <= abs(p - orig_p)) or rng.random() < 0.05)):
            in_set[q] = 1
            pos[idx] = q
            cur_g_ord += dg
        else:
            in_set[p] = 1

    moved = sum(1 for a, b in zip(orig_primes, pos) if a != b)
    meta = {
        "final_G_ord": cur_g_ord,
        "primes_moved": moved,
        "frac_moved": round(moved / max(1, n_p), 5),
    }
    return in_set, meta


def _build_cramer_crt_set(T: int, W: int, block_size: int, orig_primes: List[int], seed: int) -> bytearray:
    """Construct a random Cramér-CRT set matching exact prime counts per (block, residue mod W)."""
    rng = random.Random(seed)
    # Group orig_primes by (block_id, m % W)
    buckets: Dict[Tuple[int, int], int] = {}
    for p in orig_primes:
        key = (p // block_size, p % W)
        buckets[key] = buckets.get(key, 0) + 1

    out = bytearray(T)
    for (blk, res), cnt in buckets.items():
        lo = max(3, blk * block_size)
        hi = min(T - 3, (blk + 1) * block_size - 1)
        start = lo + ((res - lo) % W)
        cands = list(range(start, hi + 1, W))
        if len(cands) <= cnt:
            for c in cands:
                out[c] = 1
        else:
            for c in rng.sample(cands, cnt):
                out[c] = 1
    return out


def _build_parity_fake_set(T: int, omega: bytearray, spf, orig_primes: List[int], seed: int) -> bytearray:
    """Build a parity-fake set of exact same local count per block using sifted Omega in {1, 2}."""
    rng = random.Random(seed)
    z_cut = int(T ** (1.0 / 3.0))
    # All odd integers in [3, T-3] with min_pf > z_cut have Omega in {1, 2} (for small z_cut, mostly {1, 2})
    # Specifically filter omega[m] in (1, 2) and spf[m] > z_cut (so it mimics a 1/3-sifted set!)
    block_size = 420
    n_blocks = (T // block_size) + 1
    prime_counts = [0] * n_blocks
    for p in orig_primes:
        prime_counts[p // block_size] += 1

    cands_by_block: List[List[int]] = [[] for _ in range(n_blocks)]
    for m in range(3, T - 2, 2):
        if omega[m] <= 2 and spf[m] > z_cut:
            cands_by_block[m // block_size].append(m)

    out = bytearray(T)
    for b_idx, need in enumerate(prime_counts):
        if need == 0:
            continue
        cands = cands_by_block[b_idx]
        if len(cands) <= need:
            for c in cands:
                out[c] = 1
        else:
            for c in rng.sample(cands, need):
                out[c] = 1
    return out


def _build_pure_semiprime_set(T: int, omega: bytearray, orig_primes: List[int], seed: int) -> bytearray:
    """Build a pure Omega=2 semiprime set matched to exact local prime counts per block (W=210)."""
    rng = random.Random(seed)
    block_size = 2100
    W = 210
    buckets: Dict[Tuple[int, int], int] = {}
    for p in orig_primes:
        key = (p // block_size, p % W)
        buckets[key] = buckets.get(key, 0) + 1

    cands_by_key: Dict[Tuple[int, int], List[int]] = {k: [] for k in buckets}
    for m in range(3, T - 2, 2):
        if omega[m] == 2:
            key = (m // block_size, m % W)
            if key in cands_by_key:
                cands_by_key[key].append(m)

    out = bytearray(T)
    for key, need in buckets.items():
        cands = cands_by_key[key]
        if len(cands) <= need:
            for c in cands:
                out[c] = 1
        else:
            for c in rng.sample(cands, need):
                out[c] = 1
    return out


def _evaluate_joint_metrics(
    name: str,
    indicator: bytearray,
    omega: bytearray,
    T: int,
    M: int,
    Q: int,
    major_bins: set[int],
    W_mi: int = 210,
) -> Dict[str, object]:
    """Compute joint Phase-1 (MI, KL) and Phase-2 (FFT spectral entropy, phase entropy, alignment) metrics."""
    # 1. Spatial Mutual Information & KL on U_{W_mi}
    n00 = n01 = n10 = n11 = 0
    for m in range(3, T - 2, 2):
        if math.gcd(m, W_mi) == 1 and math.gcd(T - m, W_mi) == 1:
            x = indicator[m]
            y = indicator[T - m]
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

    tot = n00 + n01 + n10 + n11
    mi_info = mutual_information_2x2(n00, n01, n10, n11)
    px = (n10 + n11) / max(1, tot)
    py = (n01 + n11) / max(1, tot)
    p_act = [n00 / tot, n01 / tot, n10 / tot, n11 / tot]
    p_ind = [(1 - px) * (1 - py), (1 - px) * py, px * (1 - py), px * py]
    kl_ind = kl_divergence_bits(p_act, p_ind)

    # 2. Exact FFT spectrum, minor-arc spectral entropy, phase-angle entropy, and cosine bias
    arr = [0.0] * M
    for m in range(T):
        if indicator[m]:
            arr[m] = 1.0
    spec = fft_radix2(arr, inverse=False)
    h_spec_full = normalized_spectral_entropy(spec, exclude_dc=True)

    minor_powers: List[float] = []
    phase_bins = [0] * 36
    phase_power_bins = [0.0] * 36
    g_major = 0.0
    g_minor = 0.0
    e_minor = 0.0
    weighted_cos_sum = 0.0
    max_minor_pow = 0.0
    sum_pow2 = 0.0

    for k in range(M):
        s_k = spec[k]
        ang_shift = 2.0 * math.pi * ((k * T) % M) / M
        z = (s_k * s_k) * complex(math.cos(ang_shift), math.sin(ang_shift))
        contrib = z.real / M
        pow_k = abs(s_k) ** 2
        sum_pow2 += pow_k * pow_k
        if k in major_bins:
            g_major += contrib
        else:
            g_minor += contrib
            e_minor += pow_k / M
            minor_powers.append(pow_k)
            if pow_k > max_minor_pow:
                max_minor_pow = pow_k
            theta = math.atan2(z.imag, z.real)  # in [-pi, pi]
            b = min(35, max(0, int((theta + math.pi) / (2.0 * math.pi) * 36)))
            phase_bins[b] += 1
            phase_power_bins[b] += pow_k
            weighted_cos_sum += z.real

    # Minor-arc amplitude spectral entropy
    tot_minor_pow = sum(minor_powers)
    inv_mp = 1.0 / max(1e-12, tot_minor_pow)
    h_minor_amp = (
        -sum((p * inv_mp) * math.log2(p * inv_mp) for p in minor_powers if p > 0.0)
        / math.log2(max(2, len(minor_powers)))
    )

    # Minor-arc phase entropy (unweighted and power-weighted)
    h_phase_unweighted = entropy_from_counts(phase_bins) / math.log2(36)
    tot_pp = sum(phase_power_bins)
    inv_pp = 1.0 / max(1e-12, tot_pp)
    h_phase_weighted = (
        -sum((p * inv_pp) * math.log2(p * inv_pp) for p in phase_power_bins if p > 0.0)
        / math.log2(36)
    )

    signed_minor_align = g_minor / max(1e-12, e_minor)
    crest_factor = math.sqrt(max_minor_pow / (tot_minor_pow / max(1, len(minor_powers))))

    g_ord_exact = sum(1 for m in range(T) if indicator[m] and indicator[T - m])
    sup = sum(indicator)
    additive_energy = sum_pow2 / M
    # Normalized additive energy excess over uniform random set of same size (|A|^4/T + 2*|A|^2)
    # Wait: for A subset of [0, T), E_+(A) = sum_{s} r_{A+A}(s)^2.
    # For random subset of density d=|A|/T, E[E_+] ~ |A|^4 / (1.5 * T) + 2*|A|^2 (triangular convolution of [0,T)).
    expected_tri_e = (sup**4) / (1.5 * T) + 2.0 * (sup**2)
    shifted_lam = sum((-1 if (omega[T - m] & 1) else 1) for m in range(1, T) if indicator[m]) / max(1, sup)

    return {
        "model": name,
        "support_size": sup,
        "G_ord_exact": g_ord_exact,
        "G_ord_sifted_U210": n11,
        "G_fft_check": round(g_major + g_minor, 2),
        "G_major": round(g_major, 2),
        "G_minor": round(g_minor, 2),
        "sifted_MI_U210_bits": round(mi_info["I_XY"], 7),
        "sifted_KL_indep_bits": round(kl_ind, 7),
        "H_spec_full": round(h_spec_full, 6),
        "H_spec_minor_amp": round(h_minor_amp, 6),
        "H_phase_unweighted": round(h_phase_unweighted, 6),
        "H_phase_power_weighted": round(h_phase_weighted, 6),
        "signed_minor_phase_alignment": round(signed_minor_align, 6),
        "minor_crest_factor": round(crest_factor, 3),
        "additive_energy_E4": round(additive_energy, 1),
        "additive_energy_ratio_vs_tri": round(additive_energy / max(1.0, expected_tri_e), 4),
        "mean_shifted_lambda": round(shifted_lam, 6),
    }


def _analyze_target_bundle(task: Tuple[int, int, int, int]) -> Dict[str, object]:
    T, M, Q, seed = task
    spf, omega, _, primes = build_arithmetic_tables(T)
    orig_primes = [p for p in primes if 3 <= p <= T - 3]
    major_bins = _major_arc_bins(M, T, Q)

    # 1. True primes
    true_ind = bytearray(T)
    for p in orig_primes:
        true_ind[p] = 1

    # 2. Adversarial Zero-Goldbach (minimal perturbation delta=840, W=30)
    adv_min_ind, adv_min_meta = _build_adversarial_zero_set(T, 30, 840, primes, seed + 1)

    # 3. Adversarial Zero-Goldbach (tight local perturbation delta=300, W=30)
    adv_tight_ind, adv_tight_meta = _build_adversarial_zero_set(T, 30, 300, primes, seed + 2)

    # 4. Cramér-CRT random baseline matching exact block=2100, W=210 counts
    cramer_ind = _build_cramer_crt_set(T, 210, 2100, orig_primes, seed + 3)

    # 5. Parity-Fake (Omega in {1, 2}, sifted > T^(1/3))
    parity_fake_ind = _build_parity_fake_set(T, omega, spf, orig_primes, seed + 4)

    # 6. Pure Semiprimes (Omega == 2, density-matched mod 210)
    pure_semiprime_ind = _build_pure_semiprime_set(T, omega, orig_primes, seed + 5)

    models = [
        ("true_primes", true_ind),
        ("zero_goldbach_minimal_d840", adv_min_ind),
        ("zero_goldbach_tight_d300", adv_tight_ind),
        ("cramer_crt_random", cramer_ind),
        ("parity_fake_omega12", parity_fake_ind),
        ("pure_semiprimes_omega2", pure_semiprime_ind),
    ]
    evals = [_evaluate_joint_metrics(name, ind, omega, T, M, Q, major_bins) for name, ind in models]
    return {
        "2n": T,
        "gcd_2n_210": math.gcd(T, 210),
        "fft_M": M,
        "Q_major": Q,
        "adv_min_meta": adv_min_meta,
        "adv_tight_meta": adv_tight_meta,
        "comparisons": evals,
    }


def main() -> None:
    t0 = time.perf_counter()
    # Run across 6 targets spanning low-comet (gcd=2) and high-comet (gcd=210) up to 131,066
    tasks = [
        (16_382, 32_768, 12, 100),
        (16_380, 32_768, 12, 200),
        (65_534, 131_072, 16, 300),
        (65_520, 131_072, 16, 400),
        (131_066, 262_144, 20, 500),
        (131_040, 262_144, 20, 600),
    ]
    with Pool(processes=12) as pool:
        bundles = pool.map(_analyze_target_bundle, tasks)

    t1 = time.perf_counter()
    results = {
        "elapsed_seconds": round(t1 - t0, 2),
        "target_bundles": bundles,
    }
    out_path = (Path(__file__).resolve().parent / "exp7_results.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"[Exp 7] Complete in {results['elapsed_seconds']}s -> {out_path}")


if __name__ == "__main__":
    main()
