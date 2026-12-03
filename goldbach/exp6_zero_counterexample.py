"""Experiment 6: Zero-Counterexample Rigidity — Spectral & Adversarial Perturbation Analysis."""

from __future__ import annotations

import json
import math
import random
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Tuple

from info_rigidity_lib import (
    build_arithmetic_tables,
    fft_radix2,
    normalized_spectral_entropy,
)


def _major_arc_bins(M: int, T: int, Q: int) -> set[int]:
    """Return FFT bin indices k in [0, M-1] belonging to major arcs of denom q <= Q.

    An arc around a/q has half-width Q / T in frequency alpha = k / M.
    """
    bins: set[int] = set()
    half_width_bins = max(1, int(math.ceil(M * Q / T)))
    for q in range(1, Q + 1):
        for a in range(q):
            if math.gcd(a, q) != 1:
                continue
            center = round(M * a / q) % M
            for dk in range(-half_width_bins, half_width_bins + 1):
                bins.add((center + dk) % M)
    return bins


def analyze_spectral_rigidity(task: Tuple[int, int, int]) -> Dict[str, object]:
    """Compute exact FFT major/minor arc breakdown and phase alignment for target T."""
    T, M, Q = task
    _, _, _, primes = build_arithmetic_tables(T)
    arr = [0.0] * M
    pi_t = 0
    for p in primes:
        if p < T:
            arr[p] = 1.0
            pi_t += 1

    spec = fft_radix2(arr, inverse=False)
    spec_ent = normalized_spectral_entropy(spec, exclude_dc=True)

    # Exact integer convolution G_ord(T) = (1/M) * sum_k spec[k]^2 * exp(-2pi i k T / M)
    major_bins = _major_arc_bins(M, T, Q)
    dc_term = (abs(spec[0]) ** 2) / M

    g_major = 0.0
    g_minor = 0.0
    energy_major = 0.0
    energy_minor = 0.0
    for k in range(M):
        s_k = spec[k]
        ang = 2.0 * math.pi * ((k * T) % M) / M
        phase = complex(math.cos(ang), math.sin(ang))
        contrib = ((s_k * s_k) * phase).real / M
        e_k = (abs(s_k) ** 2) / M
        if k in major_bins:
            g_major += contrib
            energy_major += e_k
        else:
            g_minor += contrib
            energy_minor += e_k

    g_total = g_major + g_minor
    # Check exactness against direct pair count
    prime_set = set(p for p in primes if p < T)
    g_exact = sum(1 for p in prime_set if (T - p) in prime_set)
    if abs(g_total - g_exact) > 1e-3:
        raise AssertionError(f"FFT convolution mismatch at T={T}: fft={g_total}, exact={g_exact}")

    # Phase alignment of actual minor arcs vs required alignment for G(T) = 0
    actual_align = abs(g_minor) / max(1e-12, energy_minor)
    required_align_for_zero = g_major / max(1e-12, energy_minor)

    # Also compute minimum L2 perturbation to minor-arc spectrum to force G(T) = 0:
    # With phases flipped to oppose g_major, changing amplitude sum |s_k|^2
    # Wait: if we ONLY rotate phases of existing minor-arc modes (without adding energy!),
    # can pure phase-rotation cancel g_major? Yes iff energy_minor >= g_major (required_align <= 1).
    return {
        "2n": T,
        "gcd_2n_210": math.gcd(T, 210),
        "fft_M": M,
        "Q_major": Q,
        "num_major_bins": len(major_bins),
        "frac_major_bins": round(len(major_bins) / M, 5),
        "pi_lt_2n": pi_t,
        "G_ord_exact": g_exact,
        "G_ord_fft": round(g_total, 4),
        "DC_term": round(dc_term, 2),
        "G_major_arcs": round(g_major, 2),
        "G_minor_arcs": round(g_minor, 2),
        "minor_arc_L2_energy_E_m": round(energy_minor, 2),
        "major_arc_L2_energy": round(energy_major, 2),
        "actual_minor_phase_alignment": round(actual_align, 6),
        "required_minor_phase_alignment_for_zero": round(required_align_for_zero, 6),
        "spectral_entropy_primes": round(spec_ent, 6),
    }


def _adversarial_minimize_goldbach(
    T: int,
    W: int,
    delta: int,
    primes: List[int],
    seed: int,
    max_steps: int = 200_000,
) -> Dict[str, object]:
    """Move primes within +-delta preserving residue mod W to minimize G(T) = |P~ & (T - P~)|."""
    rng = random.Random(seed)
    # Only consider odd primes p in [3, T-3] (2 cannot pair with odd prime for T >= 6)
    orig_primes = [p for p in primes if 3 <= p <= T - 3]
    in_set = bytearray(T)
    for p in orig_primes:
        in_set[p] = 1

    # Initial exact ordered count (excluding p=2, T-2)
    orig_g_ord = sum(1 for p in orig_primes if in_set[T - p])
    cur_g_ord = orig_g_ord

    # Build list of primes and their allowed move ranges [max(3, p-delta), min(T-3, p+delta)]
    # Pre-index active primes that currently collide (p in in_set and T-p in in_set)
    # Use simulated annealing / greedy swaps on residue classes mod W
    pos = list(orig_primes)
    n_p = len(pos)
    moved_count = 0

    # First pass: fast greedy collision-breaking moves
    indices = list(range(n_p))
    rng.shuffle(indices)
    for idx in indices:
        p = pos[idx]
        if not in_set[T - p]:
            continue
        orig_p = orig_primes[idx]
        lo = max(3, orig_p - delta)
        hi = min(T - 3, orig_p + delta)
        # Align lo to orig_p mod W
        rem = (orig_p - lo) % W
        start = lo + rem
        # Sample candidates in [start, hi] step W
        span = (hi - start) // W + 1
        if span <= 1:
            continue
        # Try random candidates (up to 32) to find a slot q with in_set[q]==0 and in_set[T-q]==0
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
            # Moving p -> best_q breaks (p, T-p) and (T-p, p) if p != T-p
            cur_g_ord -= 1 if p == T - p else 2
            if cur_g_ord <= 0:
                break

    # Second pass: targeted reorganization to break remaining collisions without gratuitous drift
    step = 0
    while cur_g_ord > 0 and step < max_steps:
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

        # Accept strictly improving moves, or neutral moves only for displaced/colliding primes
        if dg < 0 or (dg == 0 and (old_hit or (p != orig_p and abs(q - orig_p) <= abs(p - orig_p)) or rng.random() < 0.05)):
            in_set[q] = 1
            pos[idx] = q
            cur_g_ord += dg
        else:
            in_set[p] = 1

    moved = sum(1 for a, b in zip(orig_primes, pos) if a != b)
    mean_disp = sum(abs(a - b) for a, b in zip(orig_primes, pos)) / max(1, n_p)
    max_disp = max((abs(a - b) for a, b in zip(orig_primes, pos)), default=0)

    # Check collateral impact on neighboring even numbers T-4, T-2, T+2, T+4 (within [3, T-3])
    neighbor_g = {}
    for off in (-6, -4, -2, 0, 2, 4, 6):
        t2 = T + off
        cnt = 0
        for p in pos:
            partner = t2 - p
            if 3 <= partner < T and in_set[partner]:
                cnt += 1
        neighbor_g[str(off)] = cnt
    if neighbor_g["0"] != cur_g_ord:
        raise AssertionError(f"G_ord tracker drift at T={T}: cur={cur_g_ord}, exact={neighbor_g['0']}")

    return {
        "2n": T,
        "W": W,
        "delta": delta,
        "orig_G_ord": orig_g_ord,
        "final_G_ord": cur_g_ord,
        "hit_zero": cur_g_ord == 0,
        "primes_moved": moved,
        "frac_primes_moved": round(moved / max(1, n_p), 5),
        "mean_displacement": round(mean_disp, 3),
        "max_displacement": max_disp,
        "neighbor_G_ord": neighbor_g,
    }


def _perturb_worker(task: Tuple[int, int, int, int]) -> Dict[str, object]:
    T, W, delta, seed = task
    _, _, _, primes = build_arithmetic_tables(T)
    return _adversarial_minimize_goldbach(T, W, delta, primes, seed=seed)


def _multi_target_extinction_worker(task: Tuple[int, int, int, int, int]) -> Dict[str, object]:
    """Test how hard it is to simultaneously kill K consecutive even targets [T, T+2*(K-1)] with shift <= delta."""
    T, W, delta, K, seed = task
    max_T = T + 2 * (K - 1)
    _, _, _, primes = build_arithmetic_tables(max_T)
    rng = random.Random(seed)
    orig_primes = [p for p in primes if 3 <= p <= max_T - 3]
    in_set = bytearray(max_T)
    for p in orig_primes:
        in_set[p] = 1
    pos = list(orig_primes)
    n_p = len(pos)
    targets = [T + 2 * j for j in range(K)]

    def _total_hits() -> int:
        tot = 0
        for tgt in targets:
            for p in pos:
                q = tgt - p
                if 3 <= q < max_T and in_set[q]:
                    tot += 1
        return tot

    orig_sum_g = _total_hits()
    cur_sum_g = orig_sum_g

    for _ in range(300_000):
        if cur_sum_g == 0:
            break
        idx = rng.randrange(n_p)
        p = pos[idx]
        orig_p = orig_primes[idx]
        lo = max(3, orig_p - delta)
        hi = min(max_T - 3, orig_p + delta)
        start = lo + ((orig_p - lo) % W)
        span = (hi - start) // W + 1
        if span <= 1:
            continue
        q = start + rng.randrange(span) * W
        if in_set[q]:
            continue

        # Compute exact change in total hits across all K targets
        loss = 0
        for tgt in targets:
            partner = tgt - p
            if 3 <= partner < max_T and in_set[partner]:
                loss += 1 if partner == p else 2
        in_set[p] = 0
        gain = 0
        for tgt in targets:
            partner = tgt - q
            if partner == q:
                gain += 1
            elif 3 <= partner < max_T and in_set[partner]:
                gain += 2
        dg = gain - loss
        if dg <= 0:
            in_set[q] = 1
            pos[idx] = q
            cur_sum_g += dg
        else:
            in_set[p] = 1

    per_target = []
    for tgt in targets:
        c = 0
        for p in pos:
            partner = tgt - p
            if 3 <= partner < max_T and in_set[partner]:
                c += 1
        per_target.append(c)

    return {
        "T_start": T,
        "K_targets": K,
        "W": W,
        "delta": delta,
        "orig_total_G_ord": orig_sum_g,
        "final_total_G_ord": cur_sum_g,
        "all_zero": cur_sum_g == 0,
        "per_target_final_G": per_target,
    }


def main() -> None:
    t0 = time.perf_counter()

    # Part A: Exact FFT spectral rigidity across scales & residue types
    # Choose M = next power of 2 >= 2 * T
    spectral_tasks = [
        (4_094, 8_192, 10),
        (4_200, 8_192, 10),
        (16_382, 32_768, 12),
        (16_380, 32_768, 12),
        (65_534, 131_072, 16),
        (65_520, 131_072, 16),
        (131_066, 262_144, 20),
        (131_040, 262_144, 20),
    ]
    with Pool(processes=12) as pool:
        spectral_results = pool.map(analyze_spectral_rigidity, spectral_tasks)
    t_spec = time.perf_counter()
    print(f"[Exp 6] Part A (12-core FFT spectral rigidity) finished in {t_spec - t0:.2f}s")

    # Part B: Adversarial local-shift rigidity sweep (preserving CRT mod W)
    # Test low-comet (gcd=2) vs high-comet (gcd=210) targets across scales
    perturb_tasks = []
    # Scale 1: ~10,000
    for T in (10_004, 10_080):
        for delta in (30, 60, 120, 210, 420):
            perturb_tasks.append((T, 30, delta, 100 + T + delta))
    # Scale 2: ~50,000
    for T in (50_002, 50_190):
        for delta in (30, 60, 120, 210, 420, 840):
            perturb_tasks.append((T, 30, delta, 200 + T + delta))
    # Scale 3: ~100,000
    for T in (100_004, 100_170):
        for delta in (60, 120, 210, 420, 840):
            perturb_tasks.append((T, 30, delta, 300 + T + delta))

    with Pool(processes=12) as pool:
        perturb_results = pool.map(_perturb_worker, perturb_tasks)
    t_pert = time.perf_counter()
    print(f"[Exp 6] Part B (12-core local-shift rigidity) finished in {t_pert - t_spec:.2f}s")

    # Part C: Simultaneous multi-target extinction at T=20,000
    multi_tasks = []
    for K in (1, 2, 4, 8, 16):
        for delta in (60, 150, 300, 600):
            multi_tasks.append((20_000, 30, delta, K, 500 + K * 100 + delta))

    with Pool(processes=12) as pool:
        multi_results = pool.map(_multi_target_extinction_worker, multi_tasks)
    t_end = time.perf_counter()
    print(f"[Exp 6] Part C (multi-target extinction) finished in {t_end - t_pert:.2f}s")

    results = {
        "elapsed_seconds": round(t_end - t0, 2),
        "part_a_spectral_rigidity": spectral_results,
        "part_b_local_shift_rigidity": perturb_results,
        "part_c_multi_target_extinction": multi_results,
    }
    out_path = (Path(__file__).resolve().parent / "exp6_results.json")
    out_path.write_text(json.dumps(results, indent=2))
    print(f"[Exp 6] Complete in {results['elapsed_seconds']}s -> {out_path}")


if __name__ == "__main__":
    main()
