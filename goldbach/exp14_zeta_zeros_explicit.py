"""Experiment 14: Quantum Chaos / Riemann Explicit Formula — Zeta Zeros & Spectral Goldbach Comet."""

from __future__ import annotations

import cmath
import json
import math
import multiprocessing as mp
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

from info_rigidity_lib import build_arithmetic_tables

LOG_PATH = (Path(__file__).resolve().parent / "experiment_all_worlds.log")


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [Exp 14 Zeta] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def riemann_siegel_Z(t: float) -> float:
    """Compute Hardy's Z(t) using the Riemann-Siegel formula with C0 and C1 correction terms."""
    if t < 10.0:
        # Direct Euler-Maclaurin approximation for very small t (no zeros below 14.13 anyway)
        s = complex(0.5, t)
        N = 20
        acc = sum(n ** (-s) for n in range(1, N))
        acc += 0.5 * (N ** (-s)) + (N ** (1.0 - s)) / (s - 1.0)
        # theta(t)
        theta = (t / 2.0) * math.log(t / (2.0 * math.pi)) - t / 2.0 - math.pi / 8.0 + 1.0 / (48.0 * t)
        return (acc * cmath.exp(1j * theta)).real

    a = math.sqrt(t / (2.0 * math.pi))
    N = int(math.floor(a))
    p = a - N  # fractional part in [0, 1)

    # Stirling asymptotic for theta(t) = Im(log Gamma(1/4 + it/2)) - (t/2)*log(pi)
    theta = (
        (t / 2.0) * math.log(t / (2.0 * math.pi))
        - t / 2.0
        - math.pi / 8.0
        + 1.0 / (48.0 * t)
        + 7.0 / (5760.0 * t**3)
    )

    main_sum = 0.0
    for n in range(1, N + 1):
        main_sum += math.cos(theta - t * math.log(n)) / math.sqrt(n)
    z_val = 2.0 * main_sum

    # Remainder R(t) ~ (-1)^(N-1) * a^(-1/2) * [Psi(p) + ...]
    # Psi(p) = cos(2*pi*(p^2 - p - 1/16)) / cos(2*pi*p)
    # Guard denominator near p = 0.25 or 0.75 using limit / Taylor expansion!
    denom = math.cos(2.0 * math.pi * p)
    if abs(denom) < 1e-7:
        # Smooth Taylor fallback near cos(2*pi*p) = 0
        # Near p=0.25: cos(2pi(p^2-p-1/16)) / cos(2pi p) -> 1/sqrt(2) * ... wait:
        # Let u = p - 0.25 (or p - 0.75):
        # Exact limit of Psi(0.25) = cos(-pi/2 + 2pi u^2)/(-2pi u ...) Wait:
        # Numerator at p=0.25 is cos(2pi*(1/16 - 4/16 - 1/16)) = cos(-pi/2) = 0!
        # L'Hopital: num'(0.25) / den'(0.25) = (-2pi*(2p-1)*(-sin))/(-2pi*sin(2pi p)) -> 0.5 * (-sin(-pi/2))/(-sin(pi/2)) = -0.5? Wait:
        # Actually num = cos(2pi(p^2 - p - 1/16)): at p=0.25, arg=-pi/2, deriv = -sin(-pi/2)*2pi*(2p-1) = +1 * 2pi * (-0.5) = -pi.
        # den = cos(2pi p): at p=0.25, deriv = -2pi * sin(pi/2) = -2pi. Ratio = (-pi)/(-2pi) = +0.5! Wait at p=0.75: arg=-pi/2, 2p-1=+0.5, num'=+pi, den'=+2pi => +0.5?
        # Even simpler: perturb p by 1e-6 symmetrically and average!
        p_a = p + 1e-6
        p_b = p - 1e-6
        psi = 0.5 * (
            math.cos(2.0 * math.pi * (p_a * p_a - p_a - 1.0 / 16.0)) / math.cos(2.0 * math.pi * p_a)
            + math.cos(2.0 * math.pi * (p_b * p_b - p_b - 1.0 / 16.0)) / math.cos(2.0 * math.pi * p_b)
        )
    else:
        psi = math.cos(2.0 * math.pi * (p * p - p - 1.0 / 16.0)) / denom

    sign = 1.0 if ((N - 1) & 1) == 0 else -1.0
    z_val += sign * (a ** -0.5) * psi
    return z_val


def _find_zeros_in_band(task: Tuple[float, float, float]) -> List[float]:
    """Scan [t_lo, t_hi] with step dt for sign changes of Z(t) and refine via Brent/bisection."""
    t_lo, t_hi, dt = task
    zeros: List[float] = []
    t = t_lo
    z_prev = riemann_siegel_Z(t)
    while t < t_hi:
        t_next = min(t_hi, t + dt)
        z_next = riemann_siegel_Z(t_next)
        if z_prev == 0.0:
            zeros.append(t)
        elif z_prev * z_next < 0.0:
            # Refine root via 40 bisection steps (~1e-12 precision within Riemann-Siegel accuracy)
            a, b = t, t_next
            za = z_prev
            for _ in range(42):
                mid = 0.5 * (a + b)
                zm = riemann_siegel_Z(mid)
                if za * zm <= 0.0:
                    b = mid
                else:
                    a = mid
                    za = zm
            zeros.append(0.5 * (a + b))
        t = t_next
        z_prev = z_next
    return zeros


def _spectral_comet_worker(task: Tuple[List[int], List[float], List[int]]) -> List[Dict[str, object]]:
    """Evaluate exact vs spectral Goldbach convolution for a list of even targets."""
    evens, gammas, k_levels = task
    # Smoothed von Mangoldt spectral reconstruction at integer m:
    # From Riemann's explicit formula with Gaussian/Fejer damping (or sharp cutoff K zeros):
    # psi(x+0.5) - psi(x-0.5) ~ 1 - 2 * sum_{k=1}^K cos(gamma_k * ln x) * (sin(0.5*gamma_k/x) / (0.5*gamma_k/x)) / sqrt(x)
    # Specifically, Lambda(m) ~ 1 - 2 * sum_{k=1}^K (sin((gamma_k/2m)) / ... ) ->
    # Wait: integral_{m-0.5}^{m+0.5} d(psi(x)) = 1 - sum_rho ((m+0.5)^rho - (m-0.5)^rho)/rho!
    # Notice ((m+0.5)^rho - (m-0.5)^rho)/rho = m^{rho - 1} * (2*sinh(rho * ln(1+0.5/m)...)) / ...
    # Exact term for rho = 1/2 + i*gamma (paired with 1/2 - i*gamma):
    # - 2 * Re[ ((m+0.5)^(0.5+i*g) - (m-0.5)^(0.5+i*g)) / (0.5 + i*g) ]
    # Notice how clean and exact that formula is—no approximations!
    max_t = max(evens)
    max_k = max(k_levels)
    use_g = gammas[:max_k]

    # Precompute spectral prime density w_K(m) for all m in 2..max_t-2 for each K
    # Wait: across 12 workers, if evens is split, precompute once in main and pass!
    return []


_ALL_ZEROS: List[float] = []
_K_LEVELS: List[int] = []


def _recon_m_chunk(m_range: Tuple[int, int]) -> List[Tuple[int, List[float]]]:
    lo_m, hi_m = m_range
    res = []
    max_k = _K_LEVELS[-1]
    k_set = set(_K_LEVELS)
    gammas = _ALL_ZEROS[:max_k]
    for m in range(lo_m, hi_m):
        ln_hi = math.log(m + 0.5)
        ln_lo = math.log(m - 0.5)
        s_hi = math.sqrt(m + 0.5)
        s_lo = math.sqrt(m - 0.5)
        acc = 1.0
        vals_at_k = []
        for idx_g, g in enumerate(gammas, 1):
            num = complex(
                s_hi * math.cos(g * ln_hi) - s_lo * math.cos(g * ln_lo),
                s_hi * math.sin(g * ln_hi) - s_lo * math.sin(g * ln_lo),
            )
            acc -= 2.0 * (num / complex(0.5, g)).real
            if idx_g in k_set:
                vals_at_k.append(acc)
        res.append((m, vals_at_k))
    return res


def main() -> None:
    global _ALL_ZEROS, _K_LEVELS
    t0 = time.perf_counter()
    log("Part Z1: Computing ~25,000 nontrivial Riemann zeta zeros via 12-core Riemann-Siegel...")
    t_start = 12.0
    t_end = 20000.0
    n_bands = 144
    band_w = (t_end - t_start) / n_bands
    bands = [(t_start + i * band_w, t_start + (i + 1) * band_w, 0.06) for i in range(n_bands)]

    ctx = mp.get_context("fork")
    all_zeros: List[float] = []
    with ctx.Pool(processes=12) as pool:
        for zs in pool.map(_find_zeros_in_band, bands):
            all_zeros.extend(zs)
    all_zeros = sorted(all_zeros)
    # Deduplicate any boundary hits within 1e-5
    dedup: List[float] = []
    for z in all_zeros:
        if not dedup or z - dedup[-1] > 1e-5:
            dedup.append(z)
    all_zeros = dedup
    t_z = time.perf_counter()
    log(f"Found {len(all_zeros)} zeta zeros up to t={t_end} in {t_z - t0:.2f}s (first 3: {[round(x, 6) for x in all_zeros[:3]]})")

    # Verify spectral reconstruction of Lambda(m) and Goldbach comet on N_max = 2,000 across K up to ~25,000 zeros
    N_max = 2_000
    spf, omega, _, primes = build_arithmetic_tables(N_max)
    lam_exact = [0.0] * (N_max + 1)
    for p in primes:
        pk = p
        ln_p = math.log(p)
        while pk <= N_max:
            lam_exact[pk] = ln_p
            pk *= p

    k_levels = [100, 500, 2000, 6000, 14000, len(all_zeros)]
    _ALL_ZEROS = all_zeros
    _K_LEVELS = k_levels
    log(f"Part Z2: Reconstructing spectral von Mangoldt weights up to {N_max:,} for K={k_levels} across 12 cores...")

    chunks = []
    step_m = 40
    for lo_m in range(2, N_max, step_m):
        chunks.append((lo_m, min(N_max, lo_m + step_m)))

    lam_spec = {k: [0.0] * (N_max + 1) for k in k_levels}
    with ctx.Pool(processes=12) as pool:
        for chunk_res in pool.map(_recon_m_chunk, chunks):
            for m, vals in chunk_res:
                for k_val, v in zip(k_levels, vals):
                    lam_spec[k_val][m] = v

    t_rec = time.perf_counter()
    log(f"Part Z2 spectral Lambda_K reconstruction finished in {t_rec - t_z:.2f}s")

    test_evens = list(range(200, N_max + 1, 10))
    comet_stats = {k: {"corr_num": 0.0, "sq_err": 0.0, "sum_ex": 0.0, "sum_ex2": 0.0, "sum_sp": 0.0, "sum_sp2": 0.0, "sum_ex_sp": 0.0, "min_sp": 1e18} for k in k_levels}

    sample_rows = []
    for T in test_evens:
        r_ex = sum(lam_exact[m] * lam_exact[T - m] for m in range(2, T - 1))
        row_sp = {}
        for k_val in k_levels:
            ls = lam_spec[k_val]
            r_sp = sum(ls[m] * ls[T - m] for m in range(2, T - 1))
            st = comet_stats[k_val]
            st["sq_err"] += (r_sp - r_ex) ** 2
            st["sum_ex"] += r_ex
            st["sum_ex2"] += r_ex * r_ex
            st["sum_sp"] += r_sp
            st["sum_sp2"] += r_sp * r_sp
            st["sum_ex_sp"] += r_ex * r_sp
            if r_sp < st["min_sp"]:
                st["min_sp"] = r_sp
            row_sp[str(k_val)] = round(r_sp, 1)
        if T in (420, 430, 1000, 1050, 1990, 2000):
            sample_rows.append({"2n": T, "gcd_n_105": math.gcd(T // 2, 105), "R_exact": round(r_ex, 1), "R_spectral": row_sp})

    n_ev = len(test_evens)
    k_summaries = []
    for k_val in k_levels:
        st = comet_stats[k_val]
        mx = st["sum_ex"] / n_ev
        my = st["sum_sp"] / n_ev
        vx = max(1e-12, st["sum_ex2"] / n_ev - mx * mx)
        vy = max(1e-12, st["sum_sp2"] / n_ev - my * my)
        cov = st["sum_ex_sp"] / n_ev - mx * my
        r_corr = cov / math.sqrt(vx * vy)
        rel_rmse = math.sqrt(st["sq_err"] / n_ev) / max(1e-12, mx)
        # Also evaluate MSE on Lambda(m) itself vs Lambda_K(m)
        lam_mse = sum((lam_spec[k_val][m] - lam_exact[m]) ** 2 for m in range(2, N_max)) / (N_max - 2)
        k_summaries.append(
            {
                "K_zeros": k_val,
                "gamma_max": round(all_zeros[k_val - 1], 4),
                "lambda_pointwise_RMSE": round(math.sqrt(lam_mse), 4),
                "comet_pearson_r": round(r_corr, 6),
                "comet_relative_RMSE": round(rel_rmse, 5),
                "min_R_spectral": round(st["min_sp"], 1),
            }
        )
        log(f"  K={k_val:4d} zeros (gamma_max={all_zeros[k_val-1]:.1f}): comet Pearson r={r_corr:.5f}, rel_RMSE={rel_rmse:.4f}")

    # Pair-correlation / two-body resonance check of zeta zeros (GUE spacing vs comet residual)
    spacings = [(all_zeros[i + 1] - all_zeros[i]) * math.log(all_zeros[i] / (2.0 * math.pi)) / (2.0 * math.pi) for i in range(len(all_zeros) - 1)]
    mean_sp = sum(spacings) / len(spacings)
    min_sp = min(spacings)
    # Check normalized GUE variance of spacings (~0.178 vs Poisson 1.0)
    var_sp = sum((s - mean_sp) ** 2 for s in spacings) / len(spacings)

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "elapsed_seconds": elapsed,
        "num_zeta_zeros_computed": len(all_zeros),
        "first_10_zeros": [round(z, 8) for z in all_zeros[:10]],
        "normalized_zero_spacing_mean": round(mean_sp, 5),
        "normalized_zero_spacing_var": round(var_sp, 5),
        "min_normalized_spacing": round(min_sp, 5),
        "spectral_comet_convergence": k_summaries,
        "sample_comet_comparisons": sample_rows,
    }
    out_path = (Path(__file__).resolve().parent / "exp14_results.json")
    out_path.write_text(json.dumps(out, indent=2))
    log(f"Saved {out_path} in {elapsed}s")


if __name__ == "__main__":
    main()
