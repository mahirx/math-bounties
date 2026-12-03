"""Experiment 10: Multidimensional Maynard-Tao Sieve Optimization & Chen Bilinear Parity Probe."""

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

LOG_PATH = (Path(__file__).resolve().parent / "experiment_3h.log")


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [Exp 10] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def _fact(n: int) -> int:
    res = 1
    for i in range(2, n + 1):
        res *= i
    return res


def _simplex_monomial_integral_scaled(k: int, exps: Tuple[int, ...]) -> float:
    """Return k! * int_{Delta_k} prod_i t_i^{e_i} dt, avoiding underflow for large k."""
    num = 1
    s = 0
    for e in exps:
        num *= _fact(e)
        s += e
    # k! / (k + s)! = 1 / prod_{j=1}^s (k + j)
    denom = 1
    for j in range(1, s + 1):
        denom *= k + j
    return num / denom


def _symmetric_partitions(k: int, max_deg: int) -> List[Tuple[int, ...]]:
    """Generate sorted integer partitions of length k with sum <= max_deg."""
    res: List[Tuple[int, ...]] = []

    def _rec(idx: int, rem: int, prev: int, cur: List[int]) -> None:
        if idx == k:
            res.append(tuple(cur))
            return
        for val in range(min(rem, prev), -1, -1):
            cur.append(val)
            _rec(idx + 1, rem - val, val, cur)
            cur.pop()

    _rec(0, max_deg, max_deg, [])
    return res


def _distinct_perms(part: Tuple[int, ...]) -> List[Tuple[int, ...]]:
    """Return all distinct permutations of a tuple without redundant backtracking."""
    s_part = tuple(sorted(part))
    n = len(s_part)
    if n <= 1:
        return [s_part]
    out: List[Tuple[int, ...]] = []
    used = [False] * n
    cur: List[int] = []

    def _bt() -> None:
        if len(cur) == n:
            out.append(tuple(cur))
            return
        for i in range(n):
            if used[i]:
                continue
            if i > 0 and s_part[i] == s_part[i - 1] and not used[i - 1]:
                continue
            used[i] = True
            cur.append(s_part[i])
            _bt()
            cur.pop()
            used[i] = False

    _bt()
    return out


def solve_maynard_variational(k: int, max_deg: int) -> Dict[str, object]:
    """Compute exact Maynard-Tao variational supremum M_k over symmetric polynomials of degree <= max_deg.

    Uses exact simplex Beta integrals to assemble symmetric Gram matrices I and J,
    then solves max c^T J c / c^T I c via generalized Cholesky/Jacobi-free power + inverse iteration.
    Wait: since I is symmetric positive definite, we factor I = L L^T and run power iteration on L^-1 J L^-T!
    """
    parts = _symmetric_partitions(k, max_deg)
    # Build (1-sum t_i)^d basis? Monomial symmetric polynomials m_part(t) are already a valid basis!
    # Even better: symmetric polynomials in (1 - sum t_i) or t_i span the exact same polynomial space!
    # Wait: for small k, monomial symmetric polynomials m_p can be mildly ill-conditioned for high deg;
    # keeping max_deg <= 5 for k <= 6 and max_deg <= 3 for k >= 8 keeps condition numbers clean.
    basis_perms = [_distinct_perms(p) for p in parts]
    dim = len(parts)

    I_mat = [[0.0] * dim for _ in range(dim)]
    J_mat = [[0.0] * dim for _ in range(dim)]

    for a in range(dim):
        perms_a = basis_perms[a]
        for b in range(a, dim):
            perms_b = basis_perms[b]
            pa0 = perms_a[0]
            val_i = len(perms_a) * sum(
                _simplex_monomial_integral_scaled(k, tuple(x + y for x, y in zip(pa0, pb)))
                for pb in perms_b
            )
            I_mat[a][b] = val_i
            I_mat[b][a] = val_i

            # Multiply J_mat by k! as well so ratio J/I is invariant and O(1)!
            # k! / (k - 1 + s_c + r_exp)! = k / prod_{j=0}^{s_c + r_exp - 1} (k + j) ...
            # Wait: (k-1)! / (k-1 + M)! = 1 / prod_{j=0}^{M-1} (k + j), so k! / (k-1 + M)! = k / prod_{j=0}^{M-1} (k + j)
            val_j1 = 0.0
            for pa in perms_a:
                p_exp = pa[0] + 1
                denom_a = p_exp
                for pb in perms_b:
                    q_exp = pb[0] + 1
                    denom_b = q_exp
                    r_exp = p_exp + q_exp
                    num = _fact(r_exp)
                    s_c = 0
                    for j in range(1, k):
                        cj = pa[j] + pb[j]
                        num *= _fact(cj)
                        s_c += cj
                    total_m = s_c + r_exp
                    den_prod = 1
                    for j in range(total_m):
                        den_prod *= k + j
                    val_j1 += (k * num / den_prod) / (denom_a * denom_b)
            val_j = k * val_j1
            J_mat[a][b] = val_j
            J_mat[b][a] = val_j

    # Cholesky decomposition I_mat = L L^T
    L = [[0.0] * dim for _ in range(dim)]
    for i in range(dim):
        for j in range(i + 1):
            s = sum(L[i][m] * L[j][m] for m in range(j))
            if i == j:
                diff = I_mat[i][i] - s
                if diff <= 1e-24:
                    diff = 1e-24
                L[i][j] = math.sqrt(diff)
            else:
                L[i][j] = (I_mat[i][j] - s) / L[j][j]

    def _solve_L(rhs: List[float]) -> List[float]:
        y = [0.0] * dim
        for i in range(dim):
            y[i] = (rhs[i] - sum(L[i][j] * y[j] for j in range(i))) / L[i][i]
        return y

    def _solve_LT(rhs: List[float]) -> List[float]:
        x = [0.0] * dim
        for i in range(dim - 1, -1, -1):
            x[i] = (rhs[i] - sum(L[j][i] * x[j] for j in range(i + 1, dim))) / L[i][i]
        return x

    # Power iteration for max generalized eigenvalue of J v = lambda I v -> v_{t+1} = I^{-1} J v_t
    v = [1.0] + [0.0] * (dim - 1)
    lam_est = 0.0
    for _ in range(150):
        Jv = [sum(J_mat[i][j] * v[j] for j in range(dim)) for i in range(dim)]
        w = _solve_LT(_solve_L(Jv))
        norm = math.sqrt(sum(x * x for x in w))
        if norm == 0.0:
            break
        v = [x / norm for x in w]
        Jv2 = [sum(J_mat[i][j] * v[j] for j in range(dim)) for i in range(dim)]
        Iv2 = [sum(I_mat[i][j] * v[j] for j in range(dim)) for i in range(dim)]
        den = sum(v[i] * Iv2[i] for i in range(dim))
        lam_est = sum(v[i] * Jv2[i] for i in range(dim)) / max(1e-18, den)

    return {
        "k": k,
        "max_deg": max_deg,
        "basis_dim": dim,
        "M_k": round(lam_est, 6),
        "theta_half_yield_Mk_over_2": round(0.5 * lam_est, 6),
        "theta_one_yield_Mk": round(lam_est, 6),
        "optimal_coeffs": [round(x, 6) for x in v],
    }


def _evaluate_sieve_weights_worker(task: Tuple[int, int, float, Tuple[float, ...]]) -> Dict[str, object]:
    """Evaluate Selberg-type divisor weights sum_{d|m, d<=R} mu(d) P(ln(R/d)/ln R) on 2n-p."""
    lo_2n, hi_2n, theta, poly_coeffs = task
    spf, omega, mu, primes = build_arithmetic_tables(hi_2n)
    R = (0.5 * (lo_2n + hi_2n)) ** (0.5 * theta)
    ln_R = math.log(max(2.0, R))
    R_int = int(R)

    # Precompute sieve weight lambda_d = mu(d) * P(ln(R/d)/ln R) for squarefree d <= R_int
    # Then for every m <= hi_2n, compute S(m) = (sum_{d|m, d<=R} lambda_d)^2 by divisor accumulation!
    lam_d = [0.0] * (R_int + 1)
    for d in range(1, R_int + 1):
        if mu[d] != 0:
            x = math.log(R / d) / ln_R if d <= R else 0.0
            # P(x) = sum c_r * x^(r+1)
            px = 0.0
            xp = x
            for c in poly_coeffs:
                px += c * xp
                xp *= x
            lam_d[d] = mu[d] * px

    # Accumulate divisor sum over m <= hi_2n
    div_sum = [0.0] * (hi_2n + 1)
    for d in range(1, R_int + 1):
        ld = lam_d[d]
        if ld != 0.0:
            for m in range(d, hi_2n + 1, d):
                div_sum[m] += ld

    # Measure mass split across Omega=1, Omega=2, Omega>=3 on 2n-p (for p > R_int)
    w_om1 = w_om2 = w_om3p = 0.0
    c_om1 = c_om2 = c_om3p = 0
    for even_n in range(lo_2n, hi_2n + 1, 2):
        for p in primes:
            if p >= even_n - 1:
                break
            m = even_n - p
            if spf[m] <= R_int and m > R_int:
                # Note: Selberg sieve weight w(m) = div_sum[m]^2 is non-zero even when spf[m] <= R_int!
                pass
            w = div_sum[m] * div_sum[m]
            om = omega[m]
            if om == 1:
                w_om1 += w
                c_om1 += 1
            elif om == 2:
                w_om2 += w
                c_om2 += 1
            else:
                w_om3p += w
                c_om3p += 1

    tot_w = max(1e-12, w_om1 + w_om2 + w_om3p)
    return {
        "window": [lo_2n, hi_2n],
        "theta": theta,
        "R": round(R, 2),
        "poly_coeffs": list(poly_coeffs),
        "mass_frac_Omega1_primes": round(w_om1 / tot_w, 5),
        "mass_frac_Omega2_semiprimes": round(w_om2 / tot_w, 5),
        "mass_frac_Omega3p": round(w_om3p / tot_w, 5),
        "raw_count_frac_Omega1": round(c_om1 / max(1, c_om1 + c_om2 + c_om3p), 5),
        "ratio_weighted_to_raw_Omega1_over_Omega2": round(
            (w_om1 / max(1e-12, w_om2)) / max(1e-12, c_om1 / max(1, c_om2)), 4
        ),
    }


def analyze_chen_bilinear_blindspot(limit: int = 500_000) -> List[Dict[str, object]]:
    """Measure the exact Omega=2 semiprime split in 2n-p across Chen switching ranges."""
    spf, omega, _, primes = build_arithmetic_tables(limit)
    windows = [(50_000, 51_000), (200_000, 201_000), (499_000, 500_000)]
    out = []
    for lo, hi in windows:
        g1 = 0
        # Semiprime m = q1 * q2 (q1 <= q2) classified by alpha_1 = ln(q1)/ln(2n)
        om2_le_025 = 0
        om2_025_033 = 0
        om2_033_050 = 0  # Chen's unswitchable bilinear core!
        om2_prime_sq = 0
        for even_n in range(lo, hi + 1, 2):
            ln_n = math.log(even_n)
            for p in primes:
                if p >= even_n - 1:
                    break
                m = even_n - p
                om = omega[m]
                if om == 1:
                    g1 += 1
                elif om == 2:
                    q1 = spf[m]
                    q2 = m // q1
                    if q1 == q2:
                        om2_prime_sq += 1
                    a1 = math.log(q1) / ln_n
                    if a1 <= 0.25:
                        om2_le_025 += 1
                    elif a1 <= 1.0 / 3.0:
                        om2_025_033 += 1
                    else:
                        om2_033_050 += 1
        tot_om2 = max(1, om2_le_025 + om2_025_033 + om2_033_050)
        out.append(
            {
                "window": [lo, hi],
                "G1_primes": g1,
                "G2_semiprimes_total": tot_om2,
                "om2_q1_le_N025": om2_le_025,
                "om2_q1_N025_to_N033": om2_025_033,
                "om2_q1_N033_to_N050_core": om2_033_050,
                "frac_in_N033_N050_core": round(om2_033_050 / tot_om2, 5),
                "ratio_core_om2_to_G1": round(om2_033_050 / max(1, g1), 4),
            }
        )
    return out


def main() -> None:
    t0 = time.perf_counter()
    log("Part C1: Computing exact Maynard-Tao variational bounds M_k across k=1..12...")
    variational_specs = [
        (1, 6),
        (2, 6),
        (3, 5),
        (4, 5),
        (5, 4),
        (6, 4),
        (8, 3),
        (10, 3),
        (12, 3),
        (15, 3),
        (20, 3),
        (25, 2),
    ]
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=12) as pool:
        var_results = pool.starmap(solve_maynard_variational, variational_specs)
    for r in var_results:
        log(f"  k={r['k']} deg={r['max_deg']} (dim={r['basis_dim']}): M_k={r['M_k']}, 0.5*M_k={r['theta_half_yield_Mk_over_2']}")

    log("Part C2: Evaluating Selberg polynomial weights empirically on 2n-p up to 500,000...")
    sieve_tasks = [
        (200_000, 201_000, 0.3333, (1.0,)),
        (200_000, 201_000, 0.5, (1.0,)),
        (200_000, 201_000, 0.5, (1.0, 0.8)),
        (200_000, 201_000, 0.5, (1.0, -0.5, 0.3)),
        (200_000, 201_000, 0.6667, (1.0,)),
        (200_000, 201_000, 1.0, (1.0,)),
        (499_500, 500_000, 0.5, (1.0,)),
        (499_500, 500_000, 0.5, (1.0, 0.8)),
        (499_500, 500_000, 1.0, (1.0,)),
        (499_500, 500_000, 1.0, (1.0, 0.8)),
    ]
    with ctx.Pool(processes=10) as pool:
        sieve_results = pool.map(_evaluate_sieve_weights_worker, sieve_tasks)
    for s in sieve_results:
        log(
            f"  win={s['window']} theta={s['theta']} poly={s['poly_coeffs']}: "
            f"Om1={s['mass_frac_Omega1_primes']}, Om2={s['mass_frac_Omega2_semiprimes']}, "
            f"boost_Om1/Om2={s['ratio_weighted_to_raw_Omega1_over_Omega2']}"
        )

    log("Part C3: Measuring Chen's bilinear semiprime core q1 in (N^(1/3), N^(1/2)]...")
    chen_results = analyze_chen_bilinear_blindspot(500_000)
    for c in chen_results:
        log(
            f"  win={c['window']}: core_frac={c['frac_in_N033_N050_core']}, "
            f"core_Om2/G1={c['ratio_core_om2_to_G1']}"
        )

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "elapsed_seconds": elapsed,
        "part_c1_maynard_variational": var_results,
        "part_c2_selberg_weights_empirical": sieve_results,
        "part_c3_chen_bilinear_core": chen_results,
    }
    out_path = (Path(__file__).resolve().parent / "exp10_results.json")
    out_path.write_text(json.dumps(out, indent=2))
    log(f"Saved {out_path} in {elapsed}s")


if __name__ == "__main__":
    main()
