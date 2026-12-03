"""Experiment 15: Prime-Exponent Lattice (abc Quality) & Ergodic/Sarnak Quadratic-Phase Orthogonality."""

from __future__ import annotations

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
    line = f"[{ts}] [Exp 15 Lattice+Sarnak] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


_SPF = None
_OMEGA = None
_MU = None
_PRIMES: List[int] = []
_IS_PRIME = bytearray()


def _rad_from_spf(n: int, spf) -> int:
    rad = 1
    while n > 1:
        p = spf[n]
        rad *= p
        while n % p == 0:
            n //= p
    return rad


def _lattice_abc_worker(T: int) -> Dict[str, object]:
    """Analyze prime-exponent lattice geometry & abc quality of 2n-p vs 2n-s (Omega=2) vs odd integers."""
    spf = _SPF
    omega = _OMEGA
    primes = _PRIMES
    is_p = _IS_PRIME

    # 1. Goldbach abc quality: q = ln(T) / ln(rad(p * q * T)) for p + q = T (p <= q)
    rad_T = _rad_from_spf(T, spf)
    ln_T = math.log(T)
    max_q_abc_goldbach = 0.0
    max_q_triple = None
    sum_q_abc = 0.0
    g_cnt = 0

    # Also compare lattice stats (Omega, distinct omega_small, largest prime factor ratio ln(P+)/ln(T))
    # for partner m = T - a across a in: (1) primes, (2) Omega=2 semiprimes, (3) CRT-odd coprime to 30
    def _init_stat() -> Dict[str, float]:
        return {"count": 0, "sum_omega": 0.0, "sum_lpf_frac": 0.0, "sum_v3": 0.0, "sum_v5": 0.0, "max_abc_q": 0.0}

    st_p = _init_stat()
    st_om2 = _init_stat()
    st_odd30 = _init_stat()

    for m in range(3, T - 2, 2):
        partner = T - m
        om_p = omega[partner]
        # Largest prime factor (via spf stripping)
        tmp = partner
        lpf = 1
        while tmp > 1:
            f = spf[tmp]
            if f > lpf:
                lpf = f
            tmp //= f
        lpf_frac = math.log(max(2, lpf)) / ln_T
        v3 = 1 if partner % 3 == 0 else 0
        v5 = 1 if partner % 5 == 0 else 0

        if is_p[m]:
            st_p["count"] += 1
            st_p["sum_omega"] += om_p
            st_p["sum_lpf_frac"] += lpf_frac
            st_p["sum_v3"] += v3
            st_p["sum_v5"] += v5
            if is_p[partner] and m <= partner:
                g_cnt += 1
                rad_prod = rad_T
                if T % m != 0:
                    rad_prod *= m
                if partner != m and T % partner != 0:
                    rad_prod *= partner
                q_abc = ln_T / math.log(rad_prod)
                sum_q_abc += q_abc
                if q_abc > max_q_abc_goldbach:
                    max_q_abc_goldbach = q_abc
                    max_q_triple = [m, partner, T]
        if omega[m] == 2:
            st_om2["count"] += 1
            st_om2["sum_omega"] += om_p
            st_om2["sum_lpf_frac"] += lpf_frac
            st_om2["sum_v3"] += v3
            st_om2["sum_v5"] += v5
        if (m % 3) and (m % 5):
            st_odd30["count"] += 1
            st_odd30["sum_omega"] += om_p
            st_odd30["sum_lpf_frac"] += lpf_frac
            st_odd30["sum_v3"] += v3
            st_odd30["sum_v5"] += v5

    def _finalize(st: Dict[str, float]) -> Dict[str, float]:
        c = max(1.0, st["count"])
        return {
            "count": int(st["count"]),
            "mean_partner_Omega": round(st["sum_omega"] / c, 5),
            "mean_partner_lpf_log_frac": round(st["sum_lpf_frac"] / c, 5),
            "frac_partner_div3": round(st["sum_v3"] / c, 5),
            "frac_partner_div5": round(st["sum_v5"] / c, 5),
        }

    return {
        "2n": T,
        "gcd_2n_210": math.gcd(T, 210),
        "goldbach_pairs": g_cnt,
        "goldbach_mean_abc_q": round(sum_q_abc / max(1, g_cnt), 5),
        "goldbach_max_abc_q": round(max_q_abc_goldbach, 5),
        "goldbach_max_abc_triple": max_q_triple,
        "partner_lattice_given_prime": _finalize(st_p),
        "partner_lattice_given_omega2": _finalize(st_om2),
        "partner_lattice_given_coprime30": _finalize(st_odd30),
    }


def _sarnak_quadratic_worker(T: int) -> Dict[str, object]:
    """Test Sarnak orthogonality & quadratic-phase correlations along 2n-p and 2n-m."""
    omega = _OMEGA
    mu = _MU
    primes = _PRIMES

    # Irrational quadratic phases + low-complexity automatic sequences (Thue-Morse, Rudin-Shapiro)
    alphas = [
        ("sqrt2_minus_1", math.sqrt(2.0) - 1.0),
        ("golden_ratio_inv", (math.sqrt(5.0) - 1.0) * 0.5),
        ("e_minus_2", math.e - 2.0),
        ("pi_over_4", math.pi * 0.25),
    ]

    cnt_p = 0
    tm_lam_p = 0
    tm_mu_p = 0
    rs_lam_p = 0
    rs_mu_p = 0
    quad_lam = [0j] * len(alphas)
    quad_mu = [0j] * len(alphas)

    # Compare against Omega=2 semiprimes of similar scale!
    cnt_om2 = 0
    tm_lam_om2 = 0
    quad_lam_om2 = [0j] * len(alphas)

    for p in primes:
        if p >= T - 1:
            break
        partner = T - p
        lam_h = -1 if (omega[partner] & 1) else 1
        mu_h = mu[partner]
        tm_p = -1 if (p.bit_count() & 1) else 1
        rs_p = -1 if ((p & (p >> 1)).bit_count() & 1) else 1

        cnt_p += 1
        tm_lam_p += lam_h * tm_p
        tm_mu_p += mu_h * tm_p
        rs_lam_p += lam_h * rs_p
        rs_mu_p += mu_h * rs_p

        p2 = p * p
        for j, (_, al) in enumerate(alphas):
            ang = 2.0 * math.pi * ((al * p2) % 1.0)
            ph = complex(math.cos(ang), math.sin(ang))
            quad_lam[j] += lam_h * ph
            quad_mu[j] += mu_h * ph

    # Sample Omega=2 up to T-2
    for m in range(4, T - 1):
        if omega[m] == 2:
            partner = T - m
            lam_h = -1 if (omega[partner] & 1) else 1
            tm_m = -1 if (m.bit_count() & 1) else 1
            cnt_om2 += 1
            tm_lam_om2 += lam_h * tm_m
            m2 = m * m
            for j, (_, al) in enumerate(alphas):
                ang = 2.0 * math.pi * ((al * m2) % 1.0)
                quad_lam_om2[j] += lam_h * complex(math.cos(ang), math.sin(ang))

    # Also compute unweighted vs log-weighted 2-point Chowla up to T
    # (1/T) sum lambda(m)lambda(T-m) vs (1/ln T) sum lambda(m)lambda(T-m)/m
    unw_sum = 0.0
    logw_sum = 0.0
    hm = 0.0
    for m in range(1, T):
        l1 = -1 if (omega[m] & 1) else 1
        l2 = -1 if (omega[T - m] & 1) else 1
        prod = l1 * l2
        unw_sum += prod
        inv_m = 1.0 / m
        logw_sum += prod * inv_m
        hm += inv_m

    return {
        "2n": T,
        "num_primes": cnt_p,
        "thue_morse_lambda_prime_corr": round(tm_lam_p / cnt_p, 6),
        "thue_morse_mu_prime_corr": round(tm_mu_p / cnt_p, 6),
        "rudin_shapiro_lambda_prime_corr": round(rs_lam_p / cnt_p, 6),
        "rudin_shapiro_mu_prime_corr": round(rs_mu_p / cnt_p, 6),
        "thue_morse_lambda_omega2_corr": round(tm_lam_om2 / max(1, cnt_om2), 6),
        "quadratic_phase_prime_lambda_abs": {
            name: round(abs(quad_lam[j]) / cnt_p, 6) for j, (name, _) in enumerate(alphas)
        },
        "quadratic_phase_prime_mu_abs": {
            name: round(abs(quad_mu[j]) / cnt_p, 6) for j, (name, _) in enumerate(alphas)
        },
        "quadratic_phase_omega2_lambda_abs": {
            name: round(abs(quad_lam_om2[j]) / max(1, cnt_om2), 6) for j, (name, _) in enumerate(alphas)
        },
        "chowla_unweighted": round(unw_sum / (T - 1), 6),
        "chowla_log_weighted": round(logw_sum / hm, 6),
    }


def main() -> None:
    global _SPF, _OMEGA, _MU, _PRIMES, _IS_PRIME
    t0 = time.perf_counter()
    max_n = 2_000_000
    log(f"Building tables up to {max_n:,}...")
    spf, omega, mu, primes = build_arithmetic_tables(max_n)
    is_prime = bytearray(max_n + 1)
    for p in primes:
        is_prime[p] = 1
    _SPF = spf
    _OMEGA = omega
    _MU = mu
    _PRIMES = primes
    _IS_PRIME = is_prime

    ctx = mp.get_context("fork")

    abc_targets = [
        10_002, 16_384, 65_536, 131_040, 262_144,
        500_010, 1_000_002, 1_048_576, 1_999_830, 2_000_000,
    ]
    log(f"Running Part L1: Prime-exponent lattice & abc-quality across {len(abc_targets)} targets...")
    with ctx.Pool(processes=10) as pool:
        abc_results = pool.map(_lattice_abc_worker, abc_targets)
    t_l1 = time.perf_counter()
    log(f"Part L1 finished in {t_l1 - t0:.2f}s")
    for r in abc_results:
        log(
            f"  2n={r['2n']:,}: max_abc_q={r['goldbach_max_abc_q']} {r['goldbach_max_abc_triple']}, "
            f"Om(partner|p)={r['partner_lattice_given_prime']['mean_partner_Omega']} vs "
            f"Om(partner|Om2)={r['partner_lattice_given_omega2']['mean_partner_Omega']}"
        )

    sarnak_targets = [10_002, 50_010, 200_002, 500_010, 1_000_002, 1_999_830]
    log(f"Running Part L2: Sarnak & quadratic-phase orthogonality across {len(sarnak_targets)} targets...")
    with ctx.Pool(processes=6) as pool:
        sarnak_results = pool.map(_sarnak_quadratic_worker, sarnak_targets)
    t_end = time.perf_counter()
    log(f"Part L2 finished in {t_end - t_l1:.2f}s")
    for s in sarnak_results:
        log(
            f"  2n={s['2n']:,}: TM_lam={s['thue_morse_lambda_prime_corr']}, RS_lam={s['rudin_shapiro_lambda_prime_corr']}, "
            f"quad(sqrt2)={s['quadratic_phase_prime_lambda_abs']['sqrt2_minus_1']}, "
            f"chowla_unw={s['chowla_unweighted']} vs logw={s['chowla_log_weighted']}"
        )

    out = {
        "elapsed_seconds": round(t_end - t0, 2),
        "max_n": max_n,
        "part_l1_lattice_abc": abc_results,
        "part_l2_sarnak_quadratic": sarnak_results,
    }
    out_path = (Path(__file__).resolve().parent / "exp15_results.json")
    out_path.write_text(json.dumps(out, indent=2))
    log(f"Saved {out_path} in {out['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
