"""Experiment 13: Function-Field F_q[t] Goldbach, Chowla Parity, and Derivative Parity Probe."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

from info_rigidity_lib import mutual_information_2x2

LOG_PATH = (Path(__file__).resolve().parent / "experiment_all_worlds.log")


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [Exp 13 Fq[t]] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


# --- Polynomial arithmetic over F_q[t] encoded as integers in base q ---

def poly_deg(a: int, q: int) -> int:
    if a == 0:
        return -1
    if q == 2:
        return a.bit_length() - 1
    d = -1
    while a > 0:
        a //= q
        d += 1
    return d


def poly_to_coeffs(a: int, q: int) -> List[int]:
    if a == 0:
        return [0]
    c = []
    while a > 0:
        c.append(a % q)
        a //= q
    return c


def coeffs_to_poly(coeffs: List[int], q: int) -> int:
    val = 0
    for c in reversed(coeffs):
        val = val * q + (c % q)
    return val


def poly_add(a: int, b: int, q: int) -> int:
    if q == 2:
        return a ^ b
    res = 0
    pow_q = 1
    while a > 0 or b > 0:
        res += ((a % q + b % q) % q) * pow_q
        a //= q
        b //= q
        pow_q *= q
    return res


def poly_sub(a: int, b: int, q: int) -> int:
    if q == 2:
        return a ^ b
    res = 0
    pow_q = 1
    while a > 0 or b > 0:
        res += ((a % q - b % q) % q) * pow_q
        a //= q
        b //= q
        pow_q *= q
    return res


def poly_mul(a: int, b: int, q: int) -> int:
    if a == 0 or b == 0:
        return 0
    if q == 2:
        res = 0
        while b:
            if b & 1:
                res ^= a
            a <<= 1
            b >>= 1
        return res
    ca = poly_to_coeffs(a, q)
    cb = poly_to_coeffs(b, q)
    out = [0] * (len(ca) + len(cb) - 1)
    for i, x in enumerate(ca):
        if x:
            for j, y in enumerate(cb):
                out[i + j] = (out[i + j] + x * y) % q
    return coeffs_to_poly(out, q)


def poly_deriv(a: int, q: int) -> int:
    if a < q:
        return 0
    ca = poly_to_coeffs(a, q)
    out = [((i * ca[i]) % q) for i in range(1, len(ca))]
    return coeffs_to_poly(out, q)


def poly_gcd(a: int, b: int, q: int) -> int:
    """Return monic gcd of polynomials a, b in F_q[t]."""
    if q == 2:
        while b:
            da = a.bit_length() - 1
            db = b.bit_length() - 1
            if da < db:
                a, b = b, a
                da, db = db, da
            a ^= b << (da - db)
        return a
    ca = poly_to_coeffs(a, q)
    cb = poly_to_coeffs(b, q)
    while len(ca) > 1 or ca[0] != 0:
        while cb and cb[-1] == 0:
            cb.pop()
        if not cb:
            break
        while ca and ca[-1] == 0:
            ca.pop()
        if not ca:
            ca = cb
            break
        if len(ca) < len(cb):
            ca, cb = cb, ca
        inv_lead = pow(cb[-1], q - 2, q)
        shift = len(ca) - len(cb)
        factor = (ca[-1] * inv_lead) % q
        for i in range(len(cb)):
            ca[i + shift] = (ca[i + shift] - factor * cb[i]) % q
        while ca and ca[-1] == 0:
            ca.pop()
        if not ca:
            ca = [0]
    # Make monic
    while len(cb) > 1 and cb[-1] == 0:
        cb.pop()
    if cb and cb[-1] != 0:
        inv_l = pow(cb[-1], q - 2, q)
        cb = [(c * inv_l) % q for c in cb]
        return coeffs_to_poly(cb, q)
    return 0


def build_fq_sieve(q: int, max_deg: int) -> Tuple[bytearray, bytearray, bytearray, List[int]]:
    """Sieve all polynomials up to degree `max_deg` over F_q[t].

    For each polynomial f in [0, q^(max_deg+1) - 1]:
    - is_irred_monic[f] = 1 iff f is monic irreducible
    - omega_arr[f] = Omega(f) (number of irreducible factors with multiplicity, for nonzero f)
    - mu_arr[f] in {0, 1, 2} mapped from {-1, 0, +1} -> stored as signed offset +1 (0=>-1, 1=>0, 2=>+1)
    """
    total = q ** (max_deg + 1)
    is_irred = bytearray(total)
    omega = bytearray(total)
    mu_off = bytearray([1]) * total  # 1 means mu=0 (default); valid monic/nonzero will be set

    # Only sieve monic polynomials first, then scale by c in 1..q-1 for non-monic!
    # Monic of degree d are in [q^d, 2*q^d - 1].
    monic_irreds: List[int] = []
    # Track smallest irreducible factor index + 1? Just mark multiples of monic irreducibles!
    is_composite_monic = bytearray(total)

    for d in range(1, max_deg + 1):
        lo = q**d
        hi = 2 * (q**d)
        for f in range(lo, hi):
            if not is_composite_monic[f]:
                is_irred[f] = 1
                monic_irreds.append(f)
                # Mark all monic multiples of f up to max_deg
                max_cof_deg = max_deg - d
                if max_cof_deg >= 1:
                    if q == 2:
                        for c_deg in range(1, max_cof_deg + 1):
                            c_lo = 1 << c_deg
                            c_hi = 1 << (c_deg + 1)
                            for g in range(c_lo, c_hi):
                                is_composite_monic[poly_mul(f, g, 2)] = 1
                    else:
                        for c_deg in range(1, max_cof_deg + 1):
                            c_lo = q**c_deg
                            c_hi = 2 * (q**c_deg)
                            for g in range(c_lo, c_hi):
                                is_composite_monic[poly_mul(f, g, q)] = 1

    # Compute Omega and Mobius for all nonzero polynomials via multiplication tree or divisor loop
    # Actually simplest exact BFS/DP by degree: omega[1]=0, mu[1]=+1, then multiply by irreducibles!
    # Even simpler: sieve smallest irreducible factor `sp_deg` or `spf` array!
    spf = [0] * total
    for f in monic_irreds:
        d_f = poly_deg(f, q)
        spf[f] = f
        max_cof_deg = max_deg - d_f
        if q == 2:
            for g in range(2, 1 << (max_cof_deg + 1)):
                prod = poly_mul(f, g, 2)
                if spf[prod] == 0:
                    spf[prod] = f
        else:
            for c_deg in range(1, max_cof_deg + 1):
                c_lo = q**c_deg
                c_hi = 2 * (q**c_deg)
                for g in range(c_lo, c_hi):
                    prod = poly_mul(f, g, q)
                    if spf[prod] == 0:
                        spf[prod] = f

    # Fill monic polynomials omega & mu
    for c in range(1, q):
        omega[c] = 0
        mu_off[c] = 2  # +1

    # Polynomial exact division helper using spf for monics
    def _poly_div_exact(num: int, den: int) -> int:
        if q == 2:
            d_den = den.bit_length() - 1
            quot = 0
            while num >= (1 << d_den):
                d_num = num.bit_length() - 1
                if d_num < d_den:
                    break
                shift = d_num - d_den
                quot ^= 1 << shift
                num ^= den << shift
            return quot
        cn = poly_to_coeffs(num, q)
        cd = poly_to_coeffs(den, q)
        # den is monic!
        dd = len(cd) - 1
        quot = [0] * (len(cn) - dd)
        for i in range(len(cn) - 1, dd - 1, -1):
            coeff = cn[i] % q
            if coeff != 0:
                quot[i - dd] = coeff
                for j in range(dd + 1):
                    cn[i - dd + j] = (cn[i - dd + j] - coeff * cd[j]) % q
        return coeffs_to_poly(quot, q)

    for d in range(1, max_deg + 1):
        lo = q**d
        hi = 2 * (q**d)
        for f in range(lo, hi):
            p = spf[f]
            if p == f:
                omega[f] = 1
                mu_off[f] = 0  # -1
            else:
                prev = _poly_div_exact(f, p)
                omega[f] = omega[prev] + 1
                if spf[prev] == p:
                    mu_off[f] = 1  # 0
                else:
                    mu_off[f] = 2 - mu_off[prev]  # flip -1 <-> +1
            # Copy omega and mu to non-monic scalar multiples c * f (c = 2..q-1)
            if q > 2:
                for c in range(2, q):
                    cf = poly_mul(c, f, q)
                    omega[cf] = omega[f]
                    mu_off[cf] = mu_off[f]

    return is_irred, omega, mu_off, monic_irreds


def analyze_fq_field(q: int, max_deg: int, target_deg: int) -> Dict[str, object]:
    t0 = time.perf_counter()
    is_irred, omega, mu_off, monic_irreds = build_fq_sieve(q, max_deg)
    t_sieve = time.perf_counter()
    log(f"F_{q}[t] sieved up to deg {max_deg} in {t_sieve - t0:.2f}s ({len(monic_irreds):,} monic irreducibles)")

    # Degree-d monic irreducibles
    irred_d = [f for f in monic_irreds if poly_deg(f, q) == target_deg]
    irred_lt_d = [f for f in monic_irreds if 1 <= poly_deg(f, q) <= target_deg]

    # Goldbach test in F_q[t]:
    # - For q == 2: target N of degree target_deg divisible by t*(t+1), written as f + g (deg f = target_deg, deg g < target_deg, both monic irred, OR both of deg target_deg+1!)
    #   Wait: even cleaner! Write N (deg <= target_deg, t(t+1)|N) as sum of TWO monic irreducibles of degree target_deg!
    #   Wait: in F_2[t], if f and g both have degree target_deg, f ^ g ALWAYS has degree < target_deg!
    #   Let's check: any N with deg N < target_deg and t(t+1)|N (including N=0, wait N != 0):
    #   For q >= 3: any N of degree target_deg with leading coeff 2 % q is sum of two monic irreducibles of degree target_deg!
    goldbach_checked = 0
    goldbach_failures = 0
    min_g = 10**18
    max_g = 0
    sum_g = 0

    irred_d_set = set(irred_d)
    if q == 2:
        # Check all non-zero N of degree < target_deg (specifically degree target_deg - 1 and target_deg - 2) divisible by t*(t+1)
        # Note: t*(t+1) in F_2[t] is 0b110 = 6. Check all N in [1, 2^target_deg - 1] with N % 2 == 0 and popcount(N) % 2 == 0!
        # Wait: (t+1) | N <=> N(1) == 0 <=> popcount(N) is even! And t | N <=> (N & 1) == 0!
        sample_targets = [N for N in range(2, 1 << target_deg, 2) if (N.bit_count() & 1) == 0]
        if len(sample_targets) > 4000:
            step = max(1, len(sample_targets) // 4000)
            sample_targets = sample_targets[::step]
        for N in sample_targets:
            cnt = 0
            for f in irred_d:
                g = f ^ N
                if g in irred_d_set:
                    cnt += 1
            goldbach_checked += 1
            if cnt == 0:
                goldbach_failures += 1
            sum_g += cnt
            min_g = min(min_g, cnt)
            max_g = max(max_g, cnt)
        # Pick two targets for MI & Chowla & Derivative analysis (one divisible by t^2+t+1, one not)
        d_sub = target_deg - 1
        base_N = (1 << d_sub) ^ (1 if (1 & 1) == 0 else 0)
        # Ensure t(t+1) | N:
        t1 = poly_mul(6, (1 << (target_deg - 3)) | 1, 2)  # coprime to t^2+t+1 (7) if chosen carefully
        t2 = poly_mul(42, (1 << (target_deg - 6)) | 1, 2) if target_deg >= 7 else t1
        probe_targets = [t1, t2]
    else:
        # q >= 3 odd: targets N of degree target_deg with leading coeff 2 % q
        lead2 = 2 % q
        lo_2 = lead2 * (q**target_deg)
        hi_2 = (lead2 + 1) * (q**target_deg)
        sample_targets = list(range(lo_2, hi_2))
        if len(sample_targets) > 3000:
            step = max(1, len(sample_targets) // 3000)
            sample_targets = sample_targets[::step]
        for N in sample_targets:
            cnt = 0
            for f in irred_d:
                g = poly_sub(N, f, q)
                if g in irred_d_set:
                    cnt += 1
            goldbach_checked += 1
            if cnt == 0:
                goldbach_failures += 1
            sum_g += cnt
            min_g = min(min_g, cnt)
            max_g = max(max_g, cnt)
        # Pick 2 targets of degree target_deg with leading coeff 2: one divisible by t*(t-1)*(t+1), one coprime to linear factors
        prod_lin = poly_mul(q, poly_mul(q + 1, q + (q - 1), q), q)  # t*(t+1)*(t-1) = t^3 - t
        t1 = lo_2 + 1  # coprime to t if needed
        # Make t1 coprime to t, t-1, t+1
        for cand in range(lo_2, hi_2):
            if poly_gcd(cand, prod_lin, q) == 1:
                t1 = cand
                break
        t2 = lo_2
        for cand in range(lo_2, hi_2):
            if poly_gcd(cand, prod_lin, q) == prod_lin:
                t2 = cand
                break
        probe_targets = [t1, t2]

    # Probe Chowla, Mutual Information (before/after conditioning on small irreducibles), AND Derivative f'(t) separation!
    probe_results = []
    monic_deg_d_lo = q**target_deg
    monic_deg_d_hi = 2 * (q**target_deg)
    small_irreds = [f for f in monic_irreds if 1 <= poly_deg(f, q) <= 2]

    for N in probe_targets:
        raw_2x2 = [0, 0, 0, 0]
        sift_2x2 = [0, 0, 0, 0]  # coprime to degree <= 2 irreducibles
        sum_lam = 0
        sum_mu = 0
        sum_p_lam = 0
        # Derivative test on partner h = N - f (where f is monic irred of deg target_deg):
        # Measure how omega(h) in {1, 2, >=3} correlates with gcd(h, h') != 1, deg(h'), and gcd(f', h')!
        deriv_stats = {
            "om1": {"count": 0, "squarefree_fail": 0, "deg_drop": 0, "gcd_fp_hp_gt0": 0},
            "om2": {"count": 0, "squarefree_fail": 0, "deg_drop": 0, "gcd_fp_hp_gt0": 0},
            "om3p": {"count": 0, "squarefree_fail": 0, "deg_drop": 0, "gcd_fp_hp_gt0": 0},
        }
        # Also test Wronskian/derivative MI: does knowing f'(t) leak anything about Omega(N-f) == 1 vs == 2?
        for f in range(monic_deg_d_lo, monic_deg_d_hi):
            h = poly_sub(N, f, q)
            if h == 0:
                continue
            x = is_irred[f]
            # For q == 2, h is monic of deg < target_deg or non-monic? Wait: for q==2, every nonzero poly is monic!
            # For q >= 3, N has lead 2 and f has lead 1, so h has lead 1 (monic of deg target_deg)!
            y = is_irred[h]
            idx = (x << 1) | y
            raw_2x2[idx] += 1

            # Check coprime to deg <= 2 irreducibles (approx via omega/gcd? No, check deg-1 factors fast!)
            cop = True
            for si in small_irreds:
                if poly_gcd(f, si, q) != 1 or poly_gcd(h, si, q) != 1:
                    cop = False
                    break
            if cop:
                sift_2x2[idx] += 1

            lam_f = -1 if (omega[f] & 1) else 1
            lam_h = -1 if (omega[h] & 1) else 1
            sum_lam += lam_f * lam_h
            mu_f = mu_off[f] - 1
            mu_h = mu_off[h] - 1
            sum_mu += mu_f * mu_h
            if x:
                sum_p_lam += lam_h
                om_h = omega[h]
                key = "om1" if om_h == 1 else ("om2" if om_h == 2 else "om3p")
                st = deriv_stats[key]
                st["count"] += 1
                hp = poly_deriv(h, q)
                fp = poly_deriv(f, q)
                if hp == 0 or poly_deg(poly_gcd(h, hp, q), q) > 0:
                    st["squarefree_fail"] += 1
                if poly_deg(hp, q) < poly_deg(h, q) - 1:
                    st["deg_drop"] += 1
                if fp != 0 and hp != 0 and poly_deg(poly_gcd(fp, hp, q), q) > 0:
                    st["gcd_fp_hp_gt0"] += 1

        mi_raw = mutual_information_2x2(*raw_2x2)["I_XY"]
        mi_sift = mutual_information_2x2(*sift_2x2)["I_XY"]
        tot_s = sum(sift_2x2)
        ce_mi = mutual_information_2x2(
            max(0, tot_s - (sift_2x2[2] + sift_2x2[3]) - (sift_2x2[1] + sift_2x2[3])),
            sift_2x2[1] + sift_2x2[3],
            sift_2x2[2] + sift_2x2[3],
            0,
        )["I_XY"]
        n_mon = monic_deg_d_hi - monic_deg_d_lo
        probe_results.append(
            {
                "N_encoded": N,
                "G_ordered_deg_d": raw_2x2[3],
                "I_raw_bits": round(mi_raw, 6),
                "I_sift_deg2_bits": round(mi_sift, 6),
                "I_ce_min_bits": round(ce_mi, 6),
                "ratio_ce_to_actual": round(ce_mi / max(1e-12, mi_sift), 2),
                "C_lambda_Fq": round(sum_lam / n_mon, 6),
                "C_mu_Fq": round(sum_mu / n_mon, 6),
                "prime_shifted_lambda_Fq": round(sum_p_lam / max(1, len(irred_d)), 6),
                "derivative_parity_stats": deriv_stats,
            }
        )

    return {
        "q": q,
        "max_deg_sieved": max_deg,
        "target_deg": target_deg,
        "num_monic_irred_deg_d": len(irred_d),
        "goldbach_targets_checked": goldbach_checked,
        "goldbach_failures": goldbach_failures,
        "mean_G": round(sum_g / max(1, goldbach_checked), 2),
        "min_G": min_g,
        "max_G": max_g,
        "probe_targets": probe_results,
    }


def main() -> None:
    t0 = time.perf_counter()
    log("Starting Track 1: Function-Field F_q[t] Goldbach & Derivative Parity Probe...")
    specs = [
        (2, 16, 15),
        (2, 17, 16),
        (3, 11, 10),
        (5, 7, 6),
        (7, 6, 5),
    ]
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=5) as pool:
        field_results = pool.starmap(analyze_fq_field, specs)

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "elapsed_seconds": elapsed,
        "fields": field_results,
    }
    out_path = (Path(__file__).resolve().parent / "exp13_results.json")
    out_path.write_text(json.dumps(out, indent=2))
    log(f"Saved {out_path} in {elapsed}s")
    for fr in field_results:
        log(
            f"  F_{fr['q']}[t] deg={fr['target_deg']}: checked={fr['goldbach_targets_checked']}, "
            f"failures={fr['goldbach_failures']}, mean_G={fr['mean_G']}, min_G={fr['min_G']}"
        )


if __name__ == "__main__":
    main()
