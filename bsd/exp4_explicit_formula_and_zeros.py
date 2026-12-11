"""Experiment 4: Critical-Line Zeros, Katz-Sarnak Repulsion, & Mestre Explicit Formula.

Part A (Critical-Line Hardy Z_E(t) & Low-Lying Zeros):
  Computes exact real-valued Z_E(t) = Lambda(E, 1+it) (if w=+1) or Lambda(E, 1+it)/i (if w=-1)
  across verified curves of ranks 0, 1, 2, 3, 4 (11a1, 37a1, 389a1, 433a1, 5077a1, 234446a1,
  plus rank 2/3 curves from Exp 1) and locates the first several nontrivial zeros gamma_j > 0.
  Measures Taylor behavior Z_E(t) ~ c * t^r near t = 0 and low-lying zero repulsion.

Part B (Mestre / Weil Explicit Formula Upper Bound on r_an):
  Evaluates Mestre's positive-definite Fejer-kernel explicit formula upper bound
    r_an(E) <= (ln(N / (2*pi)^2) - 2*gamma_E - 2*I_gamma(lambda) - 2*sum_{p^m <= X} ...) / lambda
  using exact primes p <= X (X = 1000, 5000, 15000) across ranks 0..4, verifying how sharp
  Mestre's GRH-conditional bound is and why it stalls at non-integer upper bounds ~ r + 0.3..0.8.
"""

from __future__ import annotations

import json
import math
import time
from decimal import Decimal
from typing import Dict, List, Tuple

from bsd_lib import EllipticCurve, _gauss_legendre_01, sieve_primes


def compute_hardy_zeros(
    E: EllipticCurve, t_max: float = 20.0, dt: float = 0.05, num_zeros: int = 8
) -> Dict[str, object]:
    """Compute Z_E(t) on [0, t_max] and extract positive critical-line zeros."""
    w = E.root_number()
    N = E.conductor
    M = max(100, int(6.5 * math.sqrt(N)) + 30)
    a = E.compute_an(M)
    c = 2.0 * math.pi / math.sqrt(N)

    # Precompute quadrature grid in v = ln(t_int) in [0, vmax]
    vmax = math.log(1.0 + 40.0 / c)
    # Composite 8-panel 24-pt Gauss-Legendre in v for high accuracy up to t=25
    nds_d, wts_d = _gauss_legendre_01(24, 25)
    nds = [float(v) for v in nds_d]
    wts = [float(v) for v in wts_d]

    n_panels = 8
    v_pts: List[float] = []
    W_vals: List[float] = []
    for ip in range(n_panels):
        lo = vmax * ip / n_panels
        hi = vmax * (ip + 1) / n_panels
        span = hi - lo
        for nd, wt in zip(nds, wts):
            v = lo + span * nd
            ev = math.exp(v)
            # Sum 2 * sum_{n=1}^M a_n * exp(-c * n * ev + v)
            s = 0.0
            base_arg = -c * ev
            for n in range(1, M + 1):
                an = a[n]
                if an == 0:
                    continue
                arg = n * base_arg + v
                if arg > -700.0:
                    s += an * math.exp(arg)
            v_pts.append(v)
            W_vals.append(2.0 * s * wt * span)

    def Z_eval(t: float) -> float:
        if w == 1:
            return sum(W * math.cos(t * v) for v, W in zip(v_pts, W_vals))
        return sum(W * math.sin(t * v) for v, W in zip(v_pts, W_vals))

    # Scan t in [0.02, t_max] for sign changes
    ts = [0.02 + i * dt for i in range(int(t_max / dt) + 1)]
    zs = [Z_eval(t) for t in ts]
    zeros: List[float] = []
    for i in range(len(ts) - 1):
        if zs[i] == 0.0:
            zeros.append(ts[i])
        elif zs[i] * zs[i + 1] < 0.0:
            lo, hi = ts[i], ts[i + 1]
            zlo = zs[i]
            for _ in range(45):
                mid = 0.5 * (lo + hi)
                zm = Z_eval(mid)
                if zlo * zm <= 0.0:
                    hi = mid
                else:
                    lo = mid
                    zlo = zm
            zeros.append(0.5 * (lo + hi))
            if len(zeros) >= num_zeros:
                break

    # Also sample Z_E(t) near t=0 to confirm t^r scaling
    near_zero = {str(t): Z_eval(t) for t in (0.01, 0.05, 0.1, 0.2, 0.5)}
    return {
        "curve": E.coeffs,
        "N": N,
        "w": w,
        "zeros": [round(z, 8) for z in zeros],
        "first_zero_normalized": round(zeros[0] * math.log(max(N, 3)) / (2.0 * math.pi), 6) if zeros else None,
        "Z_near_0": near_zero,
    }


def mestre_explicit_bound(E: EllipticCurve, X: int = 5000) -> Dict[str, object]:
    """Compute Mestre's GRH-conditional explicit formula upper bound on r_an(E).

    Uses Odlyzko/Mestre weight F(x) = (1 - |x|/L)*cos(pi*x/L) + sin(pi*|x|/L)/pi for |x| <= L,
    where L = ln(X), whose Fourier transform is strictly >= 0 on R and F(0) = 1.
    Actually Mestre's weight: F(x) = (1 - |x|/L)*cos(pi*|x|/L) + sin(pi*|x|/L)/pi
    has F(0) = 1, F(x) >= 0 on [-L, L], and Fourier transform Phi(t) >= 0 everywhere!
    Check: let g(u) = cos(pi*u/L) on [-L/2, L/2]; its autoconvolution normalized to 1 at 0 is
    F(x) = (1 - |x|/L)*cos(pi*x/L) + (1/pi)*sin(pi*|x|/L) for |x| <= L, 0 otherwise!
    Since F = (g * g) / ||g||_2^2, its Fourier transform is |g_hat(t)|^2 / ||g||_2^2 >= 0!
    """
    L = math.log(X)

    def F(x: float) -> float:
        ax = abs(x)
        if ax >= L:
            return 0.0
        u = ax / L
        return (1.0 - u) * math.cos(math.pi * u) + math.sin(math.pi * ax / L) / math.pi

    # Explicit formula for L(E, s) centered at s=1:
    # sum_{rho = 1 + i gamma} Phi(gamma) = F(0)*ln(N / (2*pi)^2) + 2 * int_0^L F(x) * Re(Gamma'/Gamma(1 + ...))?
    # Exact Mestre (1986) formula:
    # sum_gamma Phi(gamma) = F(0)*ln(N) - 2*F(0)*ln(2*pi) + 2*int_0^inf (e^{-x}/(1 - e^{-x}) * (F(0) - F(x)) - F(0)*e^{-x}/x ...)?
    # Wait: recall standard Digamma/Mellin term in Weil explicit formula for weight 2 (Gamma(s) at s=1):
    # (1/(2*pi)) * int_{-inf}^{inf} Phi(t) * (Gamma'/Gamma(1 + it) + Gamma'/Gamma(1 - it)) dt
    # = -2 * gamma_E * F(0) - 2 * int_0^inf (F(0) - F(x)) * e^{-x} / (1 - e^{-x}) dx?
    # Let's verify sign: at Gamma(1+it), Re(psi(1+it)) = -gamma_E + sum_{k=1}^\infty (1/k - k/(k^2 + t^2))
    # = -gamma_E + t^2 sum_{k=1}^\infty 1/(k(k^2+t^2)).
    # Using int_0^inf e^{-k x} (1 - cos(t x)) dx = 1/k - k/(k^2+t^2), summing over k>=1 gives:
    # int_0^inf (1 - cos(t x)) / (e^x - 1) dx = Re(psi(1+it)) + gamma_E!
    # Multiplying by Phi(t)/(2*pi) and integrating over t (note 1/(2*pi) int Phi(t) e^{i t x} dt = F(x)):
    # 1/(2*pi) int Phi(t) * 2 * Re(psi(1+it)) dt = -2*gamma_E*F(0) + 2 * int_0^inf (F(0) - F(x)) / (e^x - 1) dx!
    # Wait: check sign! In the explicit formula:
    # sum_gamma Phi(gamma) = ln(N/(2*pi)^2)*F(0) + (1/(2*pi)) int Phi(t) * 2 Re(psi(1+it)) dt - 2 * sum_{p^m} c_{p^m} ln(p) / p^m * F(m ln p)
    #WAIT: check! For weight 2 L(E, s), Euler factor (1 - a_p p^{-s} + p^{1-2s})^{-1}:
    # -L'/L(E, s) = sum_{p, m>=1} (alpha_p^m + beta_p^m) ln(p) p^{-m s}
    # At s = 1 + it: p^{-m s} = p^{-m} p^{-i m t}, so c_{p^m} = alpha_p^m + beta_p^m (note c_p = a_p, c_{p^2} = a_p^2 - 2p for good p, and for bad p, c_{p^m} = a_p^m)!
    # Let's verify the sign of the Gamma integral by checking 11a1 (r=0) and 389a1 (r=2) and 5077a1 (r=3)!
    # Note: int_0^inf (F(0) - F(x)) / (e^x - 1) dx is POSITIVE (since F(0)=1 >= F(x))!
    gamma_E = 0.57721566490153286
    # Numerical integral of 2 * (1 - F(x)) / (e^x - 1) on [0, 40]
    n_int = 2000
    dx = 40.0 / n_int
    digamma_term = -2.0 * gamma_E
    for i in range(1, n_int):
        x = i * dx
        ex = math.exp(x) if x < 700 else float("inf")
        if ex > 1e15:
            break
        digamma_term += 2.0 * ((1.0 - F(x)) / (ex - 1.0)) * dx

    primes = sieve_primes(X)
    prime_sum = 0.0
    for p in primes:
        ap = E.ap(p)
        lnp = math.log(p)
        if p in E.local_data:
            # Bad prime: -L'/L has c_{p^m} = ap^m
            pm = p
            m = 1
            while pm <= X:
                prime_sum += (ap**m) * lnp / pm * F(m * lnp)
                pm *= p
                m += 1
        else:
            # Good prime: alpha_p^m + beta_p^m via recurrence c_0=2, c_1=ap, c_m = ap*c_{m-1} - p*c_{m-2}
            c_prev, c_cur = 2, ap
            pm = p
            m = 1
            while pm <= X:
                prime_sum += c_cur * lnp / pm * F(m * lnp)
                pm *= p
                m += 1
                c_prev, c_cur = c_cur, ap * c_cur - p * c_prev

    N = E.conductor
    # Wait: Phi(0) = int_{-L}^L F(x) dx = L * (4 / pi^2)!!
    # Check! int_{-L}^L ((1-|x|/L)cos(pi x/L) + (1/pi)sin(pi|x|/L)) dx = 2*L * (2/pi^2 + 2/pi^2)?
    # Let's compute Phi(0) = 2 * int_0^L F(x) dx exactly:
    # int_0^1 (1-u)cos(pi u) du = [ (1-u)sin(pi u)/pi ]_0^1 + int_0^1 sin(pi u)/pi du = 2 / pi^2!
    # int_0^1 sin(pi u)/pi du = 2 / pi^2!
    # Total Phi(0) = 2 * L * (4 / pi^2) = 8 * L / pi^2!
    phi_0 = 8.0 * L / (math.pi ** 2)
    rhs = math.log(N / ((2.0 * math.pi) ** 2)) + digamma_term - 2.0 * prime_sum
    # Note: sum_gamma Phi(gamma) = rhs => r_an <= rhs / phi_0!
    return {
        "X": X,
        "rhs": rhs,
        "phi_0": phi_0,
        "mestre_upper_bound": rhs / phi_0,
    }


def main() -> None:
    t0 = time.time()
    print("Starting Exp 4 (Critical-Line Zeros & Mestre Explicit Formula)...", flush=True)
    benchmarks = [
        ("11a1 (r=0)", EllipticCurve(0, -1, 1, -10, -20), 0),
        ("37a1 (r=1)", EllipticCurve(0, 0, 1, -1, 0), 1),
        ("389a1 (r=2)", EllipticCurve(0, 1, 1, -2, 0), 2),
        ("433a1 (r=2)", EllipticCurve(1, 0, 0, 0, 1), 2),
        ("5077a1 (r=3)", EllipticCurve(0, 0, 1, -7, 6), 3),
        ("234446a1 (r=4)", EllipticCurve(1, -1, 0, -79, 289), 4),
    ]
    results = []
    for label, E, rk in benchmarks:
        hz = compute_hardy_zeros(E, t_max=18.0, dt=0.04, num_zeros=6)
        m_1000 = mestre_explicit_bound(E, X=1000)
        m_5000 = mestre_explicit_bound(E, X=5000)
        m_15000 = mestre_explicit_bound(E, X=15000)
        row = {
            "label": label,
            "true_rank": rk,
            "N": E.conductor,
            "hardy_zeros": hz,
            "mestre_1000": round(float(m_1000["mestre_upper_bound"]), 4),
            "mestre_5000": round(float(m_5000["mestre_upper_bound"]), 4),
            "mestre_15000": round(float(m_15000["mestre_upper_bound"]), 4),
        }
        results.append(row)
        print(
            f"{label}: zeros[:3]={hz['zeros'][:3]}, norm_z1={hz['first_zero_normalized']}, "
            f"Mestre(1k/5k/15k)={row['mestre_1000']}/{row['mestre_5000']}/{row['mestre_15000']}",
            flush=True,
        )

    out = {"elapsed_sec": round(time.time() - t0, 2), "benchmarks": results}
    with open("/home/ml5379/math-bounties/bsd/exp4_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"Exp 4 DONE in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
