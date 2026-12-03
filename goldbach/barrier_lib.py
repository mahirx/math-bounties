"""Shared analytical and computational barrier helpers for Goldbach failure proofs."""

from __future__ import annotations

import cmath
import math
from array import array
from typing import Dict, List, Sequence, Tuple

from info_rigidity_lib import build_arithmetic_tables, fft_radix2


def build_extended_tables(
    limit: int,
) -> Tuple[array, bytearray, bytearray, array, List[float], List[int]]:
    """Build spf, big_omega(Omega), small_omega(omega), mu, von_mangoldt Lambda, and primes."""
    spf, big_omega, mu, primes = build_arithmetic_tables(limit)
    small_omega = bytearray(limit + 1)
    lam = [0.0] * (limit + 1)

    for m in range(2, limit + 1):
        p = spf[m]
        if p == m:
            small_omega[m] = 1
            lam[m] = math.log(p)
        else:
            prev = m // p
            if spf[prev] == p:
                small_omega[m] = small_omega[prev]
                if lam[prev] > 0.0:
                    lam[m] = lam[prev]
            else:
                small_omega[m] = small_omega[prev] + 1
    return spf, big_omega, small_omega, mu, lam, primes


def vaughan_decomposition_exact(
    limit: int, U: int, V: int, mu: Sequence[int], lam: Sequence[float]
) -> Tuple[List[float], List[float], List[float], List[float]]:
    """Compute exact Vaughan identity decomposition of von Mangoldt Lambda(n) for 1 <= n <= limit.

    Vaughan's identity for n > U:
      Lambda(n) = T0(n) + T1(n) + T2(n) + T3(n)
    where:
      T0(n) = Lambda(n) if n <= U else 0  (small prime powers)
      T1(n) = sum_{d|n, d<=V} mu(d) * log(n/d)              (Type I linear)
      T2(n) = - sum_{b|n, b<=U*V} c(b)                      (Type I with c(b)=sum_{d|b, d<=V, m=b/d<=U} mu(d)*Lambda(m))
      T3(n) = - sum_{m>U, k>V, m*k=n} Lambda(m) * (sum_{d|k, d<=V} mu(d))  (Type II bilinear)
    Wait: exact identity on all n >= 1:
      Lambda(n) = T_small(n) + T_I_log(n) + T_I_comb(n) + T_II(n).
    """
    t_small = [0.0] * (limit + 1)
    t_i_log = [0.0] * (limit + 1)
    t_i_comb = [0.0] * (limit + 1)
    t_ii = [0.0] * (limit + 1)

    for n in range(1, min(U, limit) + 1):
        t_small[n] = lam[n]

    # Precompute sum_{d|k, d<=V} mu(d) for 1 <= k <= limit
    s_mu_v = [0] * (limit + 1)
    for d in range(1, min(V, limit) + 1):
        md = mu[d]
        if md != 0:
            for k in range(d, limit + 1, d):
                s_mu_v[k] += md

    # Precompute c(b) = sum_{d<=V, m<=U, d*m=b} mu(d) * Lambda(m) for b <= U*V
    uv = min(limit, U * V)
    c_b = [0.0] * (uv + 1)
    for d in range(1, min(V, uv) + 1):
        md = mu[d]
        if md == 0:
            continue
        max_m = min(U, uv // d)
        for m in range(1, max_m + 1):
            lm = lam[m]
            if lm != 0.0:
                c_b[d * m] += md * lm

    # Type I (log): sum_{d|n, d<=V} mu(d) * log(n/d), for n > U?
    # Note Vaughan's identity uses: for n > U, Lambda_{>U}(n) = T_I_log(n) + T_I_comb(n) + T_II(n)
    # Specifically, for ALL n >= 1:
    # sum_{m>U, k|n, k=n/m} Lambda(m) * (sum_{d|k, d<=V} mu(d))
    # Recall sum_{d|k} mu(d) = 1_{k=1}, so:
    # Lambda(n) * 1_{n>U} = sum_{m>U, m|n} Lambda(m) * sum_{d|(n/m)} mu(d)
    # Split d <= V vs d > V? No, standard Vaughan splits:
    # sum_{d<=V, m<=U} mu(d) Lambda(m) * ... Wait:
    # Let f(n) = sum_{d|n, d<=V} mu(d) * log(n/d). Since log = Lambda * 1,
    # sum_{d|n, d<=V} mu(d) sum_{m|(n/d)} Lambda(m) = sum_{m|n} Lambda(m) sum_{d|(n/m), d<=V} mu(d).
    # Subtract m <= U part (= sum_{b|n, b<=U*V} c_b[b]) and split k = n/m = 1 vs k > 1:
    # For k = 1 (m = n > U): sum_{d|1, d<=V} mu(d) = 1 => gives Lambda(n) * 1_{n>U}!
    #Wait: what about 1 < k <= V? For 1 < k <= V, ALL divisors of k are <= V, so sum_{d|k, d<=V} mu(d) = sum_{d|k} mu(d) = 0!
    # Therefore ONLY k = 1 and k > V contribute!
    for d in range(1, min(V, limit) + 1):
        md = mu[d]
        if md == 0:
            continue
        for q in range(1, limit // d + 1):
            n = d * q
            if n > U:
                t_i_log[n] += md * math.log(q)

    for b in range(1, uv + 1):
        cb = c_b[b]
        if cb != 0.0:
            for n in range(b, limit + 1, b):
                if n > U:
                    t_i_comb[n] -= cb

    for m in range(U + 1, limit + 1):
        lm = lam[m]
        if lm == 0.0:
            continue
        for k in range(V + 1, limit // m + 1):
            sk = s_mu_v[k]
            if sk != 0:
                t_ii[m * k] -= lm * sk

    return t_small, t_i_log, t_i_comb, t_ii


def gowers_u2_norm_from_fft(spectrum: Sequence[complex], M: int) -> float:
    """Compute exact ||f||_{U^2} on Z/MZ from unnormalized FFT S(k) = sum_x f(x) e(-kx/M).

    Formula: ||f||_{U^2}^4 = M^{-4} sum_{k=0}^{M-1} |S(k)|^4.
    """
    s4 = sum(abs(v) ** 4 for v in spectrum)
    u2_4 = s4 / (M ** 4)
    return u2_4 ** 0.25


def gowers_u3_norm_exact(values: Sequence[float]) -> float:
    """Compute exact ||f||_{U^3} on Z/MZ via ||f||_{U^3}^8 = (1/M) sum_h ||Delta_h f||_{U^2}^4.

    Exact complexity O(M^2 log M); intended for M <= 4096 or small verification tests.
    """
    m = len(values)
    acc = 0.0
    for h in range(m):
        dh = [values[x] * values[(x + h) % m] for x in range(m)]
        spec = fft_radix2(dh)
        s4 = sum(abs(v) ** 4 for v in spec)
        acc += s4 / (m ** 4)
    u3_8 = acc / m
    return u3_8 ** 0.125


def gowers_u3_norm_sampled(values: Sequence[float], shifts: Sequence[int]) -> float:
    """Estimate ||f||_{U^3} on Z/MZ across a supplied list of shifts h."""
    m = len(values)
    acc = 0.0
    for h in shifts:
        dh = [values[x] * values[(x + h) % m] for x in range(m)]
        spec = fft_radix2(dh)
        s4 = sum(abs(v) ** 4 for v in spec)
        acc += s4 / (m ** 4)
    u3_8 = max(0.0, acc / len(shifts))
    return u3_8 ** 0.125


def major_arc_mask(M: int, Q: int, width_factor: float = 1.0) -> bytearray:
    """Return bytearray mask of length M where mask[k] == 1 iff k/M lies in major arcs M(Q).

    Major arc around a/q (1 <= q <= Q, gcd(a,q)=1) has half-width width_factor * Q / M,
    i.e., |k/M - a/q| <= width_factor * Q / M (wrapped mod 1).
    """
    mask = bytearray(M)
    half_width = width_factor * Q / M
    for q in range(1, Q + 1):
        for a in range(q):
            if math.gcd(a, q) != 1:
                continue
            center = a / q
            # Check bins near center * M
            k_center = round(center * M)
            span = int(math.ceil(half_width * M)) + 1
            for dk in range(-span, span + 1):
                k = (k_center + dk) % M
                dist = abs(k / M - center)
                dist = min(dist, 1.0 - dist)
                if dist <= half_width + 1e-15:
                    mask[k] = 1
    return mask


def eval_prime_power_series(primes: Sequence[int], r: float, theta: float) -> complex:
    """Evaluate P(r * exp(2*pi*i*theta)) = sum_{p in primes} r^p * exp(2*pi*i*p*theta)."""
    acc_re = 0.0
    acc_im = 0.0
    two_pi_theta = 2.0 * math.pi * theta
    log_r = math.log(r)
    for p in primes:
        amp = math.exp(p * log_r)
        if amp < 1e-16:
            break
        ang = two_pi_theta * p
        acc_re += amp * math.cos(ang)
        acc_im += amp * math.sin(ang)
    return complex(acc_re, acc_im)


def cramer_exceptional_prob_estimate(two_n: int, c2: float) -> float:
    """Return heuristic Cramér/Hardy-Littlewood Poisson probability exp(-G_HL(2n)) for a failure at 2n."""
    ln_2n = math.log(two_n)
    # Approximate singular factor = 1 for worst-case odd prime divisors absent
    g_hl_min = 2.0 * c2 * two_n / (ln_2n * ln_2n)
    if g_hl_min > 700.0:
        return 0.0
    return math.exp(-g_hl_min)
