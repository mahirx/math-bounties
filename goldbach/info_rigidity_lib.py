"""Shared arithmetic, bitmask-convolution, FFT, and information-theoretic helpers."""

from __future__ import annotations

import math
import cmath
from array import array
from typing import Dict, Iterable, List, Sequence, Tuple


def build_arithmetic_tables(limit: int) -> Tuple[array, bytearray, array, List[int]]:
    """Build spf, Omega(m), mu(m), and primes up to `limit` using compact arrays."""
    spf = array("I", range(limit + 1))
    r = math.isqrt(limit)
    for i in range(2, r + 1):
        if spf[i] == i:
            for j in range(i * i, limit + 1, i):
                if spf[j] == j:
                    spf[j] = i

    omega = bytearray(limit + 1)
    mu = array("b", [0]) * (limit + 1)
    mu[1] = 1
    primes: List[int] = []
    for m in range(2, limit + 1):
        p = spf[m]
        if p == m:
            primes.append(m)
            omega[m] = 1
            mu[m] = -1
        else:
            prev = m // p
            omega[m] = omega[prev] + 1
            if spf[prev] == p:
                mu[m] = 0
            else:
                mu[m] = -mu[prev]
    return spf, omega, mu, primes


def pack_bits_lsb(bits: Sequence[int] | bytearray) -> Tuple[int, int, int]:
    """Pack a sequence of 0/1 values of length L+1 into (B, B_rev, L).

    Bit m of B equals bits[m] (0 <= m <= L).
    Bit j of B_rev equals bits[L - j].
    """
    L = len(bits) - 1
    # Convert 0/1 sequence to ASCII '0'/'1' bytes in C-speed loop
    b_asc = bytes(48 + x for x in bits)
    B = int(b_asc[::-1], 2)
    B_rev = int(b_asc, 2)
    return B, B_rev, L


def xlog2x(p: float) -> float:
    """Return p * log2(p) with 0 * log2(0) = 0."""
    return 0.0 if p <= 0.0 else p * math.log2(p)


def binary_entropy(p: float) -> float:
    """Binary Shannon entropy H2(p) in bits."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def entropy_from_counts(counts: Iterable[int]) -> float:
    """Shannon entropy (in bits) of an empirical count histogram."""
    c_list = [c for c in counts if c > 0]
    total = sum(c_list)
    if total <= 0:
        return 0.0
    inv = 1.0 / total
    return -sum(xlog2x(c * inv) for c in c_list)


def mutual_information_2x2(n00: int, n01: int, n10: int, n11: int) -> Dict[str, float]:
    """Compute entropies, MI (bits), and excess MI over independent model for 2x2 counts."""
    tot = n00 + n01 + n10 + n11
    if tot == 0:
        return {"H_X": 0.0, "H_Y": 0.0, "H_XY": 0.0, "I_XY": 0.0, "H_Y_given_X": 0.0}
    inv = 1.0 / tot
    p00, p01, p10, p11 = n00 * inv, n01 * inv, n10 * inv, n11 * inv
    px1 = p10 + p11
    py1 = p01 + p11
    hx = binary_entropy(px1)
    hy = binary_entropy(py1)
    hxy = -(xlog2x(p00) + xlog2x(p01) + xlog2x(p10) + xlog2x(p11))
    mi = max(0.0, hx + hy - hxy)
    return {
        "H_X": hx,
        "H_Y": hy,
        "H_XY": hxy,
        "I_XY": mi,
        "H_Y_given_X": max(0.0, hxy - hx),
    }


def kl_divergence_bits(p_probs: Sequence[float], q_probs: Sequence[float]) -> float:
    """Compute D_KL(P || Q) in bits."""
    acc = 0.0
    for p, q in zip(p_probs, q_probs):
        if p > 0.0:
            if q <= 0.0:
                return float("inf")
            acc += p * math.log2(p / q)
    return acc


def fft_radix2(values: Sequence[complex | float], inverse: bool = False) -> List[complex]:
    """Iterative Cooley-Tukey radix-2 FFT for length M = 2^k."""
    m = len(values)
    if m == 0 or (m & (m - 1)) != 0:
        raise ValueError(f"FFT length {m} must be a power of 2")
    x = [complex(v) for v in values]
    j = 0
    for i in range(1, m):
        bit = m >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            x[i], x[j] = x[j], x[i]

    sign = 1.0 if inverse else -1.0
    length = 2
    while length <= m:
        half = length >> 1
        step_ang = sign * 2.0 * math.pi / length
        twiddles = [cmath.exp(1j * step_ang * k) for k in range(half)]
        for i in range(0, m, length):
            for k in range(half):
                u = x[i + k]
                v = x[i + k + half] * twiddles[k]
                x[i + k] = u + v
                x[i + k + half] = u - v
        length <<= 1

    if inverse:
        inv_m = 1.0 / m
        for i in range(m):
            x[i] *= inv_m
    return x


def normalized_spectral_entropy(spectrum: Sequence[complex], exclude_dc: bool = True) -> float:
    """Normalized Shannon entropy H_spec in [0, 1] of |S(k)|^2 power spectrum."""
    start = 1 if exclude_dc else 0
    powers = [abs(spectrum[k]) ** 2 for k in range(start, len(spectrum))]
    total = sum(powers)
    k_count = len(powers)
    if total <= 0.0 or k_count <= 1:
        return 0.0
    inv = 1.0 / total
    h = -sum(xlog2x(p * inv) for p in powers)
    return h / math.log2(k_count)
