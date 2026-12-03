"""Core prime sieve and Goldbach computation utilities."""

from __future__ import annotations

import math
from typing import List, Tuple


def simple_sieve_odd(limit: int) -> bytearray:
    """Return a bytearray `arr` where `arr[i]` is 1 iff `2*i + 1` is prime, for `2*i + 1 <= limit`."""
    if limit < 1:
        return bytearray()
    size = (limit + 1) // 2
    arr = bytearray([1]) * size
    arr[0] = 0  # 1 is not prime
    r = math.isqrt(limit)
    for i in range(1, r // 2 + 1):
        if arr[i]:
            p = 2 * i + 1
            start = (p * p) // 2
            cnt = (size - 1 - start) // p + 1
            arr[start::p] = bytearray(cnt)
    return arr


def primes_up_to(limit: int) -> List[int]:
    """Return a sorted list of all primes <= limit."""
    if limit < 2:
        return []
    arr = simple_sieve_odd(limit)
    primes = [2]
    primes.extend(2 * i + 1 for i, is_p in enumerate(arr) if is_p)
    return primes


def odd_primes_range(low: int, high: int, base_primes: List[int]) -> bytearray:
    """Return bytearray `arr` for odd integers in [low_odd, high] (inclusive).

    `low` is rounded up to an odd integer >= 3. `arr[i]` is 1 iff `low_odd + 2*i` is prime.
    `base_primes` must contain all odd primes <= isqrt(high).
    """
    low_odd = max(3, low if low % 2 == 1 else low + 1)
    if high < low_odd:
        return bytearray()
    high_odd = high if high % 2 == 1 else high - 1
    size = (high_odd - low_odd) // 2 + 1
    arr = bytearray([1]) * size

    for p in base_primes:
        if p == 2:
            continue
        p2 = p * p
        if p2 > high_odd:
            break
        if p2 >= low_odd:
            start_val = p2
        else:
            rem = low_odd % p
            start_val = low_odd if rem == 0 else low_odd + (p - rem)
            if start_val % 2 == 0:
                start_val += p
        if start_val <= high_odd:
            start_idx = (start_val - low_odd) // 2
            cnt = (size - 1 - start_idx) // p + 1
            arr[start_idx::p] = bytearray(cnt)
    return arr


def pack_odd_bitmasks(arr: bytearray) -> Tuple[int, int, int]:
    """Pack an odd-prime bytearray into (P, P_rev, L).

    Bit k of P is 1 iff 2*k + 1 is prime (0 <= k < L).
    Bit j of P_rev is bit (L - 1 - j) of P.
    """
    L = len(arr)
    P = int(bytes(48 + b for b in arr[::-1]), 2)
    P_rev = int(bytes(48 + b for b in arr), 2)
    return P, P_rev, L


def goldbach_count_bitmask(n: int, P: int, P_rev: int, L: int) -> int:
    """Return exact unordered Goldbach count G(2n) for 2n >= 6 and n <= L.

    Counts unordered pairs (p, q) of primes with p <= q and p + q = 2n.
    """
    if n < 3 or n > L:
        raise ValueError(f"n={n} out of supported range [3, {L}]")
    ordered = (P & (P_rev >> (L - n))).bit_count()
    # If n itself is an odd prime (2*k+1 = n => k = (n-1)//2), (n, n) was counted once.
    n_is_prime = 1 if (n % 2 == 1 and ((P >> ((n - 1) // 2)) & 1)) else 0
    return (ordered + n_is_prime) // 2


def twin_prime_constant(num_primes: int = 200_000) -> float:
    """Compute twin-prime constant C2 = prod_{p>2} (1 - 1/(p-1)^2) accurately."""
    primes = primes_up_to(num_primes)
    c2 = 1.0
    for p in primes:
        if p > 2:
            pm1 = p - 1
            c2 *= 1.0 - 1.0 / (pm1 * pm1)
    # Tail correction: sum_{p > M} 1/(p-1)^2 ~ 1 / (M * ln M)
    m = primes[-1]
    c2 *= 1.0 - 1.0 / (m * math.log(m))
    return c2


def li2_table(max_n: int, step: int = 2) -> List[float]:
    """Compute integral_2^x dt / (ln t)^2 using Simpson / midpoint rule on intervals."""
    # Midpoint rule per step of width `step` is O(step^2 / (x ln^3 x)) accurate for x >= 6.
    vals = [0.0] * (max_n // step + 1)
    acc = 0.0
    for idx in range(1, len(vals)):
        x_hi = idx * step
        x_lo = x_hi - step
        if x_hi <= 2:
            continue
        if x_lo < 2:
            x_lo = 2
        mid = 0.5 * (x_lo + x_hi)
        ln_mid = math.log(mid)
        acc += (x_hi - x_lo) / (ln_mid * ln_mid)
        vals[idx] = acc
    return vals
