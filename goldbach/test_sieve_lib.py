"""Unit tests for sieve_lib.py."""

import math
import unittest

from sieve_lib import (
    goldbach_count_bitmask,
    odd_primes_range,
    pack_odd_bitmasks,
    primes_up_to,
    simple_sieve_odd,
    twin_prime_constant,
)


def brute_goldbach_count(even_n: int, prime_set: set[int]) -> int:
    count = 0
    for p in range(2, even_n // 2 + 1):
        if p in prime_set and (even_n - p) in prime_set:
            count += 1
    return count


class TestSieveLib(unittest.TestCase):
    def test_primes_up_to_small(self):
        self.assertEqual(primes_up_to(1), [])
        self.assertEqual(primes_up_to(2), [2])
        self.assertEqual(
            primes_up_to(50),
            [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47],
        )
        # pi(10000) = 1229
        self.assertEqual(len(primes_up_to(10_000)), 1229)

    def test_segmented_matches_simple(self):
        limit = 50_000
        expected = set(primes_up_to(limit))
        base = primes_up_to(math.isqrt(limit))
        found = {2}
        for lo in range(3, limit + 1, 5000):
            hi = min(limit, lo + 4999)
            low_odd = lo if lo % 2 == 1 else lo + 1
            seg = odd_primes_range(lo, hi, base)
            for i, is_p in enumerate(seg):
                if is_p:
                    found.add(low_odd + 2 * i)
        self.assertEqual(found, expected)

    def test_goldbach_bitmask_exact(self):
        limit = 4000
        arr = simple_sieve_odd(limit)
        P, P_rev, L = pack_odd_bitmasks(arr)
        pset = set(primes_up_to(limit))
        for even_n in range(6, limit + 1, 2):
            n = even_n // 2
            self.assertEqual(
                goldbach_count_bitmask(n, P, P_rev, L),
                brute_goldbach_count(even_n, pset),
                f"Mismatch at 2n={even_n}",
            )

    def test_twin_prime_constant(self):
        c2 = twin_prime_constant(200_000)
        # Known value: 0.6601618158468695739...
        self.assertAlmostEqual(c2, 0.6601618158, places=6)


if __name__ == "__main__":
    unittest.main()
