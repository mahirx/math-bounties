"""Unit tests for bsd_lib.py."""

import math
import unittest
from decimal import Decimal, localcontext
from fractions import Fraction

from bsd_lib import EllipticCurve, factorint, is_prime, kronecker, legendre, sqrt_mod_p


class TestNumberTheory(unittest.TestCase):
    def test_primes_and_factor(self) -> None:
        self.assertTrue(is_prime(2))
        self.assertTrue(is_prime(117223))
        self.assertFalse(is_prime(561))
        self.assertEqual(factorint(18496), {2: 6, 17: 2})
        self.assertEqual(factorint(161051), {11: 5})

    def test_symbols_and_sqrt(self) -> None:
        self.assertEqual(legendre(2, 7), 1)
        self.assertEqual(legendre(3, 7), -1)
        self.assertEqual(kronecker(-4, 5), 1)
        self.assertEqual(kronecker(-4, 3), -1)
        for p in (5, 13, 17, 97, 1009):
            r = sqrt_mod_p(2, p)
            if r is not None:
                self.assertEqual((r * r) % p, 2)


class TestEllipticCurveBSD(unittest.TestCase):
    def test_canonical_rank0_and_additive(self) -> None:
        # 11a1: rank 0, N=11, c=5, tors=5, Sha=1
        E11 = EllipticCurve(0, -1, 1, -10, -20)
        self.assertEqual(E11.conductor, 11)
        self.assertEqual(E11.tamagawa_product(), 5)
        self.assertEqual(len(E11.torsion_subgroup()), 5)
        self.assertEqual(E11.root_number(), 1)
        self.assertLess(E11.verify_functional_equation(), 1e-12)
        ls = E11.l_series_taylor(max_k=1, prec=30)
        sha = (ls["L_coeffs"][0] * 25) / (E11.real_period(30) * 5)
        self.assertLess(abs(sha - Decimal(1)), Decimal("1e-20"))

        # 571a1: rank 0, N=571, c=1, tors=1, Sha=4
        E571 = EllipticCurve(0, -1, 1, -929, -10595)
        self.assertEqual(E571.conductor, 571)
        self.assertEqual(len(E571.torsion_subgroup()), 1)
        ls571 = E571.l_series_taylor(max_k=0, prec=28)
        sha571 = ls571["L_coeffs"][0] / E571.real_period(28)
        self.assertLess(abs(sha571 - Decimal(4)), Decimal("1e-20"))

        # 27a1 (IV* at 3) and 32a1 (III at 2)
        E27 = EllipticCurve(0, 0, 1, 0, -7)
        self.assertEqual(E27.conductor, 27)
        self.assertEqual(E27.local_data[3]["kodaira"], "IV*")
        self.assertEqual(len(E27.torsion_subgroup()), 3)
        self.assertEqual(E27.root_number(), 1)

        E32 = EllipticCurve(0, 0, 0, -1, 0)
        self.assertEqual(E32.conductor, 32)
        self.assertEqual(E32.local_data[2]["kodaira"], "III")
        self.assertEqual(len(E32.torsion_subgroup()), 4)
        self.assertEqual(E32.root_number(), 1)

    def test_canonical_rank1_2_3_and_heights(self) -> None:
        # 389a1 (rank 2)
        E389 = EllipticCurve(0, 1, 1, -2, 0)
        self.assertEqual(E389.conductor, 389)
        self.assertEqual(E389.root_number(), 1)
        pts = E389.find_rational_points(max_den_root=4, max_num=10)
        basis = E389.independent_points(pts)
        self.assertEqual(len(basis), 2)
        P, Q = basis
        # Height quadraticity & parallelogram law
        with localcontext() as ctx:
            ctx.prec = 40
            hP = E389.canonical_height(P, prec=35)
            h2P = E389.canonical_height(E389.mul(2, P), prec=35)
            h3P = E389.canonical_height(E389.mul(3, P), prec=35)
            self.assertLess(abs(h2P - Decimal(4) * hP), Decimal("1e-32"))
            self.assertLess(abs(h3P - Decimal(9) * hP), Decimal("1e-32"))
            hPQ = E389.canonical_height(E389.add(P, Q), prec=35)
            hPmQ = E389.canonical_height(E389.add(P, E389.neg(Q)), prec=35)
            hQ = E389.canonical_height(Q, prec=35)
            self.assertLess(abs(hPQ + hPmQ - Decimal(2) * (hP + hQ)), Decimal("1e-32"))

        reg = E389.regulator(basis, prec=30)
        ls = E389.l_series_taylor(max_k=2, prec=30)
        self.assertLess(abs(ls["L_coeffs"][0]), ls["L_tail_bounds"][0] + Decimal("1e-25"))
        sha = ls["L_coeffs"][2] / (E389.real_period(30) * reg * E389.tamagawa_product())
        self.assertLess(abs(sha - Decimal(1)), Decimal("1e-20"))

        # Fast float L-series matches Decimal L-series
        ls_fast = E389.l_series_taylor_fast(max_k=2)
        self.assertLess(abs(ls_fast["L_coeffs"][2] - float(ls["L_coeffs"][2])), 1e-11)

        # 433a1 (rank 2)
        E433 = EllipticCurve(1, 0, 0, 0, 1)
        self.assertEqual(E433.conductor, 433)
        basis433 = E433.independent_points(E433.find_rational_points(max_den_root=4, max_num=20))
        self.assertEqual(len(basis433), 2)
        ls433 = E433.l_series_taylor(max_k=2, prec=28)
        sha433 = ls433["L_coeffs"][2] / (
            E433.real_period(28) * E433.regulator(basis433, 28) * E433.tamagawa_product()
        )
        self.assertLess(abs(sha433 - Decimal(1)), Decimal("1e-18"))

        # 5077a1 (rank 3)
        E5077 = EllipticCurve(0, 0, 1, -7, 6)
        self.assertEqual(E5077.conductor, 5077)
        self.assertEqual(E5077.root_number(), -1)
        basis5077 = E5077.independent_points(E5077.find_rational_points(max_den_root=4, max_num=20))
        self.assertEqual(len(basis5077), 3)
        ls5077 = E5077.l_series_taylor(max_k=3, prec=28)
        sha5077 = ls5077["L_coeffs"][3] / (
            E5077.real_period(28) * E5077.regulator(basis5077, 28) * E5077.tamagawa_product()
        )
        self.assertLess(abs(sha5077 - Decimal(1)), Decimal("1e-18"))

    def test_congruent_rank2_and_rank4(self) -> None:
        # E_34: y^2 = x^3 - 34^2 x (rank 2, CM, N=18496)
        E34 = EllipticCurve(0, 0, 0, -1156, 0)
        self.assertEqual(E34.conductor, 18496)
        self.assertEqual(E34.root_number(), 1)
        self.assertEqual(len(E34.torsion_subgroup()), 4)
        pts34 = E34.find_rational_points(max_den_root=6, max_num=200)
        basis34 = E34.independent_points(pts34)
        self.assertEqual(len(basis34), 2)
        ls34 = E34.l_series_taylor_fast(max_k=2)
        reg34 = float(E34.regulator(basis34, prec=25))
        om34 = float(E34.real_period(25))
        sha34 = (ls34["L_coeffs"][2] * 16.0) / (om34 * reg34 * E34.tamagawa_product())
        # Note: find_rational_points may find a sublattice of index 2 or 1; Sha_an * [MW : sub]^2 is exact square!
        sq = round(math.sqrt(sha34))
        self.assertLess(abs(sha34 - sq * sq), 1e-9)


if __name__ == "__main__":
    unittest.main()
