"""Unit tests for descent_lib.py."""

import unittest
from decimal import Decimal

from bsd_lib import EllipticCurve
from descent_lib import (
    certify_curve_bsd,
    general_two_selmer,
    quartic_locally_soluble,
    two_isogeny_selmer,
)
from exp4_explicit_formula_and_zeros import compute_hardy_zeros, mestre_explicit_bound
from exp4b_three_isogeny_rank_ge2 import three_isogeny_sel_hat


class TestDescentLib(unittest.TestCase):
    def test_quartic_local_solubility(self) -> None:
        # Lind's counterexample to Hasse principle: 2 w^2 = x^4 - 17 z^4 <=> y^2 = 2 x^4 - 34 z^4
        # Locally soluble everywhere, globally insoluble!
        self.assertTrue(quartic_locally_soluble((2, 0, 0, 0, -34), [2, 17]))
        # Negative definite: y^2 = -x^4 - 1 -> not soluble over R
        self.assertFalse(quartic_locally_soluble((-1, 0, 0, 0, -1), [2]))
        # Locally insoluble at p=3: y^2 = 3 x^4 + 2 z^4 (v_3(3x^4+2z^4) is 0 (mod 3 = 2, non-res) or 1 (odd))
        self.assertFalse(quartic_locally_soluble((3, 0, 0, 0, 2), [2, 3]))
        # Locally insoluble at p=2: y^2 = 2 x^4 + 3 z^4 (mod 8: 2x^4 in {0,2}, 3z^4 in {0,3}, odd val is 3 or 5)
        self.assertFalse(quartic_locally_soluble((2, 0, 0, 0, 3), [2, 3]))

    def test_two_isogeny_selmer(self) -> None:
        # E_5: y^2 = x^3 - 25 x (5 is congruent? Yes, r=1!)
        E5 = EllipticCurve(0, 0, 0, -25, 0)
        res5 = two_isogeny_selmer(E5)
        self.assertIsNotNone(res5)
        self.assertEqual(res5["rank_upper_bound"], 1)  # type: ignore[index]

        # E_1: y^2 = x^3 - x (rank 0)
        E1 = EllipticCurve(0, 0, 0, -1, 0)
        res1 = two_isogeny_selmer(E1)
        self.assertEqual(res1["rank_upper_bound"], 0)  # type: ignore[index]

        # E_34: y^2 = x^3 - 1156 x (rank 2, CM)
        E34 = EllipticCurve(0, 0, 0, -1156, 0)
        res34 = two_isogeny_selmer(E34)
        self.assertEqual(res34["rank_upper_bound"], 2)  # type: ignore[index]

    def test_general_two_selmer_and_certificates(self) -> None:
        # 389a1 (rank 2, non-CM, no 2-torsion) -> unconditionally prove Weak BSD!
        E389 = EllipticCurve(0, 1, 1, -2, 0)
        cert389 = certify_curve_bsd(E389, prec=28)
        self.assertTrue(cert389["alg_rank_proved"])
        self.assertEqual(cert389["r_lower"], 2)
        self.assertTrue(cert389["weak_bsd_proved"])
        self.assertLess(abs(Decimal(cert389["sha_an"]) - Decimal(1)), Decimal("1e-18"))

        # 433a1 (rank 2)
        E433 = EllipticCurve(1, 0, 0, 0, 1)
        cert433 = certify_curve_bsd(E433, prec=28)
        self.assertTrue(cert433["alg_rank_proved"])
        self.assertEqual(cert433["r_lower"], 2)
        self.assertTrue(cert433["weak_bsd_proved"])
        self.assertLess(abs(Decimal(cert433["sha_an"]) - Decimal(1)), Decimal("1e-18"))

        # 5077a1 (rank 3) -> unconditionally prove Weak BSD!
        E5077 = EllipticCurve(0, 0, 1, -7, 6)
        cert5077 = certify_curve_bsd(E5077, prec=28)
        self.assertTrue(cert5077["alg_rank_proved"])
        self.assertEqual(cert5077["r_lower"], 3)
        self.assertTrue(cert5077["weak_bsd_proved"])
        self.assertLess(abs(Decimal(cert5077["sha_an"]) - Decimal(1)), Decimal("1e-18"))

        # E_34 (rank 2 CM congruent number curve)
        E34 = EllipticCurve(0, 0, 0, -1156, 0)
        cert34 = certify_curve_bsd(E34, prec=26)
        self.assertTrue(cert34["alg_rank_proved"])
        self.assertEqual(cert34["r_lower"], 2)
        self.assertTrue(cert34["weak_bsd_proved"])

    def test_parity_fix_and_three_isogeny_and_mestre(self) -> None:
        # Curves that previously triggered real-component fallback in _quartic_kummer_sig
        for c in ((0, 0, 0, -7, -7), (1, 0, 0, -6, -6)):
            E = EllipticCurve(*c)
            sel = general_two_selmer(E, a_max=90, lift_points=False)
            self.assertEqual(sel["rank_upper_bound"], 0)
            self.assertTrue(sel["is_power_of_2"])

        # 3-isogeny Selmer on y^2 + 19 y = x^3 (rank 2 CM)
        sel3 = three_isogeny_sel_hat(0, 19)
        self.assertGreaterEqual(sel3["sel_hat_dim_f3"], 1)

        # Mestre explicit formula & Hardy Z zeros on 389a1
        E389 = EllipticCurve(0, 1, 1, -2, 0)
        m_res = mestre_explicit_bound(E389, X=1500)
        self.assertGreaterEqual(m_res["mestre_upper_bound"], 2.0)
        self.assertLess(m_res["mestre_upper_bound"], 2.05)
        hz = compute_hardy_zeros(E389, t_max=6.0, dt=0.1, num_zeros=2)
        self.assertGreaterEqual(len(hz["zeros"]), 1)
        self.assertAlmostEqual(hz["zeros"][0], 2.8761, places=3)


if __name__ == "__main__":
    unittest.main()
