"""Verification tests for experiment helper functions and output integrity."""

import json
import unittest
from pathlib import Path

from exp1_comet_hl import compute_singular_factors
from exp3_parity_chen import build_spf_and_omega


class TestExperiments(unittest.TestCase):
    def test_singular_factors(self):
        sf = compute_singular_factors(30)
        # n=1, 2, 4, 8: no odd prime factors -> 1.0
        for n in (1, 2, 4, 8):
            self.assertAlmostEqual(sf[n], 1.0)
        # n=3, 6, 12: only odd prime 3 -> (3-1)/(3-2) = 2.0
        for n in (3, 6, 12):
            self.assertAlmostEqual(sf[n], 2.0)
        # n=15, 30: odd primes 3, 5 -> 2.0 * (4/3) = 8/3
        for n in (15, 30):
            self.assertAlmostEqual(sf[n], 8.0 / 3.0)

    def test_spf_and_omega(self):
        spf, omega = build_spf_and_omega(100)
        self.assertEqual(spf[1], 1)
        self.assertEqual(omega[1], 0)
        self.assertEqual(omega[2], 1)
        self.assertEqual(omega[12], 3)  # 2 * 2 * 3
        self.assertEqual(omega[30], 3)  # 2 * 3 * 5
        self.assertEqual(omega[64], 6)  # 2^6
        self.assertEqual(omega[97], 1)  # prime

    def test_result_artifacts_exist_and_consistent(self):
        base = Path(__file__).resolve().parent
        for fname in [
            "exp1_results.json",
            "exp2_results.json",
            "exp3_results.json",
            "exp4_results.json",
        ]:
            p = base / fname
            self.assertTrue(p.exists(), f"Missing {fname}")
            data = json.loads(p.read_text())
            self.assertIsInstance(data, dict)

        exp1 = json.loads((base / "exp1_results.json").read_text())
        self.assertTrue(exp1["all_verified_goldbach"])
        self.assertEqual(exp1["max_even_tested"], 2_000_000)

        exp2 = json.loads((base / "exp2_results.json").read_text())
        self.assertEqual(exp2["max_even_verified"], 300_000_000)
        self.assertEqual(exp2["total_even_numbers_verified"], 149_999_999)
        # Records must be strictly increasing in both 2n and p_min
        recs = exp2["records"]
        for a, b in zip(recs, recs[1:]):
            self.assertLess(a["2n"], b["2n"])
            self.assertLess(a["p_min"], b["p_min"])
            self.assertEqual(b["p_min"] + b["q"], b["2n"])


if __name__ == "__main__":
    unittest.main()
