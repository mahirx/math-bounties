"""Unit tests for barrier_lib.py."""

from __future__ import annotations

import json
import math
import pathlib
import unittest

from barrier_lib import (
    build_extended_tables,
    eval_prime_power_series,
    gowers_u2_norm_from_fft,
    gowers_u3_norm_exact,
    major_arc_mask,
    vaughan_decomposition_exact,
)
from info_rigidity_lib import fft_radix2


class TestBarrierLib(unittest.TestCase):
    def test_vaughan_identity_exact(self) -> None:
        limit = 1500
        _, _, _, mu, lam, _ = build_extended_tables(limit)
        for u, v in [(10, 12), (11, 11), (15, 20)]:
            t0, t1, t2, t3 = vaughan_decomposition_exact(limit, u, v, mu, lam)
            max_err = 0.0
            for n in range(1, limit + 1):
                recon = t0[n] + t1[n] + t2[n] + t3[n]
                max_err = max(max_err, abs(recon - lam[n]))
            self.assertLess(max_err, 1e-10, f"Vaughan failed for U={u}, V={v}")

    def test_gowers_norms_exact(self) -> None:
        m = 64
        ones = [1.0] * m
        spec = fft_radix2(ones)
        self.assertAlmostEqual(gowers_u2_norm_from_fft(spec, m), 1.0, places=10)
        self.assertAlmostEqual(gowers_u3_norm_exact(ones), 1.0, places=10)

        # Delta function at 0: ||delta||_{U^2}^4 = M^{-4} * M * 1 = M^{-3} -> M^{-3/4}
        delta = [1.0] + [0.0] * (m - 1)
        spec_d = fft_radix2(delta)
        self.assertAlmostEqual(
            gowers_u2_norm_from_fft(spec_d, m), m ** (-0.75), places=10
        )

    def test_major_arc_and_parseval(self) -> None:
        m = 256
        mask = major_arc_mask(m, 4, width_factor=1.0)
        self.assertEqual(mask[0], 1)  # 0/1 center
        self.assertEqual(mask[m // 2], 1)  # 1/2 center
        vals = [1.0 if i % 2 == 1 else 0.0 for i in range(m)]
        spec = fft_radix2(vals)
        energy_total = sum(abs(v) ** 2 for v in spec)
        energy_maj = sum(abs(spec[k]) ** 2 for k in range(m) if mask[k])
        energy_min = sum(abs(spec[k]) ** 2 for k in range(m) if not mask[k])
        self.assertAlmostEqual(energy_maj + energy_min, energy_total, places=9)
        self.assertAlmostEqual(energy_total, m * sum(v * v for v in vals), places=9)

    def test_prime_power_series(self) -> None:
        val = eval_prime_power_series([2, 3, 5], 0.5, 0.0)
        expected = 0.5**2 + 0.5**3 + 0.5**5
        self.assertAlmostEqual(val.real, expected, places=12)
        self.assertAlmostEqual(val.imag, 0.0, places=12)

    def test_exp19_to_exp31_artifacts_consistent(self) -> None:
        root = pathlib.Path(__file__).resolve().parent
        for idx in range(19, 32):
            p = root / f"exp{idx}_results.json"
            self.assertTrue(p.exists(), f"Missing {p}")

        e19 = json.loads((root / "exp19_results.json").read_text())
        for row in e19["part_a_selberg_parity_measure"]:
            self.assertEqual(row["w_plus_prime_mass"], 0)
            self.assertLess(row["mean_bv_relative_discrepancy"], 0.1)

        e21 = json.loads((root / "exp21_results.json").read_text())
        for row in e21["scales"]:
            self.assertLess(row["max_vaughan_recon_err"], 1e-9)
            self.assertGreater(row["binary_CS_minor_L2_over_main_term"], 1.0)
            self.assertLess(row["ternary_CS_bound_over_main_term"], 1.0)

        e22 = json.loads((root / "exp22_results.json").read_text())
        for row in e22["results"]:
            self.assertGreater(row["unweighted_minor_L2_over_main"], 1.0)

        e23 = json.loads((root / "exp23_results.json").read_text())
        for w in e23["windows"]:
            self.assertGreater(w["min_G"], 0)
            self.assertGreater(w["mean_G_over_HL"], 0.98)

        e25 = json.loads((root / "exp25_results.json").read_text())
        for res in e25["results"]:
            for t in res["targets"]:
                self.assertAlmostEqual(
                    t["major_arc_G"] + t["minor_arc_G_signed"],
                    t["exact_G_ordered"],
                    places=2,
                )

        e28 = json.loads((root / "exp28_results.json").read_text())
        fb = e28["part_b_frontier"]
        self.assertEqual(fb["max_even_verified"], 79_500_000_000)
        self.assertEqual(fb["total_even_verified"], 39_749_999_999)
        self.assertEqual(fb["global_max_pmin"], 2803)
        self.assertEqual(fb["histogram"][">3000"]["count"], 0)

        e29 = json.loads((root / "exp29_results.json").read_text())
        for row in e29["selberg_10m"]:
            self.assertEqual(row["w_plus_prime_mass"], 0)
            self.assertLess(row["mean_bv_relative_discrepancy"], 0.02)

        e30 = json.loads((root / "exp30_results.json").read_text())
        b1 = e30["part_a_beurling_counterexamples"]["beurling_B1_1mod4"]
        self.assertAlmostEqual(b1["PNT_ratio_at_limit"], 1.0, places=5)
        self.assertEqual(b1["mod4_eq0_failures"], b1["mod4_eq0_total"])

        e31 = json.loads((root / "exp31_results.json").read_text())
        self.assertGreater(e31["zeros_computed"], 20000)


if __name__ == "__main__":
    unittest.main()
