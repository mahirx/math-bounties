"""Unit tests for info_rigidity_lib and Experiments 5-7 result integrity."""

from __future__ import annotations

import json
import math
import unittest
from pathlib import Path

from exp10_maynard_tao_parity import solve_maynard_variational
from exp11_adaptive_deep_dive import von_mises_maxent_phase_entropy
from exp13_function_field_fq import poly_add, poly_deriv, poly_gcd, poly_mul
from exp14_zeta_zeros_explicit import riemann_siegel_Z
from info_rigidity_lib import (
    binary_entropy,
    build_arithmetic_tables,
    fft_radix2,
    kl_divergence_bits,
    mutual_information_2x2,
    normalized_spectral_entropy,
    pack_bits_lsb,
)


class TestInfoRigidity(unittest.TestCase):
    def test_arithmetic_tables_and_bitmask_chowla(self):
        spf, omega, mu, primes = build_arithmetic_tables(200)
        self.assertEqual(primes[:5], [2, 3, 5, 7, 11])
        self.assertEqual(mu[1], 1)
        self.assertEqual(mu[4], 0)
        self.assertEqual(mu[30], -1)  # 2*3*5
        self.assertEqual(omega[12], 3)

        # Verify bitmask Liouville Chowla sum at T=100 against direct loop
        T = 100
        L = 120
        liou_bits = bytearray(1 if (omega[m] & 1) else 0 for m in range(L + 1))
        liou_bits[0] = 0
        B, B_rev, L_out = pack_bits_lsb(liou_bits)
        self.assertEqual(L_out, L)
        mask = (1 << T) - 2
        diff_b = ((B & mask) ^ ((B_rev >> (L - T)) & mask)).bit_count()
        sum_lam_bitmask = (T - 1) - 2 * diff_b

        sum_lam_direct = sum(
            (-1 if (omega[m] & 1) else 1) * (-1 if (omega[T - m] & 1) else 1)
            for m in range(1, T)
        )
        self.assertEqual(sum_lam_bitmask, sum_lam_direct)

    def test_entropy_and_mi_properties(self):
        self.assertAlmostEqual(binary_entropy(0.5), 1.0)
        self.assertAlmostEqual(binary_entropy(0.0), 0.0)
        # Independent 2x2 table -> MI = 0
        mi_ind = mutual_information_2x2(9, 3, 3, 1)
        self.assertAlmostEqual(mi_ind["I_XY"], 0.0, places=12)
        # Perfectly correlated 2x2 table -> MI = 1 bit
        mi_dep = mutual_information_2x2(10, 0, 0, 10)
        self.assertAlmostEqual(mi_dep["I_XY"], 1.0, places=12)
        # KL divergence >= 0 and 0 iff identical
        self.assertAlmostEqual(kl_divergence_bits([0.25, 0.75], [0.25, 0.75]), 0.0)
        self.assertGreater(kl_divergence_bits([0.5, 0.5], [0.25, 0.75]), 0.0)

    def test_fft_convolution_and_spectral_entropy(self):
        M = 64
        # Delta impulse has perfectly flat power spectrum -> normalized entropy 1.0
        impulse = [1.0] + [0.0] * (M - 1)
        spec_imp = fft_radix2(impulse)
        self.assertAlmostEqual(normalized_spectral_entropy(spec_imp, exclude_dc=True), 1.0, places=12)

        # Constant cosine wave -> concentrated power -> low spectral entropy
        cos_wave = [math.cos(2.0 * math.pi * 3 * x / M) for x in range(M)]
        spec_cos = fft_radix2(cos_wave)
        self.assertLess(normalized_spectral_entropy(spec_cos, exclude_dc=True), 0.25)

    def test_exp5_exp6_exp7_artifacts_consistent(self):
        base = Path(__file__).resolve().parent
        exp5 = json.loads((base / "exp5_results.json").read_text())
        exp6 = json.loads((base / "exp6_results.json").read_text())
        exp7 = json.loads((base / "exp7_results.json").read_text())

        self.assertEqual(exp5["max_n"], 2_000_000)
        self.assertGreater(len(exp5["part_a_crt_mutual_information"]), 0)
        for entry in exp5["part_a_crt_mutual_information"]:
            # Counterexample MI on U_2310 must vastly exceed actual sifted MI
            u2310 = entry["crt_levels"]["2310"]
            self.assertGreater(u2310["ratio_ce_to_actual"], 100.0)

        for row in exp6["part_a_spectral_rigidity"]:
            self.assertAlmostEqual(row["G_ord_exact"], row["G_ord_fft"], places=3)

        for bundle in exp7["target_bundles"]:
            by_model = {c["model"]: c for c in bundle["comparisons"]}
            self.assertGreater(by_model["true_primes"]["G_ord_exact"], 0)
            self.assertEqual(by_model["zero_goldbach_minimal_d840"]["G_ord_exact"], 0)
            self.assertGreater(
                by_model["zero_goldbach_minimal_d840"]["sifted_MI_U210_bits"],
                100.0 * by_model["true_primes"]["sifted_MI_U210_bits"],
            )
            self.assertLess(
                by_model["zero_goldbach_minimal_d840"]["signed_minor_phase_alignment"],
                -0.1,
            )

    def test_maynard_variational_and_maxent_helpers(self):
        m1 = solve_maynard_variational(1, 4)
        self.assertAlmostEqual(m1["M_k"], 1.0, places=5)
        m5 = solve_maynard_variational(5, 4)
        self.assertGreater(m5["M_k"], 2.0)

        vm0 = von_mises_maxent_phase_entropy(0.0)
        self.assertAlmostEqual(vm0["maxent_H_phase_norm"], 1.0, places=5)
        vm_neg = von_mises_maxent_phase_entropy(-0.5)
        self.assertLess(vm_neg["maxent_H_phase_norm"], 0.95)

    def test_exp8_to_exp12_artifacts_consistent(self):
        base = Path(__file__).resolve().parent
        exp8 = json.loads((base / "exp8_results.json").read_text())
        exp9 = json.loads((base / "exp9_results.json").read_text())
        exp10 = json.loads((base / "exp10_results.json").read_text())
        exp11 = json.loads((base / "exp11_results.json").read_text())
        exp12 = json.loads((base / "exp12_results.json").read_text())

        self.assertEqual(exp8["max_n"], 20_000_000)
        self.assertEqual(len(exp8["part_a1_chowla_20m"]), 8)
        self.assertEqual(exp9["num_runs"], 36)
        self.assertGreater(len(exp10["part_c1_maynard_variational"]), 8)
        self.assertEqual(exp11["max_n"], 50_000_000)
        self.assertEqual(exp12["max_n"], 100_000_000)
        self.assertEqual(exp12["part_e0_gaussian_2d_goldbach"]["failures"], 0)
        for row in exp12["part_e2_fft_2p23_rigidity"]:
            self.assertGreater(row["H_phase_actual"], row["von_mises_maxent_H_phase_for_zero"])

    def test_fq_poly_and_riemann_siegel_helpers(self):
        # F_2[t]: (t+1)*(t+1) = t^2 + 1 -> 3 * 3 = 5 in binary encoding
        self.assertEqual(poly_mul(3, 3, 2), 5)
        self.assertEqual(poly_add(5, 3, 2), 6)
        self.assertEqual(poly_gcd(6, 5, 2), 3)  # gcd(t(t+1), (t+1)^2) = t+1 (3)
        # F_3[t]: d/dt (t^3 + 2t + 1) = 3t^2 + 2 == 2 (mod 3)
        f3 = 1 * 27 + 0 * 9 + 2 * 3 + 1
        self.assertEqual(poly_deriv(f3, 3), 2)

        # First nontrivial Riemann zeta zero near 14.1347: sign change between 14.0 and 14.3
        self.assertLess(riemann_siegel_Z(14.0) * riemann_siegel_Z(14.3), 0.0)

    def test_exp13_to_exp18_artifacts_consistent(self):
        base = Path(__file__).resolve().parent
        exp13 = json.loads((base / "exp13_results.json").read_text())
        exp14 = json.loads((base / "exp14_results.json").read_text())
        exp15 = json.loads((base / "exp15_results.json").read_text())
        exp16 = json.loads((base / "exp16_results.json").read_text())
        exp17 = json.loads((base / "exp17_results.json").read_text())
        exp18 = json.loads((base / "exp18_results.json").read_text())

        for fld in exp13["fields"]:
            self.assertEqual(fld["goldbach_failures"], 0)
        self.assertGreater(exp14["num_zeta_zeros_computed"], 20_000)
        self.assertGreater(exp14["spectral_comet_convergence"][-1]["comet_pearson_r"], 0.999)
        self.assertEqual(len(exp15["part_l1_lattice_abc"]), 10)
        self.assertEqual(len(exp16["cayley_graphs"]), 5)
        self.assertEqual(exp17["part_v1_lemoine"]["failures"], 0)
        self.assertEqual(exp17["part_v2_1mod4_goldbach"]["last_failure"], 62)
        self.assertEqual(exp18["sophie_germain_mod6_4"]["last_compatible_failure"], 7018)


if __name__ == "__main__":
    unittest.main()
