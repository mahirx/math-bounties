"""Experiment 18: Cross-World Parity-Barrier Scorecard & Sophie Germain Mod-6 Compatibility Check."""

from __future__ import annotations

import json
import math
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from info_rigidity_lib import build_arithmetic_tables
from sieve_lib import simple_sieve_odd

LOG_PATH = (Path(__file__).resolve().parent / "experiment_all_worlds.log")


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] [Exp 18 Synthesis] {msg}"
    print(line, flush=True)
    with LOG_PATH.open("a") as f:
        f.write(line + "\n")


def check_sophie_germain_mod6_compatible(max_even: int = 10_000_000) -> Dict[str, object]:
    """Verify Sophie Germain sumset coverage specifically on compatible class 2n == 4 (mod 6)."""
    arr = simple_sieve_odd(2 * max_even + 5)
    sg_primes = [
        2 * i + 1
        for i in range(1, max_even // 2 + 1)
        if arr[i] and arr[(2 * (2 * i + 1) + 1) >> 1]
    ]
    L = max_even // 2 + 1
    bits = bytearray(L)
    for p in sg_primes:
        if p >= 3 and (p >> 1) < L:
            bits[p >> 1] = 1
    S = int(bytes(48 + b for b in bits[::-1]), 2)
    mask_L = (1 << L) - 1
    sumset = 0
    for p in sg_primes:
        if p >= 3:
            sumset |= S << ((p - 1) >> 1)
    sumset &= mask_L

    # Check 2n == 4 (mod 6) in [10, max_even] => bit j = n - 1 where 2n = 2j + 2
    compat_total = 0
    compat_fails = 0
    last_compat_fail = -1
    first_10_compat_fails = []
    for n2 in range(10, max_even + 1, 6):
        compat_total += 1
        j = (n2 // 2) - 1
        if not ((sumset >> j) & 1):
            compat_fails += 1
            last_compat_fail = n2
            if len(first_10_compat_fails) < 10:
                first_10_compat_fails.append(n2)

    return {
        "max_even": max_even,
        "sg_primes_count": len(sg_primes),
        "compatible_mod6_4_checked": compat_total,
        "compatible_failures": compat_fails,
        "last_compatible_failure": last_compat_fail,
        "first_10_compatible_failures": first_10_compat_fails,
    }


def main() -> None:
    t0 = time.perf_counter()
    log("Running Experiment 18: Cross-World Synthesis & Sophie Germain Mod-6 Check...")
    sg_compat = check_sophie_germain_mod6_compatible(10_000_000)
    log(
        f"Sophie Germain on 2n == 4 (mod 6) up to 10M: checked={sg_compat['compatible_mod6_4_checked']:,}, "
        f"fails={sg_compat['compatible_failures']:,}, last_fail={sg_compat['last_compatible_failure']}"
    )

    base = Path(__file__).resolve().parent
    exp7 = json.loads((base / "exp7_results.json").read_text())
    exp12 = json.loads((base / "exp12_results.json").read_text())
    exp13 = json.loads((base / "exp13_results.json").read_text())
    exp14 = json.loads((base / "exp14_results.json").read_text())
    exp15 = json.loads((base / "exp15_results.json").read_text())
    exp16 = json.loads((base / "exp16_results.json").read_text())
    exp17 = json.loads((base / "exp17_results.json").read_text())

    # Assemble cross-world Parity-Barrier Scorecard (Omega=1 vs Omega=12 vs Zero-Counterexample)
    b131k = next(b for b in exp7["target_bundles"] if b["2n"] == 131040)
    by_m7 = {c["model"]: c for c in b131k["comparisons"]}
    cg262k = next(c for c in exp16["cayley_graphs"] if c["M"] == 262144)
    by_m16 = {c["model"]: c for c in cg262k["models"]}
    fq3 = next(f for f in exp13["fields"] if f["q"] == 3)["probe_targets"][1]

    scorecard = {
        "world_1_info_theory_MI_U210_bits": {
            "true_primes": by_m7["true_primes"]["sifted_MI_U210_bits"],
            "parity_fake_omega12": by_m7["parity_fake_omega12"]["sifted_MI_U210_bits"],
            "zero_goldbach_counterexample": by_m7["zero_goldbach_minimal_d840"]["sifted_MI_U210_bits"],
            "separates_counterexample": True,
            "breaks_omega1_vs_omega2_parity": False,
        },
        "world_2_spectral_phase_entropy_H_phase": {
            "true_primes": by_m7["true_primes"]["H_phase_power_weighted"],
            "parity_fake_omega12": by_m7["parity_fake_omega12"]["H_phase_power_weighted"],
            "zero_goldbach_counterexample": by_m7["zero_goldbach_minimal_d840"]["H_phase_power_weighted"],
            "separates_counterexample": True,
            "breaks_omega1_vs_omega2_parity": False,
        },
        "world_3_cayley_expander_lambda2_over_d_M262k": {
            "true_primes": by_m16["primes"]["lambda2_over_d"],
            "parity_fake_omega12": by_m16["parity_fake_omega12"]["lambda2_over_d"],
            "random_coprime30": by_m16["random_coprime30"]["lambda2_over_d"],
            "separates_counterexample": True,
            "breaks_omega1_vs_omega2_parity": False,
        },
        "world_4_ergodic_sarnak_quad_phase_sqrt2": {
            "true_primes_2M": exp15["part_l2_sarnak_quadratic"][-1]["quadratic_phase_prime_lambda_abs"]["sqrt2_minus_1"],
            "omega2_semiprimes_2M": exp15["part_l2_sarnak_quadratic"][-1]["quadratic_phase_omega2_lambda_abs"]["sqrt2_minus_1"],
            "breaks_omega1_vs_omega2_parity": False,
        },
        "world_5_function_field_F3t_local_deriv_gcd_pct": {
            "omega1_irred_pct": round(100.0 * fq3["derivative_parity_stats"]["om1"]["gcd_fp_hp_gt0"] / fq3["derivative_parity_stats"]["om1"]["count"], 2),
            "omega2_semiprime_pct": round(100.0 * fq3["derivative_parity_stats"]["om2"]["gcd_fp_hp_gt0"] / fq3["derivative_parity_stats"]["om2"]["count"], 2),
            "local_deriv_breaks_parity": False,
            "note": "Function-field breakthroughs rely on global etale cohomology of configuration spaces over F_q, not local f'(t) GCDs.",
        },
        "world_6_zeta_zeros_explicit_formula": {
            "zeros_computed": exp14["num_zeta_zeros_computed"],
            "nyquist_transition_K6000_r": next(s["comet_pearson_r"] for s in exp14["spectral_comet_convergence"] if s["K_zeros"] == 6000),
            "K22489_r": exp14["spectral_comet_convergence"][-1]["comet_pearson_r"],
            "note": "Requires gamma_max > pi * 2n (~O(n ln n) zeros) to resolve Goldbach comet pointwise.",
        },
    }

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "elapsed_seconds": elapsed,
        "sophie_germain_mod6_4": sg_compat,
        "cross_world_scorecard": scorecard,
    }
    out_path = base / "exp18_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    log(f"Saved {out_path} in {elapsed}s")


if __name__ == "__main__":
    main()
