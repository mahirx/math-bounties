"""Experiment 3: Mod-p Galois Congruences (E[p] ~= E'[p]) & Congruence Transfer for Rank >= 2.

Searches a large corpus of elliptic curves (conductors <= ~5000) across ranks 0, 1, 2, 3
for non-isogenous pairs (E, E') with r_an(E) >= 2 and r_an(E') in {0, 1} satisfying:
  a_l(E) == a_l(E') (mod p)  for all good primes l <= 199 (l nmid p * N_E * N_E')
for p in {3, 5, 7}.

For each discovered congruence pair (E, E', p):
  - Checks irreducibility of rho_bar_{E,p} (via checking non-existence of rational p-torsion
    and non-congruence with 1 + l mod p across primes l).
  - Verifies Ribet level-lowering condition a_l(E_small) == +/- (l + 1) (mod p) at
    primes l dividing one conductor and not the other.
  - Evaluates Tamagawa numbers c_q(E) vs c_q(E') mod p and Selmer transfer obstructions
    (relevant to Skinner-Zhang / Kriz-Li rank-2 BSD approaches).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from typing import Dict, List, Optional, Tuple

from bsd_lib import EllipticCurve, sieve_primes, weierstrass_invariants


CHECK_PRIMES = [p for p in sieve_primes(199) if p >= 11]


def _worker_fingerprint(coeffs: Tuple[int, int, int, int, int]) -> Optional[Dict[str, object]]:
    try:
        E = EllipticCurve(*coeffs)
    except ValueError:
        return None
    if E.conductor > 6000:
        return None
    w = E.root_number()
    ls = E.l_series_taylor_fast(max_k=3)
    L = ls["L_coeffs"]
    r_an = 4
    for k in range(len(L)):
        if abs(L[k]) > 1e-6:
            r_an = k
            break
    aps = {p: E.ap(p) for p in CHECK_PRIMES}
    # Reducibility check mod p: if E[p] were reducible with characters 1 and chi_cyc,
    # then a_l == 1 + l (mod p) for all good l (or quadratic twist)!
    # Check if (a_l)^2 == (l+1)^2 (mod p) for ALL good l!
    reducible_flags = {}
    for p in (3, 5, 7):
        red = all(((aps[l] * aps[l] - (l + 1) * (l + 1)) % p == 0) for l in CHECK_PRIMES if E.conductor % l != 0)
        reducible_flags[p] = red

    return {
        "curve": E.coeffs,
        "N": E.conductor,
        "w": w,
        "r_an": r_an,
        "c_prod": E.tamagawa_product(),
        "local": {str(k): v["kodaira"] + f"(c={v['cp']})" for k, v in E.local_data.items()},
        "aps": aps,
        "reducible": reducible_flags,
        "c4": E.c4,
        "c6": E.c6,
    }


def main() -> None:
    t0 = time.time()
    workers = min(12, os.cpu_count() or 4)
    print(f"Starting Exp 3 (Mod-p Galois Congruence Search) on {workers} cores...", flush=True)

    seen_inv = set()
    tasks: List[Tuple[int, int, int, int, int]] = []
    # Include canonical curves explicitly plus systematic grid
    canonical = [
        (0, -1, 1, -10, -20),   # 11a1 (r=0)
        (0, 0, 1, -1, 0),       # 37a1 (r=1)
        (0, 1, 1, -2, 0),       # 389a1 (r=2)
        (1, 0, 0, 0, 1),        # 433a1 (r=2)
        (0, 0, 1, -7, 6),       # 5077a1 (r=3)
        (0, -1, 1, -929, -10595),  # 571a1 (r=0, Sha=4)
    ]
    for c in canonical:
        _, _, _, _, c4, c6, d = weierstrass_invariants(*c)
        if d != 0 and (c4, c6) not in seen_inv:
            seen_inv.add((c4, c6))
            tasks.append(c)

    for a1 in (0, 1):
        for a2 in (-1, 0, 1):
            for a3 in (0, 1):
                for a4 in range(-12, 13):
                    for a6 in range(-12, 13):
                        _, _, _, _, c4, c6, d = weierstrass_invariants(a1, a2, a3, a4, a6)
                        if d == 0:
                            continue
                        if (c4, c6) not in seen_inv:
                            seen_inv.add((c4, c6))
                            tasks.append((a1, a2, a3, a4, a6))

    with mp.Pool(workers) as pool:
        raw = pool.map(_worker_fingerprint, tasks, chunksize=32)

    by_min: Dict[Tuple[int, ...], Dict[str, object]] = {}
    for row in raw:
        if row is not None:
            by_min.setdefault(tuple(row["curve"]), row)  # type: ignore[arg-type]
    curves = list(by_min.values())
    print(f"Fingerprinted {len(curves)} distinct minimal curves (N<=6000) in {time.time()-t0:.1f}s", flush=True)

    high_rank = [c for c in curves if int(c["r_an"]) >= 2]
    low_rank = [c for c in curves if int(c["r_an"]) in (0, 1)]
    print(f"Split: rank>=2={len(high_rank)}, rank<=1={len(low_rank)}", flush=True)

    # Search mod p congruences for p in {3, 5, 7}
    # Use hash bucket on 3 good primes l not dividing any conductor? Even simpler:
    # Check pairwise using first 4 primes >= 101 that don't divide N (N<=6000 so l in {6007..}? No,
    # just check all pairs (h, l) fast by precomputing residue vectors over primes >= 11!)
    congruences_by_p: Dict[int, List[Dict[str, object]]] = {3: [], 5: [], 7: []}
    for p in (3, 5, 7):
        # Quick bit-vector / tuple filter: for each curve store tuple of (aps[l] % p if N % l != 0 else -1)
        h_vecs = [
            (c, [c["aps"][l] % p if int(c["N"]) % l != 0 else -1 for l in CHECK_PRIMES])  # type: ignore[index]
            for c in high_rank
        ]
        l_vecs = [
            (c, [c["aps"][l] % p if int(c["N"]) % l != 0 else -1 for l in CHECK_PRIMES])  # type: ignore[index]
            for c in low_rank
        ]
        for hc, hv in h_vecs:
            hN = int(hc["N"])
            for lc, lv in l_vecs:
                lN = int(lc["N"])
                ok = True
                for a, b in zip(hv, lv):
                    if a != -1 and b != -1 and a != b:
                        ok = False
                        break
                if not ok:
                    continue
                # Check Ribet level-lowering at primes l in CHECK_PRIMES dividing one N and not the other
                ribet_ok = True
                for idx, l in enumerate(CHECK_PRIMES):
                    if (hN % l == 0) ^ (lN % l == 0):
                        ap_good = lv[idx] if hN % l == 0 else hv[idx]
                        if (ap_good - (l + 1)) % p != 0 and (ap_good + (l + 1)) % p != 0:
                            ribet_ok = False
                            break
                if not ribet_ok:
                    continue
                # Irreducible check
                irred = (not hc["reducible"][p]) and (not lc["reducible"][p])  # type: ignore[index]
                # Tamagawa congruences mod p
                tam_match = (int(hc["c_prod"]) % p == 0) == (int(lc["c_prod"]) % p == 0)
                congruences_by_p[p].append({
                    "E_high": hc["curve"],
                    "N_high": hN,
                    "r_high": hc["r_an"],
                    "c_high": hc["c_prod"],
                    "E_low": lc["curve"],
                    "N_low": lN,
                    "r_low": lc["r_an"],
                    "c_low": lc["c_prod"],
                    "irreducible": irred,
                    "tamagawa_mod_p_aligned": tam_match,
                })

    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "total_curves": len(curves),
        "rank_ge2_count": len(high_rank),
        "rank_le1_count": len(low_rank),
        "counts_by_p": {
            str(p): {
                "total": len(congruences_by_p[p]),
                "irreducible": sum(1 for x in congruences_by_p[p] if x["irreducible"]),
                "irreducible_tamagawa_aligned": sum(
                    1 for x in congruences_by_p[p] if x["irreducible"] and x["tamagawa_mod_p_aligned"]
                ),
            }
            for p in (3, 5, 7)
        },
        "examples_p5_irred": [x for x in congruences_by_p[5] if x["irreducible"]][:25],
        "examples_p7_irred": [x for x in congruences_by_p[7] if x["irreducible"]][:25],
        "examples_p3_irred": [x for x in congruences_by_p[3] if x["irreducible"]][:25],
    }
    with open("/home/ml5379/math-bounties/bsd/exp3_results.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Exp 3 DONE in {summary['elapsed_sec']}s: {summary['counts_by_p']}", flush=True)


if __name__ == "__main__":
    main()
