# Math Bounties

Computational and analytical investigations into open problems and conjectures in mathematics.

## Sections

### 1. [Goldbach's Conjecture](goldbach/REPORT.md) & [Proof-Failure Barriers](goldbach/FAILURE_PROOFS_REPORT.md)
A 12-core pure-Python investigation (`exp1`–`exp31`) probing Goldbach's conjecture, its analytical obstructions, and multi-billion frontier limits:
- **Classic & Asymptotic Verification:** Hardy–Littlewood comet convergence up to $2 \times 10^6$, minimal prime records up to $3 \times 10^8$, Selberg's parity barrier, Chen's $p + P_2$, and prime-basis thinning ([`exp1`](goldbach/exp1_comet_hl.py)–[`exp4`](goldbach/exp4_basis_sensitivity.py)).
- **Information Theory & Zero-Counterexample Rigidity:** CRT-conditioned mutual information up to $W = 510{,}510$, Chowla–Goldbach parity scaling up to $10^8$, exact FFTs up to $M = 2^{23}$, Jaynes von Mises MaxEnt phase-entropy ceilings, and multi-objective SA stealth Pareto frontiers ([`exp5`](goldbach/exp5_entropy_leakage.py)–[`exp9`](goldbach/exp9_stealth_pareto.py), [`exp11`](goldbach/exp11_adaptive_deep_dive.py), [`exp12`](goldbach/exp12_100m_and_2d_gaussian.py)).
- **Multidimensional Sieves & Cross-World Lenses:** Maynard–Tao variational bounds $M_k$, Chen's bilinear blind spot, 2D Gaussian integers $\mathbb{Z}[i]$, function fields $\mathbb{F}_q[t]$, Riemann zeta zeros & Nyquist comet resolution, $abc$ lattice & Sarnak quadratic phases, Cayley expander spectra, and restricted variants (Lemoine, $1 \pmod 4$, Twin primes, Sophie Germain primes) up to $3 \times 10^7$ ([`exp10`](goldbach/exp10_maynard_tao_parity.py), [`exp12`](goldbach/exp12_100m_and_2d_gaussian.py)–[`exp18`](goldbach/exp18_cross_world_synthesis.py)).
- **Why Proof Approaches Fail & 79.5B Frontier (`exp19`–`exp31`, [FAILURE_PROOFS_REPORT.md](goldbach/FAILURE_PROOFS_REPORT.md)):** Constructive Selberg parity-twin measures ($w_+ = 1 + \lambda$) up to $10\text{M}$, Beurling generalized-prime Goldbach countermodels, Gowers $U^2/U^3$ uniformity checks, Vaughan Type-I/II minor-arc deficits, GRH Parseval $L^2$ conservation up to $M = 2^{23}$, Pólya–Carlson natural-boundary scans, Hankel/SOS spectral indefiniteness, Erdős–Kac/Möbius shift ambiguity, bit-level parity indistinguishability, sub-Nyquist zeta-zero short-interval averaging, $200\text{M}$-scale exact Comet windows, and a 4.5-hour 12-core segmented frontier verification of `39,749,999,999` even integers up to `79,500,000,000` (`max p_min = 2803`) ([`exp19`](goldbach/exp19_weak_arithmetic_models.py)–[`exp31`](goldbach/exp31_zero_pair_short_interval.py)).

#### Quick Verification
```bash
python3 -m unittest discover -s goldbach -t goldbach -v
```

### 2. [Birch and Swinnerton-Dyer Conjecture (Rank $\ge 2$)](bsd/REPORT.md)
A 5.06-hour (`18,200.85s`) 12-core pure-Python analytical & computational investigation (`exp1`–`exp7`) probing BSD for elliptic curves of rank $r \ge 2$:
- **Exact Elliptic Curve & Descent Engine:** Full Tate's algorithm, 50-digit AGM real period $\Omega_E$, Silverman canonical Néron–Tate height $\hat{h}(P)$ & regulator, Shanks–Mestre BSGS with twist disambiguation, rigorous tail-bounded $L^{(k)}(E, 1)/k!$, exact 2-isogeny descent, Cremona binary quartic 2-descent, and 3-isogeny ternary-cubic descent ([`bsd_lib`](bsd/bsd_lib.py), [`descent_lib`](bsd/descent_lib.py)).
- **Unconditional Curve-by-Curve Weak BSD & Large-Scale Census:** Combining exact 2-descent, independent generators, Kolyvagin + Gross–Zagier contrapositive, root-number parity, and certified tail-bounded $L^{(r)}(E, 1) \ne 0$, unconditionally proved Weak BSD ($r_{\mathrm{an}} = r_{\mathrm{alg}}$) on **`1,010`** rank-2 and **`27`** rank-3 curves, proved $r_{\mathrm{alg}} = 4$ on **`3`** rank-4 curves, and verified Strong BSD $|\text{Ш}_{\mathrm{an}}| = k^2$ across **`1,942`** rank $\ge 2$ curves with **`0`** discrepancies (`548,512,362` curves Nagao-screened, discovering **`243`** rank-3 and **`97`** rank-4 curves) ([`exp1`](bsd/exp1_rank_ge2_census.py), [`exp5`](bsd/exp5_long_5h_sweep.py)–[`exp7`](bsd/exp7_ultra_deep_5h.py)).
- **Proof Obstructions & Arithmetic Probes:** Verified 100% Heegner collapse across `54` Heegner fields on rank-2 curves, `0` 2-Selmer parity failures across `934` curves, `16` irreducible mod-$p$ Galois congruences ($p \in \{3, 5, 7\}$) linking rank $\ge 2$ to rank $\le 1$ across `4,260` curves, `17` rank-2 congruent curves with $|\text{Ш}_{\mathrm{an}}| = 4.0000...$ ($n \le 12{,}000$), critical-line Hardy $Z_E(t)$ zero repulsion, and GRH-conditional Mestre explicit bounds ([`exp2`](bsd/exp2_obstruction_heegner_and_parity.py)–[`exp4b`](bsd/exp4b_three_isogeny_rank_ge2.py)).

#### Quick Verification
```bash
python3 -m unittest discover -s bsd -t bsd -v
```
