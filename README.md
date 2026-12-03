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
