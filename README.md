# Math Bounties

Computational and analytical investigations into open problems and conjectures in mathematics.

## Sections

### 1. [Goldbach's Conjecture](goldbach/REPORT.md)
A 12-core pure-Python investigation (`exp1`–`exp18`) probing Goldbach's conjecture and adjacent problems across multiple mathematical frameworks:
- **Classic & Asymptotic Verification:** Hardy–Littlewood comet convergence up to $2 \times 10^6$, minimal prime records up to $3 \times 10^8$, Selberg's parity barrier, Chen's $p + P_2$, and prime-basis thinning ([`exp1`](goldbach/exp1_comet_hl.py)–[`exp4`](goldbach/exp4_basis_sensitivity.py)).
- **Information Theory & Zero-Counterexample Rigidity:** CRT-conditioned mutual information up to $W = 510{,}510$, Chowla–Goldbach parity scaling up to $10^8$, exact FFTs up to $M = 2^{23}$, Jaynes von Mises MaxEnt phase-entropy ceilings, and multi-objective SA stealth Pareto frontiers ([`exp5`](goldbach/exp5_entropy_leakage.py)–[`exp9`](goldbach/exp9_stealth_pareto.py), [`exp11`](goldbach/exp11_adaptive_deep_dive.py), [`exp12`](goldbach/exp12_100m_and_2d_gaussian.py)).
- **Multidimensional Sieves & Cross-World Lenses:** Maynard–Tao variational bounds $M_k$, Chen's bilinear blind spot, 2D Gaussian integers $\mathbb{Z}[i]$, function fields $\mathbb{F}_q[t]$, Riemann zeta zeros & Nyquist comet resolution, $abc$ lattice & Sarnak quadratic phases, Cayley expander spectra, and restricted variants (Lemoine, $1 \pmod 4$, Twin primes, Sophie Germain primes) up to $3 \times 10^7$ ([`exp10`](goldbach/exp10_maynard_tao_parity.py), [`exp12`](goldbach/exp12_100m_and_2d_gaussian.py)–[`exp18`](goldbach/exp18_cross_world_synthesis.py)).

#### Quick Verification
```bash
python3 -m unittest discover -s goldbach -t goldbach -v
```
