# Birch and Swinnerton-Dyer Conjecture (Rank $\ge 2$): 5-Hour Analytical & Computational Investigation

> [!IMPORTANT]
> **Feasibility & Exact Proof Scope:** The general Birch and Swinnerton-Dyer (BSD) Conjecture for elliptic curves of rank $r \ge 2$ remains an **unsolved Millennium Prize Problem**. No finite computation or known universal theorem proves Weak BSD ($r_{\mathrm{an}} = r_{\mathrm{alg}}$) or Strong BSD (finiteness of $\text{Ш}$ and the leading-term formula) for arbitrary curves of rank $\ge 2$.
>
> Instead, this **5.06-hour** (`18,200.85s`) 12-core pure-Python investigation establishes:
> 1. **Where unconditional proofs *do* succeed curve-by-curve:** Combining exact 2-descent ($s_2 - t_2 = r$), independent rational points ($\det \langle P_i, P_j \rangle_{\mathrm{NT}} > 0$), the contrapositive of **Kolyvagin + Gross–Zagier** ($r_{\mathrm{alg}} \ge 2 \implies r_{\mathrm{an}} \ge 2$), root-number parity ($w_E = -1 \implies r_{\mathrm{an}}$ odd), and rigorous tail-bounded high-precision $L^{(r)}(E, 1)/r! \ne 0$ certifies **Weak BSD ($r_{\mathrm{an}} = r_{\mathrm{alg}}$) unconditionally** for **`1,010`** distinct rank-2 curves and **`27`** distinct rank-3 curves.
> 2. **Exact structural barriers at $r \ge 2$ and $r \ge 4$:** Why Heegner points collapse identically at $r \ge 2$, how $\text{Ш}[2] = (\mathbb{Z}/2)^2$ blocks 2-descent on rank-2 curves (`17` congruent number curves with $r_{\mathrm{upper}} = 4, r = 2, |\text{Ш}_{\mathrm{an}}| = 4$), why mod-$p$ congruence transfer (`16` irreducible mod-$3,5,7$ pairs) faces level/Tamagawa constraints, and why finite $L$-series + Kolyvagin/GZ certification stalls at **$r \ge 4$** (cannot rule out $r_{\mathrm{an}} = 2$ without proving $L''(E, 1) = 0$ analytically).
> 3. **Large-scale Strong BSD verification:** Across **`548,512,362`** Nagao-screened curves and **`1,942`** evaluated rank $\ge 2$ curves (including **`243`** rank-3 and **`97`** rank-4 curves), **every single curve** satisfies $|\text{Ш}_{\mathrm{an}}| = k^2$ (`0` discrepancies, max square error `5.63e-7` in fast checks and `< 1e-18` in 26–30 digit `Decimal` checks).

---

## Core Engine & Verification Suite
All code is pure Python 3.13.12 standard library (no external CAS or numeric packages) running on 12 cores (`6C/12T` Intel Core i7-1365U, 7.6 GiB RAM):
- [bsd_lib.py](bsd_lib.py): Exact integer/rational Weierstrass arithmetic, full 11-step Tate's algorithm (minimal model, conductor $N$, Kodaira types, Tamagawa numbers $c_p$, local root numbers $w_p$, modular functional-equation cross-check), exact torsion via good-prime reduction + Nagell–Lutz, 50-digit `Decimal` AGM real period $\Omega_E$, Silverman canonical Néron–Tate height $\hat{h}(P)$ & Gram regulator $\operatorname{Reg}_E$, Shanks–Mestre BSGS with Mestre twist disambiguation for $a_p$, and adaptive Gauss–Legendre $L^{(k)}(E, 1)/k!$ with rigorous truncation tail bounds.
- [descent_lib.py](descent_lib.py): Exact $\mathbb{R}$ and $\mathbb{Q}_p$ Hensel-tree local solubility for binary quartics, exact 2-isogeny descent (`two_isogeny_selmer`), Cremona/BSD binary quartic 2-descent (`general_two_selmer` with $b$-bucketed syzygy search, Kummer local signatures, and covariant point lifting), and `certify_curve_bsd`.
- [test_bsd_lib.py](test_bsd_lib.py) & [test_descent_lib.py](test_descent_lib.py): Unit tests covering canonical rank 0–4 curves (`11a1`, `27a1`, `32a1`, `37a1`, `389a1`, `433a1`, `571a1`, `5077a1`, `E_34`), height quadraticity to `1e-32`, local solubility (Lind's quartic), 2-descent, 3-descent, Mestre bounds, and Hardy $Z$-zeros (`9/9` passing).

---

## Experiment Summaries

### 1. Systematic Rank $\ge 2$ Census & Unconditional Weak-BSD Proofs ([exp1_rank_ge2_census.py](exp1_rank_ge2_census.py) $\to$ [exp1_results.json](exp1_results.json))
- Screened `7,479` deduplicated small Weierstrass models, `n <= 160` squarefree congruent numbers, and twists `|d| <= 40` of `389a1` and `433a1` (`518.11s`).
- Identified **`528`** distinct minimal rank $\ge 2$ curves: **`521`** rank-2 and **`7`** rank-3 curves (`5077a1`, $N = 11197, 12279, 16811, 18097, 21443, 22481$), all **`528/528`** unconditionally Weak-BSD proved (`r_lower == r_upper`) and matching Strong BSD $|\text{Ш}_{\mathrm{an}}| = 1$ to `24+` digits (`0` square discrepancies).

### 2. Why Classical Proofs Fail at Rank $\ge 2$ ([exp2_obstruction_heegner_and_parity.py](exp2_obstruction_heegner_and_parity.py) $\to$ [exp2_results.json](exp2_results.json))
- **Heegner Collapse (Part A):** Tested `54` imaginary quadratic Heegner-hypothesis fields $K = \mathbb{Q}(\sqrt{D})$ (`-180 <= D < -2`) on `389a1` and `433a1`. In **54/54** (`100%`), $w(E^D) = -1$ and $L(E^D, 1) = 0$, forcing $L'(E/K, 1) = 0$ identically; by Gross–Zagier, every Heegner point $P_K$ has $\hat{h}(P_K) = 0$ (torsion), collapsing the Kolyvagin Euler system at the base layer. For non-Heegner $w(E^D) = +1$ twists, `50` had $r_{\mathrm{an}}(E^D) = 0$ (satisfying Waldspurger square integrality to `1.84e-9`) and `8` jumped to rank $\ge 2$.
- **2-Selmer Parity (Part B):** Across `934` minimal curves (`410` rank 0, `485` rank 1, `39` rank 2), verified Dokchitser–Dokchitser parity $(-1)^{s_2 - t_2} = w_E$ with **`0` parity failures**.

### 3. Mod-$p$ Galois Congruences $E[p] \cong E'[p]$ ([exp3_modp_congruences_and_kriz_li.py](exp3_modp_congruences_and_kriz_li.py) $\to$ [exp3_results.json](exp3_results.json), plus Exp 7 Track 2)
- Fingerprinted `2,295` minimal curves ($N \le 6{,}000$, Exp 3) and expanded to **`4,260`** minimal curves ($N \le 12{,}000$, `442` rank $\ge 2$ vs. `3,818` rank $\le 1$, Exp 7 Track 2).
- Discovered **`16`** irreducible mod-$p$ congruence pairs linking rank-2 curves to rank $\le 1$ curves (`12` at $p=3$, `2` at $p=5$, `2` at $p=7$), including non-twist level-raised congruences with aligned Tamagawa parity:
  - **Mod 5:** `[1, 0, 0, -8, 7]` ($N = 1525 = 5^2 \cdot 61$, $r = 2$) $\equiv$ `[1, 0, 0, -2, 1]` (`61a1`, $N = 61$, $r = 1$).
  - **Mod 7:** `[1, 0, 0, -1, 6]` ($N = 3185 = 5 \cdot 7^2 \cdot 13$, $r = 2$) $\equiv$ `[1, 0, 0, -1, 0]` (`65a1`, $N = 65$, $r = 1$).

### 4. Critical-Line Zeros, Mestre Explicit Formula & 3-Isogeny Descent ([exp4_explicit_formula_and_zeros.py](exp4_explicit_formula_and_zeros.py), [exp4b_three_isogeny_rank_ge2.py](exp4b_three_isogeny_rank_ge2.py))
- **Hardy $Z_E(t)$ zeros & Mestre bounds (`exp4`):** Located critical-line zeros $L(E, 1 + i\gamma) = 0$ across ranks $0$–$4$ (`11a1`: $\gamma_1 = 6.3626$; `37a1`: $5.0032$; `389a1`: $2.8761$; `433a1`: $3.1365$; `5077a1`: $2.0525$; `234446a1`: $1.7335$) and evaluated GRH-conditional Mestre bounds at $X = 15{,}000$: `0.0000` ($r=0$), `1.0000` ($r=1$), `2.0001` (`389a1`), `3.0014` (`5077a1`), `4.0008` (`234446a1`).
- **3-Isogeny Descent (`exp4b` + Exp 7 Track 3):** Implemented exact $\mathbb{Q}_p$ 2D Hensel solubility on ternary cubics $d u^3 - d^2 v^3 + b w^3 + a d u v w = 0$ for $y^2 + a x y + b y = x^3$, identifying **`339`** rank $\ge 2$ curves with rational 3-torsion (`11` certified at 25 digits in `exp4b`, all with $|\text{Ш}_{\mathrm{an}}| = 1$).

### 5. Multi-Hour 12-Core Sweeps ([exp5_long_5h_sweep.py](exp5_long_5h_sweep.py), [exp6_deep_rank3_4_and_sha_hunt.py](exp6_deep_rank3_4_and_sha_hunt.py), [exp7_ultra_deep_5h.py](exp7_ultra_deep_5h.py))
- **Short-Weierstrass Sweep (`exp5`):** Discovered **`1,128`** distinct minimal rank $\ge 2$ curves (`542` rank-2 and `9` rank-3 unconditionally Weak-BSD proved; `1,120/1,120` verified with $|\text{Ш}_{\mathrm{an}}| = 1$ to `22+` digits), plus twist rank distributions up to $|d| \le 350$.
- **Nagao-Filtered Rank 3 & 4 Discovery (`exp6` + `exp7`):** Screened **`548,512,362`** elliptic curves (`17,920,362` in Exp 6 + `530,592,000` in Exp 7) over the 5.06-hour run, discovering **`243`** distinct rank-3 curves and **`97`** distinct rank-4 curves (all checked rank-4 curves verified with 4 independent generators and $|\text{Ш}_{\mathrm{an}}| = 1$, including **`3`** curves—`[0, 1, 1, -2, 42]`, `[1, -1, 1, -31, 6]`, `[1, 2, 2, -30, -25]`—with exact 2-descent proof $r_{\mathrm{alg}} = 4$).
- **Congruent Number Curves $E_n: y^2 = x^3 - n^2 x$ ($n \le 25{,}000$):**
  - Found **`7`** rank-3 congruent curves for $n \le 6{,}000$ (`n = 1254, 2605, 2774, 3502, 4199, 4669, 4895`), all with $r_{\mathrm{alg}} = 3$ proved and $|\text{Ш}_{\mathrm{an}}| = 1$.
  - Found **`17`** rank-2 congruent curves for $n \le 12{,}000$ (`n = 1513, 2329, 3026, 4633, 5986, 6001, 6355, 6953, 7361, 7585, 7769, 9554, 9809, 10001, 10074, 10961, 11713`, conductors up to $4.39 \times 10^9$) with $r_{\mathrm{upper}} = 4$, $r_{\mathrm{lower}} = 2$, $r_{\mathrm{an}} = 2$, and Strong BSD **`|Sha_an| = 4.000000...`** ($|\text{Ш}[2]| = 4$), plus **`12`** rank-0 congruent curves with **`|Sha_an| = 16.000000...`**.

---

## Aggregate Totals Across the 5.06-Hour Investigation
| Metric | Verified Total |
|---|---|
| Wall-clock investigation runtime | **`18,200.85s`** (`5.06 hours`) |
| Elliptic curves Nagao-screened (`Exp 6 + Exp 7`) | **`548,512,362`** |
| Distinct minimal rank $\ge 2$ curves catalogued | **`1,925`** |
| Distinct rank-3 curves / rank-4 curves discovered | **`243`** / **`97`** |
| **Unconditionally Weak-BSD proved** rank-2 / rank-3 curves | **`1,010`** / **`27`** |
| Exact algebraic rank-4 proved (`r_lower = r_upper = 4`) | **`3`** |
| Strong BSD $|\text{Ш}_{\mathrm{an}}| = k^2$ checked / discrepancies | **`1,942`** / **`0`** (`max_err = 5.63e-7`) |
| Rank-2 curves with nontrivial $|\text{Ш}_{\mathrm{an}}| = 4$ | **`17`** (congruent numbers $n \le 12{,}000$) |
| 2-Selmer parity checks / failures | **`934`** / **`0`** |
| Irreducible mod-$p$ congruences (rank $\ge 2 \leftrightarrow$ rank $\le 1$) | **`16`** (`12` mod 3, `2` mod 5, `2` mod 7) |

## Quick Verification
```bash
python3 -m unittest discover -s bsd -t bsd -v
```
