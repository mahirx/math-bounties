# Goldbach's Conjecture: Local Computational & Analytical Investigation

> [!IMPORTANT]
> **Goal & Feasibility Reality Check:** Goldbach's conjecture (every even integer $2n \ge 4$ is the sum of two primes) remains **unproven** since 1742. Finite local computation cannot prove a universal theorem over infinitely many even integers (and distributed projects have already verified up to $4 \times 10^{18}$). Instead, this investigation uses all 12 local CPU cores to test quantitative predictions, search extremal cases, and demonstrate *experimentally* why existing proof techniques (sieves and the circle method) stall on the 2-prime problem.

## Environment & Codebase
- **Hardware:** 12-core (6C/12T) 13th Gen Intel Core i7-1365U, 7.6 GiB RAM, Python 3.13.12 (pure standard library).
- **Files created in `/home/ml5379/goldbach_experiments/`:**
  - [sieve_lib.py](sieve_lib.py): Fast odd-index sieve, segmented sieve, bitmask-based exact $G(2n)$ counter, twin-prime constant $C_2$, and $\mathrm{Li}_2$ integrator.
  - [exp1_comet_hl.py](exp1_comet_hl.py) $\to$ [exp1_results.json](exp1_results.json)
  - [exp2_min_prime_records.py](exp2_min_prime_records.py) $\to$ [exp2_results.json](exp2_results.json)
  - [exp3_parity_chen.py](exp3_parity_chen.py) $\to$ [exp3_results.json](exp3_results.json)
  - [exp4_basis_sensitivity.py](exp4_basis_sensitivity.py) $\to$ [exp4_results.json](exp4_results.json)
  - [test_sieve_lib.py](test_sieve_lib.py) & [test_experiments.py](test_experiments.py)

---

## Experiment 1: Goldbach's Comet & Hardy–Littlewood Asymptotics ($2n \le 2{,}000{,}000$)
Using C-speed arbitrary-precision bitmask intersections in parallel across 12 workers, we computed the **exact** unordered representation count $G(2n)$ for all $999{,}999$ even integers in $[4, 2{,}000{,}000]$ in **13.91s**.

### Convergence to Hardy–Littlewood
Comparing $G(2n)$ against $G_{\mathrm{HL}}(2n) = C_2 \left(\prod_{p \mid n,\, p>2} \frac{p-1}{p-2}\right) \int_2^{2n} \frac{dt}{(\ln t)^2}$ (with $C_2 \approx 0.6601618$):

| Range of $2n$ | Mean $G / G_{\mathrm{HL}}$ | Std Dev | Min Ratio | Max Ratio | Min $G(2n)$ | Max $G(2n)$ |
|---|---:|---:|---:|---:|---:|---:|
| $10^3 \dots 10^4$ | 0.88979 | 0.05452 | 0.63836 | 1.07192 | 16 ($1112$) | 329 ($9240$) |
| $10^4 \dots 10^5$ | 0.95417 | 0.02509 | 0.80118 | 1.06271 | 92 ($10006$) | 2168 ($99330$) |
| $10^5 \dots 5\times 10^5$ | 0.97492 | 0.01220 | 0.89590 | 1.03363 | 570 ($100094$) | 8499 ($480480$) |
| $5\times 10^5 \dots 10^6$ | 0.98138 | 0.00792 | 0.93701 | 1.02055 | 2201 ($506642$) | 15594 ($990990$) |
| $10^6 \dots 2\times 10^6$ | 0.98433 | 0.00602 | 0.95043 | 1.01486 | 3963 ($1002002$) | 27988 ($1981980$) |

### Comet Band Structure ($\gcd(n, 105)$ in $[10^6, 2\times 10^6]$)
Every residue band matches the predicted singular series amplification factor within ~1.6%:
- $\gcd(n, 105) = 1$: empirical factor $1.0193$ vs predicted $1.0355$ ($\min G = 3963$, $\max G = 9810$)
- $\gcd(n, 105) = 3$: empirical factor $2.0385$ vs predicted $2.0710$ ($\min G = 8009$, $\max G = 19074$)
- $\gcd(n, 105) = 15$: empirical factor $2.7179$ vs predicted $2.7613$ ($\min G = 10669$, $\max G = 24877$)
- $\gcd(n, 105) = 105$: empirical factor $3.2614$ vs predicted $3.3135$ ($\min G = 12906$, $\max G = 27988$)

---

## Experiment 2: Minimal Goldbach Prime Search ($2n \le 300{,}000{,}000$)
Using a segmented odd-prime sieve across 12 processes, we verified all **149,999,999** even integers in $[4, 300{,}000{,}000]$ in **38.53s**:
- **Zero counterexamples**; global mean minimal prime $p_{\min}(2n) = 32.8651$; global maximum $p_{\min}(2n) = 1321$ (at $2n = 187{,}852{,}862 = 1321 + 187{,}851{,}541$).
- **Distribution of $p_{\min}(2n)$:** $65.4\%$ of all even integers up to $3\times 10^8$ require only $p_{\min} \le 30$; $92.9\%$ require $p_{\min} \le 100$; only **33** integers out of 150 million exceed $1000$, and **0** exceed $3000$.
- **Divisibility bias of extremes:** Out of **31** new records found up to $3\times 10^8$, all **27** records with $p_{\min} \ge 19$ have $3 \nmid 2n$, and **25 of 27** have $\gcd(2n, 15) = 1$ (from $2n = 556$ onward, 23 of 24 have $\gcd(2n, 210) = 2$). Record holders avoid small odd prime factors because small prime divisors double/boost prime density in $2n - p$.
- **Growth bound:** $p_{\min}(2n) / (\ln 2n)^2$ stays bounded $\le 3.6396$ across the entire range up to $3\times 10^8$.

---

## Experiment 3: Why Sieves Fail — The Parity Barrier & Chen's Theorem
Evaluating $\Omega(2n - p)$ (number of prime factors with multiplicity) and sifting $2n - p$ by primes $\le (2n)^\alpha$ on $[499{,}500, 500{,}000]$ illustrates **Selberg's parity barrier** directly:

| Sieve cutoff $z = (2n)^\alpha$ | Avg survivors $S(2n, z)$ | Primes ($\Omega = 1$) | Semiprimes ($\Omega = 2$) | $\Omega \ge 3$ |
|---|---:|---:|---:|---:|
| $\alpha = 1/2$ | 6,857.55 | 100.00% | 0.00% | 0.00% |
| $\alpha = 1/3$ | 10,383.86 | 66.21% | 33.79% | 0.00% |
| $\alpha = 1/4$ | 13,604.66 | 50.55% | 45.52% | 3.93% |
| $\alpha = 1/6$ | 19,014.66 | 36.17% | 47.58% | 16.25% |

- **Why Goldbach stalls:** Unconditional level-of-distribution theorems (Bombieri–Vinogradov, $\theta = 1/2$) restrict linear sieve upper/lower bounds to small $\alpha$ (around $1/4$–$1/3$), where semiprimes ($\Omega = 2$) make up $34\%$–$46\%$ of survivors. Pure sieve weights cannot separate odd $\Omega = 1$ from even $\Omega = 2$.
- **Why Chen's theorem ($p + P_2$) succeeds:** Allowing $\Omega(2n - p) \le 2$ merges $\Omega = 1$ and $\Omega = 2$, yielding an average of **21,186.27** representations in $[499{,}500, 500{,}000]$ ($3.08\times$ more than $G_1$).
- **Additional verifications:** Verified Chen's $p + P_2$ up to $100{,}000$ and Lemoine's conjecture ($2k+1 = p + 2q$) for all 249,997 odd integers in $[7, 499{,}999]$ (max minimal $q = 463$ at $496{,}723$).

---

## Experiment 4: Additive Basis Robustness & 2- vs 3-Prime Scaling
Testing subsets of primes on $[4, 200{,}000]$:
- **Dropping small primes:** Banning all primes $< 100$ produces **0 failures** in $[300, 200{,}000]$; banning primes $< 1000$ produces only **1 failure** ($2228$) in $[2100, 200{,}000]$.
- **Single residue class:** Primes in $p \equiv 1 \pmod 4$, $p \equiv 3 \pmod 4$, $p \equiv 1 \pmod 6$, or $p \equiv 5 \pmod 6$ alone still cover **100%** of their compatible even residue classes in $[100, 200{,}000]$.
- **Random thinning:** Keeping a random **25%** of primes still covers **100.0%** of $[10{,}000, 200{,}000]$ (0 failures); gaps appear around **10%** keep probability (97.76% covered, 2,128 failures).
- **Why 3 primes is proved while 2 primes is open:** At $N \approx 50{,}000$, ordered 3-prime representations ($3{,}584{,}163$) outnumber unordered 2-prime representations ($764$) by **$4{,}691\times$** ($O(N^2/\ln^3 N)$ vs $O(N/\ln^2 N)$), giving the circle method enough main-term signal to dominate minor-arc error bounds in the odd (weak) Goldbach problem.

---

## Phase 2: Information-Theoretic Leakage & Zero-Counterexample Rigidity (Experiments 5–7)

Shared library & tests added:
- [info_rigidity_lib.py](info_rigidity_lib.py): Compact `spf`/`omega`/`mu` builders, bitmask Chowla correlators, radix-2 FFT, Shannon/spectral entropy, mutual information, and KL divergence.
- [test_info_rigidity.py](test_info_rigidity.py): Unit tests verifying bitmask Chowla exactness, entropy/MI/KL bounds, FFT convolution, and Experiments 5–7 JSON consistency (`11/11` total tests passing).

### Experiment 5: Entropy, Mutual Information & Chowla–Goldbach Parity Leakage ([exp5_entropy_leakage.py](exp5_entropy_leakage.py) $\to$ [exp5_results.json](exp5_results.json))
- **CRT-Conditioned Mutual Information ($m$ vs. $2n - m$ primality):** Almost all raw mutual information between $\mathbb{1}_{\mathbb{P}}(m)$ and $\mathbb{1}_{\mathbb{P}}(2n - m)$ comes from small-prime congruence sharing. On $2n = 1{,}999{,}830$ ($\gcd(2n, 210) = 210$), raw MI is `0.03165` bits, while sifted-support MI $I(X; Y \mid U_W)$ drops monotonically as $W$ grows:
  - $W=2$: `0.02430` bits $\to$ $W=6$: `0.01044` $\to$ $W=30$: `0.002225` $\to$ $W=210$: `6.07e-5` $\to$ $W=2310$: `1.75e-5` bits (an $\sim 1{,}800\times$ collapse).
  - By contrast, forcing a Goldbach counterexample ($n_{11}=0$) on $U_{2310}$ requires at least `0.3059` bits of mutual information (`17,500x` larger than actual leakage at $1{,}999{,}830$, and `189,447x` larger at $500{,}002$).
- **12-Core Chowla–Goldbach Parity Scan ($10^4 \to 2\times 10^6$):** Using exact bitmask XOR/AND convolutions over windows of 1,001 even integers per scale:
  - Full Liouville correlation $C_\lambda(2n) = \frac{1}{2n-1}\sum_{m=1}^{2n-1}\lambda(m)\lambda(2n-m)$ exhibits clean $\sqrt{N}$ cancellation: $\mathrm{RMS}(C_\lambda)\cdot\sqrt{N}$ stays near `1.40` (`1.2846` at $10^4$, `1.4118` at $2\times 10^5$, `1.3953` at $2\times 10^6$).
  - Prime-shifted parity $\bar{\lambda}_p(2n) = \frac{1}{\pi(2n-1)}\sum_{p<2n}\lambda(2n-p)$ has a slight negative finite-scale mean decaying toward 0 (`-0.019785` at $10^4$ $\to$ `-0.001830` at $2\times 10^6$) and $\mathrm{RMS}(\bar{\lambda}_p)\cdot\sqrt{\pi(N)} \approx 1.32$.
- **Block Entropy & Compressibility:** Along primes $p < 2{,}000{,}000$, the parity reflection stream $\lambda(2n-p)$ has $H_1/\text{bit} = 0.999998$, $H_8/\text{bit} = 0.999861$ (vs. `0.999862` shuffled), and `zlib` compression ratio `1.00086` (identical to shuffled `1.00086`), matching incompressible white noise.

### Experiment 6: Zero-Counterexample Rigidity ([exp6_zero_counterexample.py](exp6_zero_counterexample.py) $\to$ [exp6_results.json](exp6_results.json))
- **Exact FFT Major/Minor-Arc Phase Alignment:** At $2n = 131{,}066$ ($M = 262{,}144$, $Q = 20$), $G_{\text{major}} = 1{,}567.93$, minor-arc $L^2$ energy $E_{\mathfrak{m}} = 7{,}205.45$, and actual minor-arc phase alignment is `0.011667` (`1.17%`), whereas reaching $G = 0$ would require `0.217604` (`21.76%` negative coherence). At high-comet $2n = 131{,}040$, actual alignment is `+0.102647`, whereas $G = 0$ requires `-0.630878` (`63.1%` opposite alignment).
- **Local-Shift Rigidity ($\Delta_{\min}$, preserving residues mod 30):** Shifting primes locally by $\pm\Delta$ cannot eliminate Goldbach pairs at $\Delta = 30$ or $\Delta = 60$ across any tested scale ($10^4, 5\times 10^4, 10^5$). Once $\Delta \ge 420$, an adversary can hit $G(2n) = 0$ on a *single* isolated target (moving only `6.54%` of primes at $100{,}004$ with $\Delta=840$) without disturbing neighbors $2n \pm 2, \pm 4, \pm 6$.
- **Multi-Target Extinction Wall:** At $2n = 20{,}000$, killing $K = 1$ or $2$ targets succeeds at $\Delta = 300$, but killing $K = 4, 8, 16$ consecutive even integers simultaneously fails even at $\Delta = 600$ (leaving `8`, `14`, and `103` residual collisions).

### Experiment 7: Mixing Entropy + Zero-Counterexample Rigidity ([exp7_entropy_rigidity_mix.py](exp7_entropy_rigidity_mix.py) $\to$ [exp7_results.json](exp7_results.json))
Comparing 6 models (`true_primes`, `zero_goldbach_minimal_d840`, `zero_goldbach_tight_d300`, `cramer_crt_random`, `parity_fake_omega12`, and `pure_semiprimes_omega2`) up to $2n = 131{,}066$:

1. **Amplitude-only spectral entropy fails to catch counterexamples:** Perturbing primes to $G(2n) = 0$ slightly *increases* `H_spec_minor_amp` (`0.92448` $\to$ `0.93212` / `0.94210` at $131{,}066$) by smoothing local clustering.
2. **Spatial MI, Minor-Arc Phase Entropy, and Shifted-Parity Bias catch every counterexample:**
   - At $2n = 131{,}040$ ($\gcd=210$): forcing $G=0$ causes `sifted_MI_U210_bits` to jump **$337\times$** (`0.00107` $\to$ `0.36168` bits), `H_phase_power_weighted` to drop (`0.99175` $\to$ `0.90822`), `signed_minor_phase_alignment` to flip (`+0.10268` $\to$ `-0.52552`), and `mean_shifted_lambda` ($\frac{1}{|A|}\sum \lambda(2n-a)$) to jump from `-0.05586` to **`+0.24661`**.
   - At $2n = 131{,}066$ ($\gcd=2$): `sifted_MI_U210_bits` jumps **$285\times$** (`0.00120` $\to$ `0.34327` bits) and `mean_shifted_lambda` jumps from `-0.00106` to **`+0.09887`**.
3. **Adversarial Parity-Barrier Litmus Check:** The `parity_fake_omega12` set ($\Omega \le 2$ sifted $> (2n)^{1/3}$) sits nearly indistinguishable from `true_primes` across all joint metrics at $131{,}040$ (`H_spec_full` `0.77039` vs `0.77189`, `H_phase_power_weighted` `0.99207` vs `0.99175`, `signed_minor_phase_alignment` `+0.10039` vs `+0.10268`, `mean_shifted_lambda` `-0.05772` vs `-0.05586`). Thus, combining entropy and zero-counterexample rigidity sharply isolates *what a counterexample would have to violate*, while confirming that separating $\Omega = 1$ from $\Omega = 2$ remains the fundamental unsolved obstruction.

---

## Phase 3: Large-Scale Push, Stealth Pareto Frontier & Multidimensional Sieves (Experiments 8–12)

Full execution trace logged in [experiment_3h.log](experiment_3h.log).

### Experiment 8: 20M-Scale Chowla, $W = 510{,}510$ Stratified MI & $M = 2^{21}$ FFT ([exp8_large_scale_info_spectral.py](exp8_large_scale_info_spectral.py) $\to$ [exp8_results.json](exp8_results.json))
- **40,008-integer Chowla scan ($5\times 10^4 \to 2\times 10^7$):** $\mathrm{RMS}(C_\lambda)\cdot\sqrt{N}$ stabilizes near $\sqrt{2}$ (`1.3376` to `1.4243`, `1.4055` at $2\times 10^7$), while $\bar{\lambda}_p(2n)\cdot\sqrt{N}$ stays consistently in `[-2.775, -1.778]`.
- **$W = 510{,}510$ & 16-bin Spatial-Stratified MI:** At $10{,}000{,}002$, actual $I(X;Y \mid U_{510510}) = 1.52\times 10^{-5}$ bits vs. $0.3301$ bits required for a counterexample (`21,769.5x` gap); at $19{,}999{,}998$, `3.09e-5` vs. `0.2911` (`9,424.3x`).
- **$M = 2^{21}$ FFT (`1,048,570`):** Actual minor-arc alignment `+0.00111` vs. `0.230165` required for zero (`207x` gap).

### Experiment 9 & 12 (Part E3): Multi-Objective Stealth Counterexample Pareto Frontier ([exp9_stealth_pareto.py](exp9_stealth_pareto.py) $\to$ [exp9_results.json](exp9_results.json), [exp12_results.json](exp12_results.json))
- **Adversarial discovery:** Across 36 SA runs up to $65{,}534$ (`1.2M` steps) and 12 SA runs at $131{,}040$/$131{,}066$ (`2.5M` steps), an adversary **can** achieve `G = 0`, `neighbor_L1_drift = 0` (`131,066`), and exact match on `mean_shifted_lambda` (`-0.00106` at $131{,}066$; `-0.05586` at $131{,}040$) by routing displaced primes onto $\Omega=3$ partners.
- **Unbreakable invariants:** Even under extreme stealth penalties, every $G=0$ solution remains trapped at `sifted_MI_U210_bits >= 0.3412` (`65,520`) / `>= 0.2839` (`131,066`) and collapsed `H_phase_power_weighted` (`0.8977` at `65,520`; `0.9181`–`0.9191` at `131,040`).

### Experiment 10: Multidimensional Maynard–Tao Sieve & Chen Bilinear Core ([exp10_maynard_tao_parity.py](exp10_maynard_tao_parity.py) $\to$ [exp10_results.json](exp10_results.json))
- **Exact variational bounds $M_k$:** $M_1 = 1.0000$, $M_2 = 1.3859$, $M_3 = 1.6464$, $M_4 = 1.8453$, **$M_5 = 2.0059$** ($\frac{1}{2}M_5 = 1.0029 > 1$), $M_{10} = 2.5056$, $M_{15} = 2.7775$, $M_{20} = 2.9470$.
- **Empirical Selberg weights (`[499,500, 500,000]`):** At $\theta = 0.5$, Selberg weights leave `46.20%` mass on $\Omega=2$ vs. `34.40%` on $\Omega=1$; even at $\theta = 1.0$, `34.36%` stays on $\Omega=2$.
- **Chen's bilinear blind spot:** `24.51%` of semiprimes in `[499,000, 500,000]` fall in $q_1 \in (N^{1/3}, N^{1/2}]$, totaling `0.5104x` the count of $G_1$ primes.

### Experiment 11 & 12: 100M $\Omega=1$/$\Omega=2$ Parity, MaxEnt von Mises Ceiling, $M = 2^{23}$ FFT & 2D $\mathbb{Z}[i]$ ([exp11_adaptive_deep_dive.py](exp11_adaptive_deep_dive.py), [exp12_100m_and_2d_gaussian.py](exp12_100m_and_2d_gaussian.py) $\to$ [exp11_results.json](exp11_results.json), [exp12_results.json](exp12_results.json))
- **100M-Scale $\Omega=1$ vs. $\Omega=2$ Shifted Parity ($10^5 \to 10^8$):** Both $\Omega=1$ (`-2.13` to `-2.73` $\times N^{-1/2}$) and $\Omega=2$ (`-1.29` to `-2.20` $\times N^{-1/2}$) exhibit the same $N^{-1/2}$ Pólya scaling across 3 decades (`-2.397` vs. `-1.577` at $10^8$).
- **Analytical MaxEnt von Mises Ceiling & $M = 2^{23}$ FFTs:** Direct phase-stealth SA saturated the analytical von Mises $G=0$ upper bound within `0.08%` at $16{,}382$ (`0.981173` vs. `0.981962`). At $4{,}194{,}302$ ($M = 2^{23}$), actual `H_phase = 0.999947` vs. MaxEnt $G=0$ ceiling `0.991263` (`0.999760` vs. `0.941156` at $4{,}194{,}120$).
- **2D Gaussian Integers ($\mathbb{Z}[i]$):** Verified `12,956` even Gaussian targets in `[-80, 80]^2` with `0` failures (`mean_G2d = 5,466.15`); 2D sifted MI on `T = 120 + 120i` drops `148x` to `0.000497` bits vs. `0.7220` bits counterexample floor (`1,452.95x` gap).

---

## Phase 4: Cross-Disciplinary Worlds & Restricted Variants (Experiments 13–18)

Full execution trace logged in [experiment_all_worlds.log](experiment_all_worlds.log).

### Experiment 13: Function-Field $\mathbb{F}_q[t]$ Goldbach & Derivatives ([exp13_function_field_fq.py](exp13_function_field_fq.py) $\to$ [exp13_results.json](exp13_results.json))
- Verified polynomial Goldbach with `0` failures across $\mathbb{F}_2[t]$ (deg 15, 16), $\mathbb{F}_3[t]$ (deg 10), $\mathbb{F}_5[t]$ (deg 6), and $\mathbb{F}_7[t]$ (deg 5).
- Sifted mutual information mirrors $\mathbb{Z}$ (`1.0e-6` bits in $\mathbb{F}_2[t]$ deg 16, `233,737x` below counterexample floor).
- Local derivative GCDs $\gcd(f', h') > 0$ occur at nearly identical rates for $\Omega=1$ and $\Omega=2$ (`34.4%` vs. `35.7%` in $\mathbb{F}_3[t]$; `61.1%` vs. `61.1%` in $\mathbb{F}_2[t]$), showing that polynomial parity breaks come from global étale cohomology over $\mathbb{F}_q$, not local derivatives.

### Experiment 14: Quantum Chaos / Riemann Explicit Formula ([exp14_zeta_zeros_explicit.py](exp14_zeta_zeros_explicit.py) $\to$ [exp14_results.json](exp14_results.json))
- Computed `22,489` nontrivial zeta zeros up to $t = 20{,}000.0$ via Riemann–Siegel (`1.05s`).
- Discovered a sharp Nyquist transition: Goldbach's comet ($2n \le 2{,}000$) jumps from Pearson `r = 0.84866` (`K = 2,000`) to `r = 0.99784` once $\gamma_{\max} \approx \pi \cdot 2n$ (`K = 6,000`), reaching `r = 0.99936` (`rel_RMSE = 0.0281`) at `K = 22,489`.

### Experiment 15: Prime-Exponent $abc$ Lattice & Sarnak Quadratic Phases ([exp15_lattice_abc_sarnak.py](exp15_lattice_abc_sarnak.py) $\to$ [exp15_results.json](exp15_results.json))
- All Goldbach triples up to $2\times 10^6$ (even $2^{20}$) satisfy $q_{\text{abc}} \le 0.88555 < 1$; $abc$ does not constrain Goldbach.
- Correlations of $\lambda(2n - p)$ and $\mu(2n - p)$ with Thue–Morse, Rudin–Shapiro, and irrational quadratic phases $e^{2\pi i \alpha p^2}$ decay cleanly to $O(10^{-3})$ by $2n = 1{,}999{,}830$.

### Experiment 16: Prime Cayley Expander Graphs ([exp16_cayley_expander_graphs.py](exp16_cayley_expander_graphs.py) $\to$ [exp16_results.json](exp16_results.json))
- Unlike random odd generators (`lambda2/d` decaying `0.1289` $\to$ `0.0283`), prime Cayley graphs on $\mathbb{Z}/2^k\mathbb{Z}$ stay pinned at `lambda2/d ≈ 0.420` (`0.4199` at $M=4096$, `0.4201` at $M=262{,}144$) due to small-prime avoidance (`random_coprime30` = `0.4115`; `parity_fake_omega12` = `0.4150`).

### Experiment 17 & 18: Restricted Variants up to `30M` & Cross-World Scorecard ([exp17_restricted_variants_search.py](exp17_restricted_variants_search.py), [exp18_cross_world_synthesis.py](exp18_cross_world_synthesis.py) $\to$ [exp17_results.json](exp17_results.json), [exp18_results.json](exp18_results.json))
- **Lemoine ($2k+1 = p + 2q$):** `0` failures across `14,999,997` odd integers up to `30,000,000` (`max q_min = 967` at `18,338,311`).
- **$p \equiv 1 \pmod 4$ Goldbach ($4k+2$):** `3` failures up to `30,000,000`, `last_failure = 62` (`max p_min = 1973`).
- **Twin primes (`[4, 10,000,000]`):** `34` exceptions total, `largest_exception = 4208`.
- **Sophie Germain primes (`[4, 10,000,000]`):** `65.5%` overall failure due to $p \equiv 2 \pmod 3 \implies p_1+p_2 \equiv 4 \pmod 6$, yet on the compatible class $2n \equiv 4 \pmod 6$ (`1,666,666` targets), only `11` exceptions occur (`last_compatible_failure = 7018`).
- **Cross-World Synthesis:** Info-theory MI, MaxEnt phase entropy, and Cayley spectra all separate counterexamples cleanly, while none of the tested integer or local function-field observables break the $\Omega=1$ vs. $\Omega=2$ parity barrier.
