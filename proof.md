# Certified Causal-Identifiability, Cavity-Factorization, and Kinetic-Confounder Proofs for `PC-2253`

**Problem:** [PC-2253 (`PC-002253`)](https://openrsi.foundation/openrsi-physics/#commons/p/PC-2253) — *Causal link between configurational entropy reduction and dynamical slowdown in supercooled liquids: Does the shrinking number of distinct disordered arrangements cause part of the slowdown of cooling glass-forming liquids, rather than local energy barriers?*

**Status:** **Partial result.** Whether configurational entropy reduction ($s_c \downarrow$) causally accounts for a nonzero fraction ($\lambda > 0$) of the super-Arrhenius slowdown of real finite-dimensional supercooled liquids remains strictly **open** (see Berthier, Ozawa, and Scalliet, `arXiv:1902.07679v2`, Sec. VI; Ozawa et al., `arXiv:1905.08179v2`, pp. 9–10; Biroli and Bouchaud, `arXiv:2208.05866v1`, Secs. 3–4; and Pica Ciamarra, *Appl. Phys. Lett.* **129**, 160502 (2026), `arXiv:2610.36071v1`, Secs. II–IV). No single existing equilibrium or single-intervention test isolates $\lambda > 0$ uniquely without auxiliary dynamical assumptions.

All symbolic identities below are proved exactly in `SymPy 1.14.0`, numerical enclosures are certified using 80-dps `python-flint 0.9.0` Arb balls, and every quantitative result is independently cross-checked by a zero-dependency ISO C++17 executable (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`) in `scripts/crosscheck.cpp`.

---

## Theorem 1 — Causal Non-Identifiability on 1D Cooling Paths, Roskilde-Isomorph Blindness, and Swap Intervention Bounds

**Script:** `scripts/prove_theorem_1.py` | **Output:** `data/results_t1.json`

### Statement and Proof

Let $T > 0$ be temperature, $s_c(T) > 0$ the equilibrium configurational entropy density, $E_{\mathrm{loc}}(T, \mathcal{R}) \ge 0$ a local energy-barrier scale depending on dynamical rules $\mathcal{R}$, and let the cooperative/entropic barrier term be

$$F(s_c, T) \equiv \Delta(\mathcal{R}) \left(\frac{\Upsilon(T)}{T s_c(T)}\right)^{\alpha}, \qquad \Delta(\mathcal{R}), \Upsilon(T), \alpha > 0.$$

Consider the hybrid structural equation

$$B_{\mathrm{eff}}(T, \mathcal{R}) = E_{\mathrm{loc}}(T, \mathcal{R}) + \lambda F(s_c(T), T), \qquad \tau_\alpha(T, \mathcal{R}) = \tau_0 \exp\!\left(\frac{B_{\mathrm{eff}}(T, \mathcal{R})}{T}\right), \qquad \lambda \in [0, 1],$$

which nests the thermodynamic/RFOT pathway ($\lambda > 0$) and the purely local spectator-entropy pathway ($\lambda = 0$).

**(a) Observational equivalence along any 1D cooling path.** For any observed smooth barrier $B_{\mathrm{obs}}(T)$ and any $\lambda \in [0, 1]$, defining

$$E_{\mathrm{loc}}^{(\lambda)}(T) \equiv B_{\mathrm{obs}}(T) - \lambda F(s_c(T), T)$$

reproduces $B_{\mathrm{eff}}(T) \equiv B_{\mathrm{obs}}(T)$ identically (`symbolic_reconstruction_error = 0`, `sensitivity_dB_dlambda_fixed_obs = 0`). The Jacobian of the observable map $(\ln(\tau_\alpha/\tau_0), s_c)$ with respect to $(\lambda, E_{\mathrm{loc}})$ is

$$J_{\mathrm{obs}} = \begin{pmatrix} F/T & 1/T \\ 0 & 0 \end{pmatrix}, \qquad \det J_{\mathrm{obs}} = 0, \qquad J_{\mathrm{obs}} \begin{pmatrix} 1 \\ -F \end{pmatrix} = \begin{pmatrix} 0 \\ 0 \end{pmatrix}.$$

At the benchmark state $(T, s_c, \Upsilon, \Delta, \alpha, B_{\mathrm{obs}}) = (0.42, 0.35, 1.80, 1.25, 0.55, 12.40)$, we obtain $F = 4.95775837334163897806375$, and every $\lambda \in \{0, 0.25, 0.5, 0.75, 1\}$ reproduces $B_{\mathrm{obs}}$ to Arb ball error $< 2 \times 10^{-79}$ (entropic share spanning $0\%$ to $39.98\%$).

**(b) Two-control $(T, \rho)$ Cramer recovery and Roskilde-isomorph blindness.** Suppose $(T, \rho)$ vary independently and write $\tilde{B} = B_{\mathrm{eff}}/T = \tilde{E}_{\mathrm{loc}}(T, \rho) + h(s_c(T, \rho))$. By the chain rule and Cramer's rule, the causal derivative $h'(s_c) = (\partial \tilde{B}/\partial s_c)|_{\tilde{E}_{\mathrm{loc}}}$ is uniquely recovered by

$$h'(s_c) = \frac{\det \frac{\partial(\tilde{B}, \tilde{E}_{\mathrm{loc}})}{\partial(T, \rho)}}{\det \frac{\partial(s_c, \tilde{E}_{\mathrm{loc}})}{\partial(T, \rho)}}$$

if and only if $\det J(T, \rho) \equiv \det \frac{\partial(s_c, \tilde{E}_{\mathrm{loc}})}{\partial(T, \rho)} \neq 0$. Along any Roskilde simple-liquid isomorph where both $s_c = f(\Gamma)$ and $\tilde{E}_{\mathrm{loc}} = g(\Gamma)$ depend only on $\Gamma = \rho^\gamma / T$ ($\gamma > 0$), SymPy confirms $\det J_{\mathrm{iso}} \equiv 0$ identically (80-dps Arb check: $|\det J_{\mathrm{iso}}| \le 2.28 \times 10^{-78}$). Thus isomorph-invariant liquids cannot causally separate $s_c$ from $\tilde{E}_{\mathrm{loc}}$ via $(T, \rho)$ variation alone. Adding a non-isomorphic perturbation $\tilde{E}_{\mathrm{loc}} = g(\Gamma) + \epsilon \rho^2$ yields the exact nonzero determinant

$$\det J_{\mathrm{noniso}} = -2 \epsilon \rho \frac{\Gamma}{T} f'(\Gamma)$$

(`det_J_nonisomorph_match_error = 0`). At $(c_1, \gamma, \rho, T, \epsilon, a_1) = (0.18, 4.0, 1.20, 0.50, 0.05, 0.30)$, Arb certifies $\det J_{\mathrm{noniso}} = 0.179159040000000000000000$ (error $\le 2.48 \times 10^{-78}$) and exact Cramer recovery of $h'(0.35) = 2.23948010042419421967834$ (error $\le 2.86 \times 10^{-76}$).

**(c) Entropy-preserving kinetic intervention (swap MC).** Under an intervention $\mathrm{do}(\mathcal{R}_1 \to \mathcal{R}_2)$ preserving the Boltzmann distribution (hence $s_c$ and $\ell_{\mathrm{PTS}}$),

$$\Delta B_{\mathrm{eff}} = \big(E_{\mathrm{loc}}(\mathcal{R}_1) - E_{\mathrm{loc}}(\mathcal{R}_2)\big) + \big(E_{\mathrm{coll}}(\mathcal{R}_1) - E_{\mathrm{coll}}(\mathcal{R}_2)\big).$$

If $E_{\mathrm{coll}}$ is strictly rule-independent ($E_{\mathrm{coll}}(\mathcal{R}_1) = E_{\mathrm{coll}}(\mathcal{R}_2) = E_{\mathrm{coll}}$) and $E_{\mathrm{loc}}(\mathcal{R}_2) \ge 0$, then $E_{\mathrm{coll}}/B_{\mathrm{eff}}(\mathcal{R}_1) \le \ln(\tau_\alpha^+/\tau_0)/\ln(\tau_\alpha^-/\tau_0)$. Inserting the values reported in Wyart and Cates (`arXiv:1705.06588v3`, p. 2: $\tau_\alpha^-/\tau_0 \simeq 10^{15}$, $\tau_\alpha^+/\tau_0 \simeq 10^2\text{–}10^3$) yields the exact fraction ceiling

$$\frac{E_{\mathrm{coll}}}{B_{\mathrm{eff}}(\mathcal{R}_1)} \in \left[\frac{2}{15}, \frac{3}{15}\right] = [0.133333333333333333333333,\, 0.200000000000000000000000]$$

(Arb error $\le 2.16 \times 10^{-81}$). Conversely, under crumbling metastability (`arXiv:1805.12378v2`) where $E_{\mathrm{coll}}(\mathcal{R}_2) = 0$ above $T_{\mathrm{swap}}^\star$, single-temperature swap acceleration leaves $\lambda \in [0, 1]$ completely unconstrained.

---

## Theorem 2 — Exact Two-Channel Cavity CTMC Factorization and Mismatch Dichotomy

**Script:** `scripts/prove_theorem_2.py` | **Output:** `data/results_t2.json`

### Statement and Proof

Consider a reversible $(K+2)$-state continuous-time Markov chain modeling a Bouchaud–Biroli (`cond-mat/0406317v1`) cavity of volume $R^d$ with three independently tunable knobs: $K = e^{s_c R^d} \ge 1$ unmatched disordered states $\{1, \dots, K\}$ (energy $0$), one boundary-matched state $0$ (energy $-\Upsilon R^\theta$), and an activated saddle hub $S$ (energy $E_{\mathrm{loc}} \ge 0$). Set $a \equiv e^{-\beta E_{\mathrm{loc}}}$ and $u \equiv e^{-\beta \Upsilon R^\theta}$, with transition rates

$$W_{0 \to S} = k_0 a u, \qquad W_{k \to S} = k_0 a, \qquad W_{S \to 0} = W_{S \to k} = k_0 \quad (k = 1, \dots, K).$$

**(a) Detailed balance and full closed-form spectrum.** The unique stationary distribution is $\pi_0 = 1/Z$, $\pi_k = u/Z$, $\pi_S = a u / Z$ with $Z = 1 + K u + a u$, satisfying exact detailed balance (`detailed_balance_0S = 0`, `detailed_balance_kS = 0`, `normalization_residual = 0`). By $S_K$ permutation symmetry over $\{1, \dots, K\}$:

- The $(K-1)$-dimensional antisymmetric liquid subspace ($\sum_{k=1}^K v_k = 0$, $v_0 = v_S = 0$) carries the exact $(K-1)$-fold degenerate eigenvalue $\lambda_{\mathrm{deg}} = k_0 a = k_0 e^{-\beta E_{\mathrm{loc}}}$, strictly independent of $s_c$ and $\Upsilon$.
- The symmetric $(0, S, L)$ sector ($L$ aggregating $\{1,\dots,K\}$) reduces to a $3 \times 3$ generator whose scaled negative $-Q_{\mathrm{red}}/k_0$ has characteristic polynomial

$$\mu\big(\mu^2 - (K + 1 + a + a u)\mu + a(1 + K u + a u)\big) = 0$$

(`charpoly_diff = 0`).

**(b) Exact mean first-passage time (MFPT).** Solving $Q_{\mathrm{sub}}(\tau_0, \tau_S)^\top = (-1, -1)^\top$ with absorbing set $L$ yields the exact closed forms

$$k_0 \tau_0(R) = e^{\beta(E_{\mathrm{loc}} + \Upsilon R^\theta)} \frac{K + 1}{K} + \frac{1}{K}, \qquad k_0 \tau_S(R) = \frac{e^{\beta(E_{\mathrm{loc}} + \Upsilon R^\theta)}}{K} + \frac{1}{K}$$

(`mfpt_tau0_closed_diff = 0`, `mfpt_tauS_closed_diff = 0`, `mfpt_tau0_exp_diff = 0`; Arb residuals `0.0`). In the initial hand derivation, a spurious $1/(Ka)$ term was present and was caught independently by both SymPy and the 200,000-trajectory Gillespie KMC in `scripts/crosscheck.cpp` (documented in `log.md`).

**(c) Exact pure-entropy vs. mismatch dichotomy.**

1. **Zero mismatch ($\Upsilon = 0 \implies u = 1$):** For every fixed cavity size $R$ and every $K \ge 1$, $E_{\mathrm{loc}} \ge 0$,

$$k_0 \tau_0(\Upsilon = 0) = e^{\beta E_{\mathrm{loc}}} \frac{K + 1}{K} + \frac{1}{K}, \qquad \lim_{K \to \infty} k_0 \tau_0(\Upsilon = 0) = e^{\beta E_{\mathrm{loc}}}.$$

Hence the ratio $k_0 \tau_0 / e^{\beta E_{\mathrm{loc}}} = 1 + (1 + e^{-\beta E_{\mathrm{loc}}})/K$ is uniformly bounded above by $3$ (for all $K \ge 1, E_{\mathrm{loc}} \ge 0$), by $2$ at large $\beta E_{\mathrm{loc}}$ ($K \ge 1$), and by $1.5$ for $K \ge 2$ at large $\beta E_{\mathrm{loc}}$. Shrinking the number of disordered states alone *cannot* produce super-Arrhenius arrest when $\Upsilon = 0$.

2. **Nonzero mismatch ($\Upsilon > 0$):** Decorrelation requires $K u \ge 1$, fixing the minimal mosaic length $\ell_{\mathrm{PTS}} = (\beta \Upsilon / s_c)^{1/(d-\theta)}$ (`mosaic_balance_residual = 0`) and exact mismatch barrier

$$\beta \Upsilon \ell_{\mathrm{PTS}}^\theta = (\beta \Upsilon)^{\frac{d}{d-\theta}} s_c^{-\frac{\theta}{d-\theta}}$$

(`mosaic_barrier_diff = 0`). Thus $\ln(k_0 \tau_0(\ell_{\mathrm{PTS}}))$ cleanly sums the independent local channel $\beta E_{\mathrm{loc}}$ and the entropic/mosaic channel $(\beta\Upsilon)^{d/(d-\theta)} s_c^{-\theta/(d-\theta)}$ (matching RFOT with $\psi = \theta$ and $\alpha = \theta/(d-\theta)$), plus the finite-$K$ term $\ln(1 + 1/K)$.

| Case | $K$ | $\beta E_{\mathrm{loc}}$ | $\beta \Upsilon R^\theta$ | $k_0 \tau_0$ (Arb) | $\lambda_{\mathrm{slow}}/k_0$ (Arb) | $\lambda_{\mathrm{deg}}/k_0$ (Arb) | $\tau_0 / (k_0^{-1} e^{\beta E_{\mathrm{loc}}})$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `zero_barrier_high_sc` | 100 | 0.0 | 2.0 | 7.47294666 | 0.14382436 | 1.00000000 | 7.4729 |
| `zero_barrier_low_sc` | 2 | 0.0 | 6.0 | 605.64319024 | 0.26990383 | 1.00000000 | 605.6432 |
| `hybrid_both_active` | 16 | 3.5 | 4.2 | 2346.43224138 | 0.00219963 | 0.03019738 | 70.8561 |
| `zero_mismatch_K1` | 1 | 4.0 | 0.0 | 110.19630007 | 0.01831564 | 0.01831564 | 2.0183 |
| `zero_mismatch_K1000` | 1000 | 4.0 | 0.0 | 54.65374818 | 0.01831564 | 0.01831564 | 1.0010 |
| `local_only_high_Eloc` | 50 | 8.0 | 0.0 | 3040.59714678 | 0.00033546 | 0.00033546 | 1.0200 |

Mosaic sweep at $E_{\mathrm{loc}} = 0$, $d = 3$, $\theta = 3/2$, $\beta \Upsilon = 1.5$ (where $\beta \Upsilon \ell_{\mathrm{PTS}}^{3/2} = 2.25/s_c$): $s_c = 2.0 \to \ln(k_0\tau_0) = 1.6177$; $s_c = 1.0 \to 2.3724$; $s_c = 0.5 \to 4.5113$; $s_c = 0.25 \to 9.0001$; $s_c = 0.125 \to 18.0000$. Even at identically zero local energy barrier, shrinking $s_c$ drives unbounded super-Arrhenius slowdown.

---

## Theorem 3 — Purely Kinetic 1D East Spurious Adam–Gibbs Law and $T$-Jump Excess-Barrier Discriminator

**Script:** `scripts/prove_theorem_3.py` | **Output:** `data/results_t3.json`

### Statement and Proof

**(a) Non-interacting 1D East model.** Consider non-interacting binary excitations $H = \sum_i n_i$ ($n_i \in \{0, 1\}$, zero static correlation length $\xi_{\mathrm{stat}} \equiv 0$, zero mismatch $\Upsilon \equiv 0$). Exact equilibrium thermodynamics gives

$$s_c(\beta) = \ln(1 + e^{-\beta}) + \frac{\beta e^{-\beta}}{1 + e^{-\beta}}, \qquad T s_c(\beta) = \frac{s_c(\beta)}{\beta}$$

(`thermo_identity_diff = 0`). Under the leading East kinetic scaling $\ln(\tau_{\mathrm{East}}/\tau_0) = \beta^2 / (2 \ln 2)$, the effective generalized Adam–Gibbs exponent

$$\alpha_{\mathrm{eff}}^{\mathrm{East}}(\beta) \equiv \frac{d \ln\!\big(T \ln(\tau_{\mathrm{East}}/\tau_0)\big)}{d \ln\!\big(1/(T s_c(\beta))\big)}$$

satisfies the exact limits $\lim_{\beta \to \infty} \beta\,\alpha_{\mathrm{eff}}^{\mathrm{East}}(\beta) = 1$ and $\lim_{\beta \to \infty} \alpha_{\mathrm{eff}}^{\mathrm{East}}(\beta) = 0$. Evaluating ordinary least squares of $\ln(\tau_{\mathrm{East}}/\tau_0)$ versus $(T s_c)^{-\alpha}$ over three dynamical windows yields:

| Window ($\tau/\tau_0$) | $\beta$ range | $\alpha_{\mathrm{eff}}(\beta_{\mathrm{start}}) \to \alpha_{\mathrm{eff}}(\beta_{\mathrm{end}})$ | $R^2$ ($\alpha = 1$) | Best $\alpha$ | Best $R^2$ |
|---|---|---|---:|---:|---:|
| $[10^1, 10^5]$ (simulation-like) | $[1.7866, 3.9950]$ | $0.5118 \to 0.2420$ | 0.965421 | 0.35 | 0.999944 |
| $[10^3, 10^{12}]$ (Ozawa et al. 9-decade) | $[3.0945, 6.1891]$ | $0.3100 \to 0.1583$ | 0.914600 | **0.21** | **0.999972** |
| $[10^{12}, 10^{30}]$ (deep asymptotic) | $[6.1891, 9.7858]$ | $0.1583 \to 0.1012$ | 0.868942 | 0.13 | 0.999991 |

Thus a purely kinetic, zero-mismatch model achieves $R^2 = 0.999972$ on a generalized Adam–Gibbs plot across the exact 9-decade window of `arXiv:1905.08179v2` with apparent $\alpha = 0.21$ (closely mirroring simulated HS3D's $\alpha = 0.24$), proving that high-$R^2$ collapse with $\alpha < 1$ cannot by itself exclude purely kinetic dynamics. The sharp falsification signature is the monotonic downward drift $\alpha_{\mathrm{eff}}(\beta) \sim 1/\beta \to 0^+$.

**(b) Exact $T$-jump excess-barrier ratio and ASEER excitation integral.** For a power-law local excitation spectrum $N(E; T) = g (E - E_g(T))^\gamma \Theta(E - E_g(T))$ (`arXiv:2405.00788v3`, $\gamma = 2.7 \pm 0.1$), exact integration gives $\int_{E_g}^\infty N(E; T) e^{-\beta E}\,dE = g \Gamma(\gamma + 1) T^{\gamma+1} e^{-\beta E_g(T)}$ (`aseer_dos_integral_diff = 0`; Arb $\Gamma(3.7) = 4.17065178379660316539360$, recurrence error $\le 5.34 \times 10^{-80}$; C++17 64-pt Gauss–Legendre relative error $4.26 \times 10^{-16}$). Defining the equilibrium apparent barrier $E_{\mathrm{app}} = d\ln\tau/d\beta$ and the instantaneous isostructural reheating barrier $E_{\mathrm{iso}} = \partial\ln\tau(T\to T')/\partial\beta'|_{T'=T}$ (as measured in SEER, `arXiv:2302.05150v4`, Fig. 4a), the exact excess-barrier ratio $R_E(T) \equiv (E_{\mathrm{app}} - E_{\mathrm{iso}})/E_{\mathrm{iso}} = -T E_{\mathrm{iso}}'(T)/E_{\mathrm{iso}}(T)$ gives:

- Arrhenius: $R_E = 0$.
- RFOT hyperbolic ($s_c = s_0(1 - T_K/T)$): $R_E = \alpha T_K/(T - T_K) \implies T_g/T_K = 1 + \alpha/w$, where $w = m/m_{\min} - 1$ ($m_{\min} = \log_{10}(\tau_g/\tau_0) \approx 16$).
- RFOT constant $\Delta C_p$ ($s_c = \Delta C_p \ln(T/T_K)$): $R_E = \alpha/\ln(T/T_K) \implies T_g/T_K = \exp(\alpha/w) > 1 + \alpha/w$ strictly for all $\alpha, w > 0$.
- Parabolic ($\ln(\tau/\tau_0) = J^2(1/T - 1/T_0)^2$): $R_E = (T_0 + T)/(T_0 - T) \implies T_0/T_g = (w + 1)/(w - 1)$ for $w > 1$.

Applied to the five molecular liquids in `arXiv:1905.08179v2` Fig. 8 ($m_{\min} = 16$, $\alpha = 0.55$):

| Liquid | $m$ | $R_E$ | $T_g/T_K$ (hyp, $\alpha=0.55$) | $T_g/T_K$ (const $\Delta C_p$, $\alpha=0.55$) | $T_g/T_K$ (hyp, $\alpha=1$) | $T_g/T_K$ (const $\Delta C_p$, $\alpha=1$) | Parabolic $T_0/T_g$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1-propanol | 35 | 1.1875 | 1.4632 | 1.5891 | 1.8421 | 2.3212 | 11.6667 |
| propylene glycol | 48 | 2.0000 | 1.2750 | 1.3165 | 1.5000 | 1.6487 | 3.0000 |
| glycerol | 53 | 2.3125 | 1.2378 | 1.2685 | 1.4324 | 1.5410 | 2.5238 |
| OTP | 78 | 3.8750 | 1.1419 | 1.1525 | 1.2581 | 1.2944 | 1.6957 |
| PC | 104 | 5.5000 | 1.1000 | 1.1052 | 1.1818 | 1.1994 | 1.4444 |

---

## Theorem 4 — Generalized Stokes–Einstein Threshold and Exact Lambert-$W_{-1}$ Crumbling-Metastability Bifurcation

**Script:** `scripts/prove_theorem_4.py` | **Output:** `data/results_t4.json`

### Statement and Proof

**(a) Generalized Stokes–Einstein permutation threshold.** Write $E_{\mathrm{iso}} = E_{\mathrm{el}} + E_{\mathrm{coll}}$ and suppose local real-space particle-exchange moves carry a fraction $1 - \eta \in [0, 1]$ of the collective barrier, so $E_{\mathrm{perm}} = E_{\mathrm{el}} + (1 - \eta) E_{\mathrm{coll}}$. With $S = \tau_\alpha/\tau_D = S_{\mathrm{DH}} S_{\mathrm{perm}}$ and $S_{\mathrm{DH}} \ge 1$, we obtain

$$\eta E_{\mathrm{coll}}(T) \le k_B T \ln S(T) \implies \frac{E_{\mathrm{coll}}(T)}{E_{\mathrm{iso}}(T)} \le \min\!\left(1,\, \frac{\ln S(T)}{\eta \ln(\tau_\alpha(T)/\tau_0)}\right).$$

For $S(T_g) \sim 10^3$ and $\tau_\alpha(T_g)/\tau_0 \sim 10^{15}$ (`arXiv:1705.06588v3`, p. 2; `arXiv:2208.05866v1`, fn. 3), the exact critical threshold is

$$\eta^\star = \frac{\ln S}{\ln(\tau_\alpha/\tau_0)} = \frac{1}{5} = 0.200000000000000000000000$$

(Arb error $\le 2.16 \times 10^{-81}$). The Wyart–Cates bound ($E_{\mathrm{coll}}/E_{\mathrm{iso}} \le 0.20$) holds at $\eta = 1$, softens to $0.40$ ($\eta = 0.5$) and $0.6667$ ($\eta = 0.3$), and ceases to constrain pure RFOT ($E_{\mathrm{coll}}/E_{\mathrm{iso}} = 1$) whenever real-space exchange carries at least $80\%$ of $E_{\mathrm{coll}}$ ($\eta \le 0.20$).

**(b) Exact closed-form Lambert-$W_{-1}$ fold bifurcation of BBBT Eqs. (3)–(4).** Setting $L = \ln(\tau/\tau_0)$ and $u = \beta B_\infty(T)$ in Berthier–Biroli–Bouchaud–Tarjus (`arXiv:1805.12378v2`, Eqs. (3)–(4)) gives

$$g(L; u, A, a) \equiv u(1 - A e^{-a L}) - L = 0, \qquad A, a, u > 0.$$

Tangency $g = \partial_L g = 0$ uniquely fixes $L_c = u_c - 1/a$ and $A_c(u, a) = e^{au-1}/(au)$, whose global minimum over $au > 0$ is $A_c = 1$ at $au = 1$. Hence for $A < 1$ a smooth activated solution exists for all $u > 0$, whereas for every $A > 1$ metastable arrest abruptly vanishes above $T_{\mathrm{swap}}^\star$ and appears at the exact Lambert-$W_{-1}$ fold point

$$u_c(A, a) = -\frac{1}{a} W_{-1}\!\left(-\frac{1}{e A}\right) > \frac{1}{a}, \qquad L_c(A, a) = u_c - \frac{1}{a} > 0$$

(`g_fold_residual = 0`, `dg_fold_residual = 0`, `d2g_fold = -a`, `dg_du_fold = 1 - 1/(au)`). Expanding around $(u_c, L_c)$ yields the exact square-root fold-catastrophe divergence

$$L_+(u) - L_c \sim \sqrt{\frac{2(a u_c - 1)}{a^2 u_c}}\,(u - u_c)^{1/2}, \qquad \frac{d L_+}{d u} \sim \sqrt{\frac{a u_c - 1}{2 a^2 u_c}}\,(u - u_c)^{-1/2}$$

(`fold_coeff_diff = 0`). At $a = 0.25$ and $A_{\mathrm{swap}} = 5.0$, certified 80-dps Arb enclosures give $u_c = 15.9772333880084883400533$, $L_c = 11.9772333880084883400533$ (a discontinuous $5.2016$-decade jump), tangency residual $\le 1.10 \times 10^{-71}$, fold amplitude relative error $2.04 \times 10^{-7}$ at $u - u_c = 10^{-12}$, and exponential catch-up $1 - L_{\mathrm{swap}}/L_{\mathrm{phys}} \sim (A_{\mathrm{swap}} - A_{\mathrm{phys}}) e^{-a u}$ verified to relative error $2.54 \times 10^{-5}$ at $u = 60$.

| $A_{\mathrm{swap}}$ ($a = 0.25$) | $y_c = a u_c$ (Arb) | $u_c$ (Arb) | Jump $L_c = \ln(\tau_c/\tau_0)$ (Arb) | Jump $\log_{10}(\tau_c/\tau_0)$ |
|---:|---:|---:|---:|---:|
| 2.0 | 2.6783469900 | 10.7133879601 | 6.7133879601 | 2.9156 |
| 5.0 | 3.9943083470 | 15.9772333880 | 11.9772333880 | 5.2016 |
| 10.0 | 4.8897201699 | 19.5588806795 | 15.5588806795 | 6.7571 |
| 20.0 | 5.7438645184 | 22.9754580736 | 18.9754580736 | 8.2409 |

**(c) Model-independent MVT swap fragility amplification.** For *any* smooth swap dynamics depressed by $r = \tau_{\mathrm{phys}}(T_1)/\tau_{\mathrm{swap}}(T_1) > 1$ at $T_1 = T_{\mathrm{swap}}^\star$ that rejoins $\tau_{\mathrm{phys}}(T_2)$ at $T_2 < T_1$, the Mean Value Theorem guarantees $T_\dagger \in (T_2, T_1)$ with $E_{\mathrm{app}}^{\mathrm{swap}}(T_\dagger) \ge E_{\mathrm{app}}^{\mathrm{phys}}(T_\dagger) + \ln(r)/(\beta_2 - \beta_1)$. For $\Delta\beta/\beta_1 = 0.20$ and $r \in [10^{12}, 10^{13}]$, this forces $\beta_1 \Delta E_{\mathrm{app}} \ge 138.16\text{–}149.67$.

---

## Theorem 5 — Local Fluctuation Confounding Decomposition and Robustness-Value Sensitivity Bound

**Script:** `scripts/prove_theorem_5.py` | **Output:** `data/results_t5.json`

### Statement and Proof

Consider mesoscopic equilibrium fluctuations (as in Berthier, `arXiv:2010.12244v2`, $N_{\mathrm{cfg}} = 200$ subsystems of $N = 111$ hard spheres) with $\ln\tau_\alpha = \beta(E_{\mathrm{loc},\alpha} + c X_\alpha)$, where $X_\alpha = \Delta V_\alpha^{-\alpha_{\mathrm{AG}}}$ is a static complexity proxy and $\rho_{\mathrm{conf}} = \mathrm{Corr}(E_{\mathrm{loc},\alpha}, X_\alpha)$.

**(a) Omitted-barrier bias identity.** SymPy verifies

$$\frac{\mathrm{Cov}(\ln\tau_\alpha, X_\alpha)}{\mathrm{Var}(X_\alpha)} = \beta c + \beta \frac{\sigma_E}{\sigma_X}\rho_{\mathrm{conf}}$$

(`ols_bias_diff = 0`). Under the non-causal null $c = 0$, the standardized correlation equals $r_{\tau X} = \rho_{\mathrm{conf}}$ identically. Hence a strong local $\ln\tau_\alpha$–$1/\Delta V_\alpha$ correlation is necessary but not sufficient for $c > 0$ unless conditioned on a local mechanical barrier proxy $M_\alpha$.

**(b) Exact FWL partial $R^2$, Robustness Value $\mathrm{RV}(q)$, and $3 \times 3$ positive definiteness.** Conditioning on $M_\alpha$ gives partial correlation $r = r_{\tau X \mid M} = (r_{\tau X} - r_{\tau M} r_{XM})/\sqrt{(1 - r_{\tau M}^2)(1 - r_{XM}^2)}$ and partial $R^2_{\tau, X \mid M} = r^2$. An unobserved local confounder $U$ orthogonal to $M$ with residual correlations $(\rho_1, \rho_2) = (\mathrm{Corr}(X, U), \mathrm{Corr}(\tau, U))$ reduces $r_{\tau X \mid M, U}$ to zero iff $\rho_1 \rho_2 = r$. In terms of $f_1^2 = R^2_{X \sim U} = \rho_1^2$, $f_2^2 = R^2_{\tau \sim U \mid X}$, and $q = |r|/\sqrt{1 - r^2}$, this gives the exact hyperbola $f_2^2 = q^2 (1 - f_1^2)/f_1^2$ (`hyperbola_diff = 0`). Setting $f_1^2 = f_2^2 = \mathrm{RV}(q)$ yields the unique positive root

$$\mathrm{RV}(q) = \frac{\sqrt{q^4 + 4 q^2} - q^2}{2}$$

(`rv_quadratic_residual = 0`), strictly increasing on $(0, \infty)$ since $(q^2 + 2)^2 - (q^2 + 4) = q^4 + 3q^2 > 0$, with $\lim_{q\to 0^+}\mathrm{RV} = 0$, $\lim_{q\to\infty}\mathrm{RV} = 1$, and exact golden-ratio point $\mathrm{RV}(1) = (\sqrt{5}-1)/2 = \phi^{-1} = 0.61803398874989484820$ at $|r| = 1/\sqrt{2}$ (Arb error $\le 4.22 \times 10^{-81}$). Moreover, the $3 \times 3$ correlation matrix $\Sigma$ on the zeroing locus has exact determinant

$$\det\Sigma = (1 - \rho_1^2)\!\left(1 - \frac{r^2}{\rho_1^2}\right) > 0$$

(`pd_det_factor_diff = 0`) whenever $|\rho_1|, |r/\rho_1| < 1$, proving every point on the open hyperbola is a valid covariance model. At $r = 0.60$, $\mathrm{RV} = 0.51975035112351854699$ ($\det\Sigma = 0.1476094242$); 200,000 Gaussian Cholesky draws in `scripts/crosscheck.cpp` yield $r_{X\tau \mid U} = +0.001719$ ($0.77\sigma$ from zero).

**(c) Fisher-$z$ $5\sigma$ statistical power.** With one control variable $M$ ($\mathrm{df} = N_{\mathrm{cfg}} - 4$), detecting $r_{\tau X \mid M} > 0$ at $z \ge 5$ requires $N_{\mathrm{cfg}} \ge 4 + (5/\operatorname{atanh} r)^2$. At $N_{\mathrm{cfg}} = 200$ (`arXiv:2010.12244v2`), the $5\sigma$ threshold is $r_{\min} = \tanh(5/14) = 0.342694906965459953964604$ ($N_{\mathrm{cfg}} \ge 613$ at $r = 0.20$, $265$ at $r = 0.30$, $144$ at $r = 0.40$, $87$ at $r = 0.50$, $57$ at $r = 0.60$, $38$ at $r = 0.70$).

---

## Theorem 6 — Primary-Source Quantitative Audit and Discriminating-Test Balance Sheet

**Scripts:** `scripts/prove_theorem_6.py`, `scripts/audit_literature.py` | **Outputs:** `data/results_t6.json`, `data/audit_report.json`, `data/source_hashes.json`

### (a) Ozawa et al. (`arXiv:1905.08179v2`) RFOT Exponent Audit

Using the verbatim published exponents $\theta$ and $\alpha$ from `arXiv:1905.08179v2` (pp. 8–9, Figs. 4 and 7), we compute $\psi = (d - \theta)\alpha$ and compare against the spin-glass/RFOT lower bound $\psi \ge \theta$ ($\iff \alpha \ge \theta/(d-\theta)$), propagating worst-case linear $\theta$ uncertainty:

| Model / liquid class | $d$ | $\theta$ | $\alpha$ | $\psi = (d-\theta)\alpha$ | $\alpha_{\min} = \theta/(d-\theta)$ | $\psi - \theta$ | $\psi \ge \theta$? |
|---|---:|---:|---:|---:|---:|---:|---|
| HS3D (GFL $\theta$) | 3 | $1.35 \pm 0.06$ | 0.24 | $0.396 \pm 0.014$ | $9/11 = 0.8182$ | $-0.954$ | No (strict violation) |
| HS3D (FP $\theta$) | 3 | $1.84 \pm 0.09$ | 0.24 | $0.278 \pm 0.022$ | $46/29 = 1.5862$ | $-1.562$ | No (strict violation) |
| SSP3D ($\theta = 3/2$) | 3 | 1.50 | 0.49 | 0.735 | 1.0000 | $-0.765$ | No (strict violation) |
| SSP3D ($\theta = 2$) | 3 | 2.00 | 0.49 | 0.490 | 2.0000 | $-1.510$ | No (strict violation) |
| SSV3D ($\theta = 3/2$) | 3 | 1.50 | 0.72 | 1.080 | 1.0000 | $-0.420$ | No (strict violation) |
| SSV3D ($\theta = 2$) | 3 | 2.00 | 0.72 | 0.720 | 2.0000 | $-1.280$ | No (strict violation) |
| SSV2D | 2 | $1.12 \pm 0.02$ | 1.89 | $1.663 \pm 0.038$ | $14/11 = 1.2727$ | $+0.543$ | Yes |
| $d=3$ expt avg ($\theta=3/2$) | 3 | 1.50 | 0.55 | 0.825 | 1.0000 | $-0.675$ | No (strict violation) |
| $d=3$ expt avg ($\theta=2$) | 3 | 2.00 | 0.55 | 0.550 | 2.0000 | $-1.450$ | No (strict violation) |
| Canonical RFOT ($\psi=\theta=d/2$) | 3 | 1.50 | 1.00 | 1.500 | 1.0000 | $0.000$ | Borderline |

Caveat (matching `arXiv:1905.08179v2`, pp. 8–9): temperature-dependent prefactors $\Upsilon(T)$ and $\Delta(T)$ can shift preasymptotic effective exponents, so violating $\psi \ge \theta$ over finite time windows challenges canonical RFOT without disproving it.

### (b) SEER / ASEER Consistency Check

From `arXiv:2302.05150v4` ($t_0 \simeq (2.7 \pm 1.3)\times 10^{-5}\tau_{\mathrm{on}}$, $E_a(0.5) \simeq 9.4$, activation energy growth $+50\%$ at $T=0.4$ and $+100\%$ at $T=0.3$), we certify $\log_{10}(\tau(0.5)/\tau_{\mathrm{on}}) = 3.596100$ and exact ratio $E_a(0.3)/E_a(0.4) = 4/3$. From `arXiv:2405.00788v3` ($N(E) \approx g(E-E_g)^{2.7\pm 0.1}$), the target-density barrier-shift exponent is $1/(\gamma+1) = 10/37 = 0.270270$.

### (c) Discriminating-Test Balance Sheet and Open Status

Across 21 locally hashed primary-source arXiv PDFs (including late-2026 works `arXiv:2507.03590v2`, `arXiv:2605.29945v1`, and `arXiv:2610.36071v1`) and 3 Crossref-verified classic DOIs (Kauzmann 1948, Adam–Gibbs 1965, Kirkpatrick–Thirumalai–Wolynes 1989), **0 of 9** existing single discriminating tests independently establish $\lambda > 0$ free of confounding or rule-dependence assumptions:

1. Point-to-set length growth & bimodal $P(Q_{\mathrm{center}})$ (`1902.07679v2`, `2208.05866v1`): establishes static amorphous order only.
2. Nonlinear dielectric susceptibilities $\chi_3, \chi_5$ with $d_f = 3$ (`1606.04079v1`): supports compact collective domains in molecular experiments, not direct causal attribution of $\tau_\alpha$.
3. Random pinning crossover (`1106.5513v2`, `2208.05866v1`): supports entropy control of statics.
4. Local $\ln\tau$ vs $1/\Delta V$ (`2010.12244v2`): vulnerable to omitted local-barrier confounding (Theorem 5a).
5. Swap-MC acceleration (`1705.06588v3`, `1805.12378v2`): rule-sensitive under crumbling metastability (Theorems 1c, 4b).
6. Modest Stokes–Einstein factor $S(T_g) \sim 10^3$ (`1705.06588v3`, `1805.12378v2`): unbinding whenever exchange cost exceeds $80\%$ of $E_{\mathrm{coll}}$ ($\eta \le 0.20$, Theorem 4a).
7. SEER/ASEER local barrier tracking (`2302.05150v4`, `2405.00788v3`): established quantitatively in essentially one polydisperse model class (`2610.36071v1`, Sec. III.C.b).
8. Generalized Adam–Gibbs $\alpha \simeq 0.5\text{–}0.6 < 1$ (`1905.08179v2`): deviates from canonical RFOT yet mimicked by the kinetic East model ($\alpha = 0.21$, $R^2 = 0.999972$, Theorem 3a).
9. 2D zero-$T$ Kauzmann transition and pattern-recurrence $s_c$ (`2507.03590v2`, `2605.29945v1`): sharpen static $s_c$ measurement without closing dynamical causality.

**Conclusion (honest open status):** `PC-2253` remains strictly **open**. Closing it requires a **joint** interventional test combining (i) non-isomorphic $(T, \rho)$ control with $\det J \neq 0$ (Theorem 1b), (ii) conditional local-barrier regression controlling for SEER/ASEER gaps at sample size $N_{\mathrm{cfg}} \ge 4 + (5/\operatorname{atanh} r)^2$ with reported Robustness Value $\mathrm{RV}(q)$ (Theorem 5), and (iii) $T$-jump $R_E(T)$ or sub-$T_{\mathrm{swap}}^\star$ catch-up measurements (Theorems 3b, 4b–c).
