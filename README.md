# PC-2253 — Causal Link Between Configurational Entropy Reduction and Dynamical Slowdown in Supercooled Liquids (Partial Result)

Certified analytical, information-theoretic, causal-inference, and computational analysis addressing OpenRSI Physics Commons problem **[PC-2253](https://openrsi.foundation/openrsi-physics/#commons/p/PC-2253)** (`PC-002253`):

> *Does the shrinking number of distinct disordered arrangements cause part of the slowdown of cooling glass-forming liquids, rather than local energy barriers?*

## Honest Scope

This repository is a **partial result** toward **PC-2253**. Whether configurational entropy reduction ($s_c \downarrow$) causally drives a nonzero share of structural relaxation slowdown in real finite-dimensional molecular and atomistic supercooled liquids—as opposed to local energy barriers ($E_{\mathrm{loc}} \uparrow$) or purely kinetic facilitation—remains strictly **open**, as reaffirmed by Pica Ciamarra (*Appl. Phys. Lett.* **129**, 160502, 2026; `arXiv:2610.36071v1`). No single existing observational or single-intervention test isolates $\lambda > 0$ uniquely without auxiliary assumptions.

## Summary of Certified Theorems

All symbolic proofs are verified in `SymPy 1.14.0`, all high-precision enclosures use 80-dps `python-flint 0.9.0` Arb balls, and all quantitative claims are independently cross-checked by a zero-dependency ISO C++17 program (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`) including 200,000-trajectory Gillespie kinetic Monte Carlo, 64-point composite Gauss–Legendre quadrature, and 200,000-draw Gaussian Cholesky Monte Carlo.

1. **Theorem 1 (`scripts/prove_theorem_1.py`, `data/results_t1.json`) — Causal Non-Identifiability, Two-Control $(T, \rho)$ Dichotomy, and Swap Intervention Bounds.** Exact observational equivalence of additive/hybrid barrier decompositions $B_{\mathrm{eff}}(T) = E_{\mathrm{loc}}(T) + \lambda F(s_c(T), T)$ on any 1D cooling path (zero Jacobian determinant, exact null vector $(1, -F)^\top$); corrected two-control $(T, \rho)$ identifiability dichotomy (with known $E_{\mathrm{loc}}$ and additivity, $h'$ is recovered along any path with $ds_c \neq 0$ even on a Roskilde isomorph; $\det J \neq 0$ gives local coordinates for non-additive $\Phi(s_c, \tilde{E}_{\mathrm{loc}})$ and testing additivity; with unknown $E_{\mathrm{loc}}$, $\det J \neq 0$ alone does *not* identify $h$ unless a gauge-breaking invariance/exclusion restriction holds); and exact entropy-preserving swap-MC attribution yielding Wyart–Cates ceiling $E_{\mathrm{coll}}/B_{\mathrm{eff}} \in [2/15, 3/15]$ under rule-independent $E_{\mathrm{coll}}$ vs full unidentifiability $\lambda \in [0, 1]$ under crumbling metastability.
2. **Theorem 2 (`scripts/prove_theorem_2.py`, `data/results_t2.json`) — Exact Two-Channel Cavity CTMC Factorization and Mismatch Dichotomy.** Exact $S_K$-symmetric reduction of a reversible $(K+2)$-state Bouchaud–Biroli cavity chain with $M = K + 1 = e^{s_c R^d}$ total minima ($K = e^{s_c R^d} - 1$ unmatched liquid states, $K \ge 1 \iff s_c R^d \ge \ln 2$) and independently tunable $(s_c, \Upsilon, E_{\mathrm{loc}})$; full closed-form spectrum (including the $(K-1)$-fold degenerate eigenvalue $k_0 e^{-\beta E_{\mathrm{loc}}}$ independent of $s_c, \Upsilon$); exact MFPT $k_0\tau_0 = e^{\beta(E_{\mathrm{loc}} + \Upsilon R^\theta)}(K+1)/K + 1/K$ and exact four-term split $\ln(k_0\tau_0) = \beta E_{\mathrm{loc}} + \beta\Upsilon R^\theta + \ln(1+1/K) + \ln(1+e^{-\beta(E_{\mathrm{loc}}+\Upsilon R^\theta)}/(K+1))$; dichotomy showing shrinking $s_c$ at zero mismatch ($\Upsilon = 0$) slows escape by at most a factor of $3$ (and $\le 2$ for large $\beta E_{\mathrm{loc}}$), whereas at $\Upsilon > 0$ and $R = \ell_{\mathrm{PTS}}$ ($(K+1)u = 1$) it induces unbounded super-Arrhenius arrest even at $E_{\mathrm{loc}} = 0$.
3. **Theorem 3 (`scripts/prove_theorem_3.py`, `data/results_t3.json`) — Purely Kinetic 1D East Spurious Adam–Gibbs Law and $T$-Jump Excess-Barrier Discriminator.** On the non-interacting 1D East model ($\xi_{\mathrm{stat}} \equiv 0, \Upsilon \equiv 0$), the exact leading scaling $\ln(\tau/\tau_0) = \beta^2/(2\ln 2)$ fits Ozawa et al. (`arXiv:1905.08179v2`) Eq. (4) $1/(T s_c^\alpha)$ over the 9-decade window ($\tau/\tau_0 \in [10^3, 10^{12}]$) with $R^2 = 0.999978$ and apparent $\alpha = 0.15$ (free $\tau_0$ intercept; fixed-$\tau_0$ zero-intercept OLS gives $\alpha = 0.25$, $R^2 = 0.997632$), while $\alpha_{\mathrm{eff}}(\beta) = d\ln(T\ln\tau)/d\ln(1/s_c) \sim 1/\beta \to 0^+$ asymptotically. Derives the exact $T$-jump excess-barrier identity $R_E(T) = (E_{\mathrm{app}} - E_{\mathrm{iso}})/E_{\mathrm{iso}} = -d\ln E_{\mathrm{iso}}/d\ln T$ across Arrhenius, ASEER power-law DOS, hyperbolic/constant-$\Delta C_p$ RFOT, and parabolic dynamics, plus exact $T_g/T_K$ consistency bounds for five molecular liquids from Ozawa et al. (2019) Fig. 8.
4. **Theorem 4 (`scripts/prove_theorem_4.py`, `data/results_t4.json`) — Generalized Stokes–Einstein Threshold and Exact Lambert-$W_{-1}$ Crumbling-Metastability Bifurcation.** Proves $\eta E_{\mathrm{coll}} \le k_B T \ln S$ with critical exchange-cost threshold $\eta^\star = \ln S/\ln(\tau_\alpha/\tau_0) = 1/5 = 0.20$ for $S \sim 10^3, \tau_\alpha/\tau_0 \sim 10^{15}$; solves the BBBT (`arXiv:1805.12378v2`) self-consistent equation $\ln x = u(1 - A x^{-a})$ exactly in terms of $W_{-1}(-1/(eA))$, proving $A_c \ge 1$, the discontinuous onset jump $L_c = u_c - 1/a$, exact square-root fold divergence of $d\ln x_+/du$, exponential asymptotic catch-up, and a model-independent Mean-Value-Theorem swap fragility amplification bound.
5. **Theorem 5 (`scripts/prove_theorem_5.py`, `data/results_t5.json`) — Local Fluctuation Confounding Decomposition and Cinelli–Hazlett Robustness-Value Bound.** Formalizes Berthier's local self-induced heterogeneity test (`arXiv:2010.12244v2`): exact omitted-barrier bias identity, Frisch–Waugh–Lovell partial $R^2$, application of the **Cinelli & Hazlett (2020) Robustness Value $\mathrm{RV}_q$** (*JRSS B* 82(1), 39–67, `doi:10.1111/rssb.12348`, Eq. (18) — prior work, no novelty claimed for $\mathrm{RV}_q$), positive-definiteness proof for the $3\times 3$ correlation matrix on the zeroing hyperbola, and exact Fisher-$z$ $5\sigma$ partial-correlation threshold $r_{\min} = \tanh(5/14) \approx 0.3427$ at $N_{\mathrm{cfg}} = 200$.
6. **Theorem 6 (`scripts/prove_theorem_6.py`, `scripts/audit_literature.py`, `data/results_t6.json`, `data/audit_report.json`) — Primary-Source Quantitative Re-Audit and Discriminating-Test Balance Sheet.** Certified numerical re-audit and tabulation of Ozawa et al. (`arXiv:1905.08179v2`, Sec. IV, p. 9 — who already state that $d=3$ values violate $\psi \ge \theta$, contrasted with $d=2$; no novelty claimed), SEER/ASEER local-barrier checks, SHA-256 verification catalog for 21 inspected primary arXiv PDFs (zero PDFs or `.tex` redistributed) and 4 Crossref-verified journal DOIs, and a 10-entry causal balance sheet confirming PC-2253 remains open pending a joint $(T, \rho)$ test (measured $E_{\mathrm{loc}}$ with $\det J \neq 0$ for non-additive checking, or gauge-breaking invariance restriction), conditional local-barrier regression with $\mathrm{RV}_q$, and $T$-jump intervention.

## Reproducibility

Requires Python 3 with `sympy`, `python-flint`, `numpy`, and `g++` (C++17). Run:

```bash
bash verify.sh
```

`verify.sh` refuses `-O` / `PYTHONOPTIMIZE`, recomputes Theorems 1–6 and `data/audit_report.json`, compiles and runs `scripts/crosscheck.cpp` with `-Wall -Wextra -Werror`, checks Python–C++17 cross-agreement, validates `manifest.json` SHA-256 digests, runs 38 isolated adversarial tamper and regression tests, and confirms zero `.pyc`, `.pdf`, or `.tex` artifacts.

## Repository Contents

- `proof.md` — Complete mathematical proofs, assumptions, certified tables, and honest open-status statement.
- `log.md` — Chronological development log documenting every caught bug and fix.
- `verify.sh` — Single-command deterministic verification entrypoint.
- `manifest.json` — SHA-256 manifest (`pc-manifest/1`) of all tracked files (excluding itself and compiled binaries).
- `scripts/` — Theorem proof scripts (`prove_theorem_1..6.py`), `audit_literature.py`, `crosscheck.cpp`, `build_manifest.py`, and `check_all.py`.
- `data/` — Deterministic JSON outputs (`results_t1..6.json`, `crosscheck_results.json`, `audit_report.json`, `source_hashes.json`).
- `trace/events.jsonl` — Redacted `pc-trace/1` provenance log of the research workflow.

## License

Text and data are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Code in `scripts/` and `verify.sh` is licensed under [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0). See [LICENSE](LICENSE).
