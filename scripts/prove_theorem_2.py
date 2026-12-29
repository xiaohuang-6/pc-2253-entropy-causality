#!/usr/bin/env python3
"""Theorem 2: Exact canonical two-channel cavity CTMC (Bouchaud-Biroli mosaic
with independent configurational entropy s_c, mismatch Upsilon, and local
saddle barrier E_loc): full spectrum, exact MFPT, and dichotomy theorem.
"""
import json
import os
import pathlib
import sys

if (not __debug__) or os.environ.get("PYTHONOPTIMIZE", "") != "":
    sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is refused.\n")
    sys.exit(2)

import flint
import sympy as sp
from flint import arb, ctx

ROOT = pathlib.Path(__file__).resolve().parent.parent
ctx.dps = 80


def arb_str(x: arb, digits: int = 24) -> str:
    return x.str(digits, radius=False)


def main() -> None:
    # Symbols: K = M - 1 >= 1 unmatched liquid states, state 0 matched (-Delta_U), saddle S (+E_loc)
    K, k0, bE, bU = sp.symbols("K k_0 bE bU", positive=True)
    a = sp.exp(-bE)  # exp(-beta * E_loc)
    u = sp.exp(-bU)  # exp(-beta * Upsilon * R^theta)

    # Rates: W_{0->S} = k0*a*u, W_{k->S} = k0*a, W_{S->0} = k0, W_{S->k} = k0
    # Unnormalized Boltzmann weights: w_0 = 1, w_k = u (each k=1..K), w_S = a*u
    Z = 1 + K * u + a * u
    pi0 = 1 / Z
    pik = u / Z
    piS = a * u / Z

    # Detailed balance verification
    db_0S = sp.simplify(pi0 * (k0 * a * u) - piS * k0)
    db_kS = sp.simplify(pik * (k0 * a) - piS * k0)
    pi_sum = sp.simplify(pi0 + K * pik + piS - 1)
    db_ok = (db_0S == 0) and (db_kS == 0) and (pi_sum == 0)

    # Total number of disordered minima in cavity of volume R^d (including the
    # reference matched state 0) is M = K + 1 = exp(s_c * R^d), so
    # K = M - 1 = exp(s_c * R^d) - 1 unmatched liquid states (K >= 1 iff s_c*R^d >= ln 2).
    # Mosaic crossover radius condition: (K + 1) * u = 1 <=> exp(s_c R^d) = exp(beta Upsilon R^theta)
    s_c, R, d_dim, theta, beta, Ups = sp.symbols("s_c R d theta beta Upsilon", positive=True)
    # Solve s_c * R^d = beta * Ups * R^theta
    ell_pts = (beta * Ups / s_c) ** (1 / (d_dim - theta))
    mosaic_res = sp.simplify(sp.powdenest((s_c * ell_pts ** d_dim) / (beta * Ups * ell_pts ** theta), force=True) - 1)
    e1_mos = sp.powsimp(sp.powdenest(s_c * ell_pts ** d_dim, force=True), force=True)
    e2_mos = sp.powsimp(sp.powdenest(beta * Ups * ell_pts ** theta, force=True), force=True)
    log_e1_minus_e2 = sp.simplify(sp.expand_log(sp.log(e1_mos) - sp.log(e2_mos), force=True))
    mosaic_Kp1_u_res = sp.simplify(sp.exp(log_e1_minus_e2) - 1)
    mosaic_ok = (mosaic_res == 0) and (log_e1_minus_e2 == 0) and (mosaic_Kp1_u_res == 0)

    # Exact S_K symmetry-reduced 3x3 generator on (0, S, L), where L aggregates {1..K}
    # Row sums of generator Q are 0:
    Q_red = sp.Matrix([
        [-k0 * a * u,  k0 * a * u,          0],
        [k0,          -k0 * (K + 1),  k0 * K],
        [0,            k0 * a,       -k0 * a],
    ])
    row_sums_zero = all(sp.simplify(sum(Q_red[i, j] for j in range(3))) == 0 for i in range(3))

    # Characteristic polynomial of (-Q_red / k0): mu * (mu^2 - tr * mu + det2) = 0
    M_red = -Q_red / k0
    mu = sp.Symbol("mu")
    charpoly = sp.factor(M_red.charpoly(mu).as_expr())
    tr_quad = sp.simplify(K + 1 + a + a * u)
    det_quad = sp.simplify(a * (1 + K * u + a * u))
    quad_expected = mu * (mu ** 2 - tr_quad * mu + det_quad)
    charpoly_diff = sp.simplify(charpoly - quad_expected)
    # Note: the remaining (K - 1) eigenvalues on the antisymmetric liquid subspace {sum_k v_k = 0}
    # satisfy W_{k->S} = k0 * a with v_S = 0, v_0 = 0 => eigenvalue of (-Q/k0) is strictly a = exp(-beta E_loc)!
    spec_ok = row_sums_zero and (charpoly_diff == 0)

    # Exact MFPT from state 0 to liquid set L = {1..K}: solve Q_sub * [tau_0, tau_S]^T = [-1, -1]^T
    Q_sub = sp.Matrix([
        [-k0 * a * u,  k0 * a * u],
        [k0,          -k0 * (K + 1)],
    ])
    tau_vec = Q_sub.LUsolve(sp.Matrix([-1, -1]))
    tau_0 = sp.simplify(tau_vec[0])
    tau_S = sp.simplify(tau_vec[1])
    tau_0_closed = (1 / k0) * (((K + 1) / (K * a * u)) + (1 / K))
    tau_S_closed = (1 / k0) * ((1 / (K * a * u)) + (1 / K))
    mfpt_diff_0 = sp.simplify(tau_0 - tau_0_closed)
    mfpt_diff_S = sp.simplify(tau_S - tau_S_closed)
    # Rewrite tau_0 in exponentials explicitly:
    # k0 * tau_0 = exp(bE + bU) * (K+1)/K + 1/K
    tau_0_exp = sp.exp(bE + bU) * (K + 1) / K + 1 / K
    mfpt_exp_diff = sp.simplify(k0 * tau_0 - tau_0_exp)
    # Exact 4-term log-MFPT split (explicitly INCLUDING the 4th term ln(1 + exp(-(bE+bU))/(K+1))):
    log_split_4 = bE + bU + sp.log(1 + 1 / K) + sp.log(1 + sp.exp(-(bE + bU)) / (K + 1))
    log_split_diff = sp.simplify(sp.logcombine(sp.log(tau_0_exp) - log_split_4, force=True))
    mfpt_ok = (
        (mfpt_diff_0 == 0) and (mfpt_diff_S == 0)
        and (mfpt_exp_diff == 0) and (log_split_diff == 0)
    )

    # Exact zero-mismatch dichotomy (bU = 0 => u = 1):
    # k0 * tau_0(bU=0) = exp(bE) * (K+1)/K + 1/K
    tau_0_zero_U = sp.simplify(k0 * tau_0.subs(bU, 0))
    # For any K >= 1, bE >= 0: ratio to K->inf limit (exp(bE)) is 1 + (1 + exp(-bE))/K <= 3 (at K=1, bE=0);
    # for large bE: ratio -> 1 + 1/K <= 2 (at K=1), and <= 1.5 for K >= 2.
    tau_0_zero_U_lim = sp.limit(tau_0_zero_U, K, sp.oo)
    zero_U_lim_ok = (sp.simplify(tau_0_zero_U_lim - sp.exp(bE)) == 0)

    # Exact nonzero-mismatch factorization at R = ell_pts: beta * Ups * ell_pts^theta = (beta*Ups)^(d/(d-theta)) * s_c^(-theta/(d-theta))
    bU_mosaic = sp.simplify(sp.powdenest(beta * Ups * ell_pts ** theta, force=True))
    bU_mosaic_expected = (beta * Ups) ** (d_dim / (d_dim - theta)) * s_c ** (-theta / (d_dim - theta))
    mosaic_barrier_diff = sp.simplify(sp.powsimp(sp.powdenest(bU_mosaic / bU_mosaic_expected, force=True), force=True) - 1)
    # Note: RFOT exponent alpha = theta / (d - theta) when psi = theta
    mosaic_barrier_ok = (mosaic_barrier_diff == 0)

    # Exact discrete-matrix verification in 80-dps Arb on multiple (K, beta*E_loc, beta*Ups*R^theta) points
    cases = [
        {"name": "zero_barrier_high_sc", "K": 100, "bE": "0.0", "bU": "2.0"},
        {"name": "zero_barrier_low_sc", "K": 2, "bE": "0.0", "bU": "6.0"},
        {"name": "hybrid_both_active", "K": 16, "bE": "3.5", "bU": "4.2"},
        {"name": "zero_mismatch_K1", "K": 1, "bE": "4.0", "bU": "0.0"},
        {"name": "zero_mismatch_K1000", "K": 1000, "bE": "4.0", "bU": "0.0"},
        {"name": "local_only_high_Eloc", "K": 50, "bE": "8.0", "bU": "0.0"},
    ]
    arb_results = []
    max_spec_err = arb(0)
    max_mfpt_err = arb(0)
    max_db_err = arb(0)
    max_zeroU_ratio_largeK = arb(0)

    for c in cases:
        Kv = arb(c["K"])
        bEv = arb(c["bE"])
        bUv = arb(c["bU"])
        av = (-bEv).exp()
        uv = (-bUv).exp()
        Zv = arb(1) + Kv * uv + av * uv
        pi0v = arb(1) / Zv
        pikv = uv / Zv
        piSv = av * uv / Zv
        db_err = abs(pi0v * av * uv - piSv) + abs(pikv * av - piSv) + abs(pi0v + Kv * pikv + piSv - arb(1))
        if db_err > max_db_err:
            max_db_err = db_err

        # Quadratic eigenvalues of -Q_red / k0
        trv = Kv + arb(1) + av + av * uv
        detv = av * Zv
        disc = (trv * trv - arb(4) * detv).sqrt()
        lam_fast = (trv + disc) / arb(2)
        lam_slow = arb(2) * detv / (trv + disc)  # cancellation-free Vieta form!
        # Residual of characteristic equation
        res_s = abs(lam_slow * lam_slow - trv * lam_slow + detv)
        res_f = abs(lam_fast * lam_fast - trv * lam_fast + detv)
        if res_s > max_spec_err:
            max_spec_err = res_s
        if res_f > max_spec_err:
            max_spec_err = res_f

        # Closed-form MFPT vs direct 2x2 substitution residual
        tau0v = ((Kv + arb(1)) / (Kv * av * uv)) + (arb(1) / Kv)
        tauSv = (arb(1) / (Kv * av * uv)) + (arb(1) / Kv)
        r0 = abs((-av * uv) * tau0v + (av * uv) * tauSv + arb(1))
        rS = abs(tau0v - (Kv + arb(1)) * tauSv + arb(1))
        if r0 > max_mfpt_err:
            max_mfpt_err = r0
        if rS > max_mfpt_err:
            max_mfpt_err = rS

        # Exact ratio to pure-local exp(bE) when bU == 0
        ratio_local = tau0v / bEv.exp()
        if c["bU"] == "0.0" and c["K"] >= 1 and ratio_local > max_zeroU_ratio_largeK:
            max_zeroU_ratio_largeK = ratio_local

        arb_results.append({
            "name": c["name"],
            "K": c["K"],
            "bE": float(bEv.mid()),
            "bU": float(bUv.mid()),
            "tau_esc_k0_arb": arb_str(tau0v, 24),
            "ln_tau_esc_k0_arb": arb_str(tau0v.log(), 24),
            "lambda_slow_over_k0_arb": arb_str(lam_slow, 24),
            "lambda_fast_over_k0_arb": arb_str(lam_fast, 24),
            "lambda_deg_over_k0_arb": arb_str(av, 24),
            "pi_0_arb": arb_str(pi0v, 24),
            "ratio_to_exp_bE": float(ratio_local.mid()),
        })

    # Verify exact mosaic sweep: E_loc = 0, d = 3, theta = 3/2, beta*Upsilon = 1.5, s_c decreasing
    # Using M = K + 1 = exp(s_c * ell_pts^d), i.e., K = exp(s_c * ell_pts^d) - 1 (K >= 1 iff s_c*ell_pts^d >= ln 2).
    mosaic_sweep = []
    d_v = arb(3)
    th_v = arb("1.5")
    bUps_v = arb("1.5")
    ln2 = arb(2).log()
    prev_ln = arb(-1)
    mosaic_monotone_ok = True
    max_split_err = arb(0)
    mosaic_domain_ok = True
    for sc_str in ["2.0", "1.0", "0.5", "0.25", "0.125"]:
        scv = arb(sc_str)
        ellv = (bUps_v / scv) ** (arb(1) / (d_v - th_v))
        bU_m = bUps_v * (ellv ** th_v)
        sc_vol = scv * (ellv ** d_v)
        if not (sc_vol >= ln2):
            mosaic_domain_ok = False
        Kp1_m = sc_vol.exp()
        Kv_m = Kp1_m - arb(1)
        tau_m = (Kp1_m / Kv_m) * bU_m.exp() + arb(1) / Kv_m
        ln_tau_m = tau_m.log()
        term3 = (arb(1) + arb(1) / Kv_m).log()
        term4 = (arb(1) + (-bU_m).exp() / Kp1_m).log()
        split_sum = bU_m + term3 + term4
        split_err = abs(ln_tau_m - split_sum)
        if split_err > max_split_err:
            max_split_err = split_err
        if not (ln_tau_m > prev_ln):
            mosaic_monotone_ok = False
        prev_ln = ln_tau_m
        mosaic_sweep.append({
            "s_c": float(scv.mid()),
            "ell_pts_arb": arb_str(ellv, 20),
            "K_arb": arb_str(Kv_m, 20),
            "bU_mosaic_arb": arb_str(bU_m, 20),
            "term_ln_1_plus_1_over_K_arb": arb_str(term3, 20),
            "term_ln_1_plus_exp_over_Kp1_arb": arb_str(term4, 20),
            "split_sum_arb": arb_str(split_sum, 20),
            "ln_tau_esc_k0_E0_arb": arb_str(ln_tau_m, 20),
            "split_err_upper": float(split_err.rad() + abs(split_err.mid())),
        })
    # Regression check: the 4th term at s_c = 2.0 is ~0.100207 (non-negligible, must not be omitted)
    omitted_term_sc2_ok = bool(arb(mosaic_sweep[0]["term_ln_1_plus_exp_over_Kp1_arb"]) > arb("0.1"))

    # Verify exact asymptotic bound: for bU=0 and all K>=1, bE>=0: tau0*k0 / exp(bE) <= 3
    # And as bE->inf at K>=1: tau0*k0 / exp(bE) -> 1 + 1/K <= 2
    zeroU_bound_ok = bool(max_zeroU_ratio_largeK <= arb(3))
    arb_ok = bool(
        max_db_err < arb("1e-75")
        and max_spec_err < arb("1e-70")
        and max_mfpt_err < arb("1e-75")
        and max_split_err < arb("1e-75")
        and zeroU_bound_ok
        and mosaic_monotone_ok
        and mosaic_domain_ok
        and omitted_term_sc2_ok
    )

    all_passed = bool(db_ok and mosaic_ok and spec_ok and mfpt_ok and zero_U_lim_ok and mosaic_barrier_ok and arb_ok)

    result = {
        "theorem": "T2_exact_two_channel_cavity_ctmc_and_dichotomy",
        "arb_dps": ctx.dps,
        "state_count_definition": "M = K + 1 = exp(s_c * R^d), so K = exp(s_c * R^d) - 1 unmatched liquid states (K >= 1 iff s_c * R^d >= ln 2)",
        "symbolic_checks": {
            "detailed_balance_0S": str(db_0S),
            "detailed_balance_kS": str(db_kS),
            "normalization_residual": str(pi_sum),
            "mosaic_balance_residual": str(mosaic_res),
            "mosaic_Kp1_times_u_minus_1": str(mosaic_Kp1_u_res),
            "charpoly_diff": str(charpoly_diff),
            "mfpt_tau0_closed_diff": str(mfpt_diff_0),
            "mfpt_tauS_closed_diff": str(mfpt_diff_S),
            "mfpt_tau0_exp_diff": str(mfpt_exp_diff),
            "log_split_4term_diff": str(log_split_diff),
            "zero_mismatch_formula": str(tau_0_zero_U),
            "zero_mismatch_large_K_limit": str(tau_0_zero_U_lim),
            "mosaic_barrier_diff": str(mosaic_barrier_diff),
            "passed": bool(db_ok and mosaic_ok and spec_ok and mfpt_ok and zero_U_lim_ok and mosaic_barrier_ok),
        },
        "zero_mismatch_max_ratio_over_exp_bE": float(max_zeroU_ratio_largeK.mid()),
        "zero_mismatch_analytic_supremum_Kge1_bEge0": 3.0,
        "zero_mismatch_analytic_supremum_Kge1_large_bE": 2.0,
        "zero_mismatch_analytic_supremum_Kge2_large_bE": 1.5,
        "max_db_err_upper": float(max_db_err.rad() + abs(max_db_err.mid())),
        "max_spec_err_upper": float(max_spec_err.rad() + abs(max_spec_err.mid())),
        "max_mfpt_err_upper": float(max_mfpt_err.rad() + abs(max_mfpt_err.mid())),
        "max_4term_split_err_upper": float(max_split_err.rad() + abs(max_split_err.mid())),
        "cases": arb_results,
        "mosaic_sweep_E_loc_zero_d3_theta1p5": mosaic_sweep,
        "passed": all_passed,
    }

    out = ROOT / "data" / "results_t2.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"T2 passed={all_passed} -> {out}")
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
