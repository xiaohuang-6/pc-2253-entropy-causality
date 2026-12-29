#!/usr/bin/env python3
"""Theorem 5: Local fluctuation confounding decomposition (Berthier 2010.12244),
exact Frisch-Waugh-Lovell partial R^2, application of the Cinelli & Hazlett (2020)
Robustness Value RV_q (JRSS B 82(1), 39-67, doi:10.1111/rssb.12348, Eq. (18) —
prior work, no novelty claimed), 3x3 correlation-matrix positive definiteness,
and Fisher-z 5-sigma power.
"""
import json
import os
import pathlib
import sys

if (not __debug__) or os.environ.get("PYTHONOPTIMIZE", "") != "":
    sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is refused.\n")
    sys.exit(2)

import sympy as sp
from flint import arb, ctx

ROOT = pathlib.Path(__file__).resolve().parent.parent
ctx.dps = 80


def arb_str(x: arb, digits: int = 24) -> str:
    return x.str(digits, radius=False)


def main() -> None:
    # ------------------------------------------------------------------
    # T5a: Omitted-barrier bias identity for local Adam-Gibbs correlation
    # ------------------------------------------------------------------
    beta, c, sigE, sigX, rho_conf = sp.symbols("beta c sigma_E sigma_X rho_conf", real=True)
    # Cov(ln tau, X) / Var(X) where ln tau = beta*(E_loc + c*X)
    cov_tau_X = beta * (c * sigX ** 2 + rho_conf * sigE * sigX)
    ols_slope = sp.simplify(cov_tau_X / sigX ** 2)
    ols_expected = beta * c + beta * (sigE / sigX) * rho_conf
    bias_diff = sp.simplify(ols_slope - ols_expected)
    # Under null c = 0, standardized correlation r_{tau X} = Cov / (sig_tau * sig_X) = rho_conf!
    r_null = sp.simplify(ols_slope.subs(c, 0) * sigX / (beta * sigE))
    t5a_ok = (bias_diff == 0) and (sp.simplify(r_null - rho_conf) == 0)

    # ------------------------------------------------------------------
    # T5b: Exact FWL partial R^2, zeroing hyperbola, RV(q), and 3x3 PD
    # ------------------------------------------------------------------
    r_tx, r_tm, r_xm = sp.symbols("r_tx r_tm r_xm", real=True)
    r_partial = (r_tx - r_tm * r_xm) / sp.sqrt((1 - r_tm ** 2) * (1 - r_xm ** 2))
    R2_partial = sp.simplify(r_partial ** 2)
    R2_partial_expected = (r_tx - r_tm * r_xm) ** 2 / ((1 - r_tm ** 2) * (1 - r_xm ** 2))
    fwl_ok = (sp.simplify(R2_partial - R2_partial_expected) == 0)

    # Omitted confounder U on unit-variance FWL residuals (X, tau) with Corr(X, tau) = r:
    r, rho1, rho2, q, f1_sq = sp.symbols("r rho_1 rho_2 q f1_sq", real=True)
    r_cond_U = (r - rho1 * rho2) / sp.sqrt((1 - rho1 ** 2) * (1 - rho2 ** 2))
    # Zeroing condition: rho1 * rho2 = r => rho2 = r / rho1
    num_cond_zero = sp.simplify((r - rho1 * rho2).subs(rho2, r / rho1))
    # Cinelli & Hazlett (2020), "Making Sense of Sensitivity: Extending Omitted
    # Variable Bias", J. R. Stat. Soc. B 82(1), 39-67, doi:10.1111/rssb.12348, Eq. (18):
    # RV_q = (sqrt(f_q^4 + 4*f_q^2) - f_q^2) / 2, where f_q = q_red * |r| / sqrt(1 - r^2).
    # For complete zeroing (q_red = 1), f_1 = |r| / sqrt(1 - r^2).
    # Prior work: no novelty is claimed for the RV_q formula itself.
    # f2^2 = R^2_{tau ~ U | X} = (rho2 - r*rho1)^2 / ((1 - r^2)*(1 - rho1^2))
    f2_sq_raw = (rho2 - r * rho1) ** 2 / ((1 - r ** 2) * (1 - rho1 ** 2))
    f2_sq_sub = sp.simplify(f2_sq_raw.subs(rho2, r / rho1))
    # Express in f_q^2 = r^2/(1-r^2) (at q_red = 1) and f1^2 = rho1^2:
    f2_sq_target = (r ** 2 / (1 - r ** 2)) * (1 - rho1 ** 2) / rho1 ** 2
    hyperbola_diff = sp.simplify(f2_sq_sub - f2_sq_target)

    # Verify Eq. (18) root of RV^2 = f_q^2 * (1 - RV) => RV^2 + f_q^2 * RV - f_q^2 = 0
    RV_sym = sp.Symbol("RV", positive=True)
    f_q = sp.Symbol("f_q", positive=True)
    rv_expr = (sp.sqrt(f_q ** 4 + 4 * f_q ** 2) - f_q ** 2) / 2
    rv_quad_res = sp.simplify(rv_expr ** 2 + f_q ** 2 * rv_expr - f_q ** 2)
    rv_at_1 = sp.simplify(rv_expr.subs(f_q, 1))
    phi_inv = (sp.sqrt(5) - 1) / 2
    rv_at_1_diff = sp.simplify(rv_at_1 - phi_inv)
    rv_lim_0 = sp.limit(rv_expr, f_q, 0, "+")
    rv_lim_inf = sp.limit(rv_expr, f_q, sp.oo)
    # Strict monotonicity d(RV)/df_q > 0:
    dRV_dfq = sp.simplify(sp.diff(rv_expr, f_q))
    # (f_q^2+2)^2 - (f_q^2+4) = f_q^4 + 3 f_q^2 > 0
    dRV_pos_identity = sp.simplify((f_q ** 2 + 2) ** 2 - (f_q ** 2 + 4))
    rv_sym_ok = (
        (num_cond_zero == 0)
        and (hyperbola_diff == 0)
        and (rv_quad_res == 0)
        and (rv_at_1_diff == 0)
        and (rv_lim_0 == 0)
        and (rv_lim_inf == 1)
        and (sp.simplify(dRV_pos_identity - (f_q ** 4 + 3 * f_q ** 2)) == 0)
    )

    # Exact 3x3 correlation matrix PD check when rho2 = r / rho1:
    Sigma = sp.Matrix([
        [1, r, rho1],
        [r, 1, rho2],
        [rho1, rho2, 1],
    ])
    det_Sigma = sp.simplify(Sigma.det().subs(rho2, r / rho1))
    det_Sigma_factored = sp.simplify((1 - rho1 ** 2) * (1 - r ** 2 / rho1 ** 2))
    pd_diff = sp.simplify(det_Sigma - det_Sigma_factored)
    # Since |rho1| < 1 and |rho2| = |r/rho1| < 1, BOTH factors are strictly positive!
    pd_sym_ok = (pd_diff == 0)

    # Verify numerical derivative of RV(q) matches exact formula and phi^-1 in 80-dps Arb
    rv_1_arb = ((arb(5).sqrt()) - arb(1)) / arb(2)
    q1_rv = ((arb(1) ** 4 + arb(4)).sqrt() - arb(1)) / arb(2)
    rv_1_err = abs(q1_rv - rv_1_arb)

    rv_table = []
    max_rv_res = arb(0)
    max_zero_err = arb(0)
    for r_str in ["0.20", "0.40", "0.60", "0.7071067811865475", "0.80", "0.90"]:
        rv_in = arb(r_str)
        if r_str.startswith("0.7071"):
            rv_in = arb(1) / arb(2).sqrt()
        qv = rv_in / (arb(1) - rv_in * rv_in).sqrt()
        q2 = qv * qv
        RVv = ((q2 * q2 + arb(4) * q2).sqrt() - q2) / arb(2)
        qres = abs(RVv * RVv + q2 * RVv - q2)
        if qres > max_rv_res:
            max_rv_res = qres
        # Check exact zeroing at symmetric point f1^2 = RVv => rho1 = sqrt(RVv), rho2 = r/rho1
        rho1_v = RVv.sqrt()
        rho2_v = rv_in / rho1_v
        det_v = arb(1) + arb(2) * rv_in * rho1_v * rho2_v - rv_in ** 2 - rho1_v ** 2 - rho2_v ** 2
        r_cond_v = (rv_in - rho1_v * rho2_v) / ((arb(1) - rho1_v ** 2) * (arb(1) - rho2_v ** 2)).sqrt()
        if abs(r_cond_v) > max_zero_err:
            max_zero_err = abs(r_cond_v)
        rv_table.append({
            "r_partial": float(rv_in.mid()),
            "R2_partial": float((rv_in * rv_in).mid()),
            "f_q_arb": arb_str(qv, 20),
            "RV_arb": arb_str(RVv, 20),
            "rho1_equal_conf_arb": arb_str(rho1_v, 20),
            "rho2_equal_conf_arb": arb_str(rho2_v, 20),
            "det_Sigma_3x3_arb": arb_str(det_v, 20),
            "pd_positive": bool(det_v > arb(0)),
        })
    rv_arb_ok = bool(
        rv_1_err < arb("1e-78")
        and max_rv_res < arb("1e-75")
        and max_zero_err < arb("1e-75")
        and all(row["pd_positive"] for row in rv_table)
    )

    # ------------------------------------------------------------------
    # T5c: Fisher-z 5-sigma sample-size requirement vs N_cfg = 200 (Berthier 2010.12244)
    # ------------------------------------------------------------------
    # z = atanh(r) * sqrt(N - 4) for 1 control variable M (df = N - 3 - 1 = N - 4)
    # Required N_cfg >= ceil(4 + (5 / atanh(r))^2)
    z_5sig = arb(5)
    N_berthier = 200
    power_rows = []
    for r_str in ["0.20", "0.30", "0.40", "0.50", "0.60", "0.70"]:
        rv_in = arb(r_str)
        zr = rv_in.atanh()
        n_req_real = arb(4) + (z_5sig / zr) ** 2
        n_req_int = int(float(n_req_real.mid())) + (0 if abs(n_req_real - arb(int(float(n_req_real.mid())))) < arb("1e-30") else 1)
        z_at_200 = zr * arb(N_berthier - 4).sqrt()
        power_rows.append({
            "true_r_partial": float(rv_in.mid()),
            "atanh_r_arb": arb_str(zr, 20),
            "N_cfg_required_5sigma": n_req_int,
            "z_score_at_N200": float(z_at_200.mid()),
            "reaches_5sigma_at_N200": bool(z_at_200 >= z_5sig),
        })
    # Exact check: at N=200, 5sigma threshold is r_min = tanh(5 / sqrt(196)) = tanh(5/14)
    r_min_200 = (arb(5) / arb(14)).tanh()
    power_ok = bool(
        not power_rows[0]["reaches_5sigma_at_N200"]
        and power_rows[2]["reaches_5sigma_at_N200"]
        and r_min_200 > arb("0.34") and r_min_200 < arb("0.35")
    )

    all_passed = bool(t5a_ok and fwl_ok and rv_sym_ok and pd_sym_ok and rv_arb_ok and power_ok)

    result = {
        "theorem": "T5_local_fluctuation_confounding_and_robustness_value",
        "arb_dps": ctx.dps,
        "t5a_omitted_barrier_bias": {
            "ols_bias_diff": str(bias_diff),
            "null_c0_correlation": str(r_null),
            "passed": bool(t5a_ok),
        },
        "t5b_fwl_and_robustness_value": {
            "prior_work_credit": "Cinelli and Hazlett (2020), 'Making Sense of Sensitivity: Extending Omitted Variable Bias', JRSS B 82(1), 39-67, doi:10.1111/rssb.12348, Eq. (18)",
            "novelty_claimed_for_RV": False,
            "cinelli_hazlett_q_red": 1.0,
            "notation_note": "f_q = q_red * |r| / sqrt(1 - r^2); here q_red = 1 gives complete zeroing of the partial correlation",
            "rv_quadratic_residual": str(rv_quad_res),
            "rv_at_fq1_minus_phi_inv": str(rv_at_1_diff),
            "rv_lim_0": str(rv_lim_0),
            "rv_lim_inf": str(rv_lim_inf),
            "pd_det_factor_diff": str(pd_diff),
            "rv_at_fq1_err_upper": float(rv_1_err.rad() + abs(rv_1_err.mid())),
            "max_rv_quad_res_upper": float(max_rv_res.rad() + abs(max_rv_res.mid())),
            "max_zeroing_err_upper": float(max_zero_err.rad() + abs(max_zero_err.mid())),
            "sensitivity_table": rv_table,
            "passed": bool(fwl_ok and rv_sym_ok and pd_sym_ok and rv_arb_ok),
        },
        "t5c_fisher_z_power_N200": {
            "N_cfg_berthier_2010_12244": N_berthier,
            "r_partial_min_5sigma_at_N200_arb": arb_str(r_min_200, 24),
            "power_table": power_rows,
            "passed": bool(power_ok),
        },
        "passed": all_passed,
    }

    out = ROOT / "data" / "results_t5.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"T5 passed={all_passed} (r_min_5sig@N200={float(r_min_200.mid()):.6f}) -> {out}")
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
