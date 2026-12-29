#!/usr/bin/env python3
"""Theorem 3: Purely kinetic 1D East-model spurious generalized Adam-Gibbs law
and exact T-jump excess-barrier discriminator (RFOT vs local gap vs parabolic).
"""
import json
import os
import pathlib
import sys

if (not __debug__) or os.environ.get("PYTHONOPTIMIZE", "") != "":
    sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is refused.\n")
    sys.exit(2)

import numpy as np
import sympy as sp
from flint import arb, ctx

ROOT = pathlib.Path(__file__).resolve().parent.parent
ctx.dps = 80


def arb_str(x: arb, digits: int = 24) -> str:
    return x.str(digits, radius=False)


def ols_r2(x: np.ndarray, y: np.ndarray):
    xm = x - x.mean()
    ym = y - y.mean()
    slope = float(np.dot(xm, ym) / np.dot(xm, xm))
    intercept = float(y.mean() - slope * x.mean())
    yhat = slope * x + intercept
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum(ym ** 2))
    r2 = 1.0 - ss_res / ss_tot
    return r2, slope, intercept


def ols_no_intercept_r2(x: np.ndarray, y: np.ndarray):
    slope = float(np.dot(x, y) / np.dot(x, x))
    yhat = slope * x
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    return r2, slope


def fit_best_alpha(sc_vals: np.ndarray, beta_vals: np.ndarray, ln_tau: np.ndarray):
    # Ozawa et al. (arXiv:1905.08179v2) Eq. (4): ln(tau/tau0) = C / (T * s_c^alpha) = C * beta / s_c^alpha
    best = (-1.0, None, None, None)
    best_noint = (-1.0, None, None)
    for k in range(5, 251):
        a = k * 0.01
        x = beta_vals / (sc_vals ** a)
        r2, sl, ic = ols_r2(x, ln_tau)
        if r2 > best[0]:
            best = (r2, a, sl, ic)
        r2_ni, sl_ni = ols_no_intercept_r2(x, ln_tau)
        if r2_ni > best_noint[0]:
            best_noint = (r2_ni, a, sl_ni)
    return best, best_noint


def main() -> None:
    # ------------------------------------------------------------------
    # T3a: Exact 1D East model thermodynamics & asymptotic alpha_eff(beta)
    # ------------------------------------------------------------------
    beta, J = sp.symbols("beta J", positive=True)
    Z1 = 1 + sp.exp(-beta)
    f_beta = sp.log(Z1)  # -beta * f
    p_ex = sp.exp(-beta) / Z1
    # s_c(beta) = -df/dT = ln(1 + e^-beta) + beta * e^-beta / (1 + e^-beta)
    s_c = sp.simplify(sp.log(Z1) + beta * p_ex)
    Ts_c = sp.simplify(s_c / beta)
    # Verify thermodynamic identity: s_c = f_beta - beta * df_beta/dbeta
    s_c_thermo = sp.simplify(f_beta - beta * sp.diff(f_beta, beta))
    thermo_diff = sp.simplify(s_c - s_c_thermo)

    # Exact leading East scaling (Aldous-Diaconis / Cancrini-Martinelli):
    # ln(tau_East / tau_0) = beta^2 / (2 ln 2)
    c_east = 1 / (2 * sp.log(2))
    ln_tau_east = c_east * beta ** 2
    B_east = sp.simplify(ln_tau_east / beta)  # T * ln(tau/tau0) = c_east * beta
    # Exact effective generalized Adam-Gibbs exponent for Ozawa et al. Eq. (4):
    # ln(tau/tau0) = C / (T * s_c^alpha) <=> ln(T * ln(tau/tau0)) = ln C + alpha * ln(1/s_c)
    # => alpha_eff = d ln(B_east) / d ln(1 / s_c)
    dlnB = sp.diff(sp.log(B_east), beta)
    dlnInvSc = sp.diff(-sp.log(s_c), beta)
    alpha_eff_sym = sp.simplify(dlnB / dlnInvSc)
    # Exact large-beta limit: beta * alpha_eff -> 1 => alpha_eff ~ 1/beta -> 0+
    lim_beta_alpha = sp.limit(beta * alpha_eff_sym, beta, sp.oo)
    lim_alpha_zero = sp.limit(alpha_eff_sym, beta, sp.oo)
    east_sym_ok = (thermo_diff == 0) and (lim_beta_alpha == 1) and (lim_alpha_zero == 0)

    # Evaluate alpha_eff(beta) in 80-dps Arb across windows & check OLS R^2 on 9-decade Ozawa window
    ln2 = arb(2).log()
    c_east_arb = arb(1) / (arb(2) * ln2)
    ln10 = arb(10).log()

    # Window 1: tau/tau0 in [10^3, 10^12] (exact 9-decade span of Ozawa et al. 1905.08179)
    b_lo_9 = (arb(3) * ln10 / c_east_arb).sqrt()
    b_hi_9 = (arb(12) * ln10 / c_east_arb).sqrt()
    # Window 2: tau/tau0 in [10^12, 10^30] (deep asymptotic test)
    b_hi_30 = (arb(30) * ln10 / c_east_arb).sqrt()
    # Window 3: simulation-like window [10^1, 10^5]
    b_lo_sim = (arb(1) * ln10 / c_east_arb).sqrt()
    b_hi_sim = (arb(5) * ln10 / c_east_arb).sqrt()

    def east_sc_arb(bv: arb) -> arb:
        eb = (-bv).exp()
        return (arb(1) + eb).log() + bv * eb / (arb(1) + eb)

    def east_alpha_eff_arb(bv: arb) -> arb:
        eb = (-bv).exp()
        scv = (arb(1) + eb).log() + bv * eb / (arb(1) + eb)
        dsc_db = -bv * eb / ((arb(1) + eb) ** 2)
        dln_inv_sc = -dsc_db / scv
        return (arb(1) / bv) / dln_inv_sc

    def eval_window(b_a: arb, b_b: arb, n: int = 81):
        bs = [b_a + (b_b - b_a) * arb(i) / arb(n - 1) for i in range(n)]
        b_np = np.array([float(bv.mid()) for bv in bs], dtype=np.float64)
        sc_np = np.array([float(east_sc_arb(bv).mid()) for bv in bs], dtype=np.float64)
        lt_np = np.array([float((c_east_arb * bv * bv).mid()) for bv in bs], dtype=np.float64)
        r2_ag1, _, _ = ols_r2(b_np / sc_np, lt_np)
        (r2_best, a_best, sl_best, ic_best), (r2_ni, a_ni, sl_ni) = fit_best_alpha(sc_np, b_np, lt_np)
        return {
            "beta_range": [float(b_a.mid()), float(b_b.mid())],
            "log10_tau_range": [
                float((c_east_arb * b_a * b_a / ln10).mid()),
                float((c_east_arb * b_b * b_b / ln10).mid()),
            ],
            "alpha_eff_start_arb": arb_str(east_alpha_eff_arb(b_a), 20),
            "alpha_eff_end_arb": arb_str(east_alpha_eff_arb(b_b), 20),
            "r2_adam_gibbs_alpha1": r2_ag1,
            "best_generalized_alpha": round(a_best, 4),
            "r2_best_generalized": r2_best,
            "best_slope": sl_best,
            "best_intercept": ic_best,
            "best_slope_positive": bool(sl_best > 0),
            "no_intercept_best_alpha": round(a_ni, 4),
            "no_intercept_r2_best": r2_ni,
            "no_intercept_slope_positive": bool(sl_ni > 0),
        }

    w_sim = eval_window(b_lo_sim, b_hi_sim)
    w_9dec = eval_window(b_lo_9, b_hi_9)
    w_deep = eval_window(b_hi_9, b_hi_30)
    # Also check strict decrease of alpha_eff across windows (falsification signature!)
    east_arb_ok = bool(
        w_9dec["r2_best_generalized"] > 0.9999
        and w_9dec["best_generalized_alpha"] < 1.0
        and float(w_deep["alpha_eff_end_arb"]) < float(w_9dec["alpha_eff_end_arb"]) < float(w_sim["alpha_eff_end_arb"])
        and w_9dec["best_slope_positive"]
    )

    # ------------------------------------------------------------------
    # T3b: Exact T-jump excess-barrier ratio R_E(T) & ASEER integral
    # ------------------------------------------------------------------
    T, TK, T0, s0, dCp, A_rfot, a_exp, E0, gam, g_dos, Eg = sp.symbols(
        "T T_K T_0 s_0 Delta_Cp A alpha E_0 gamma g E_g", positive=True
    )
    # 1. ASEER power-law excitation DOS integral: int_{Eg}^{inf} g (E - Eg)^gamma exp(-beta E) dE
    # Substitute u = beta*(E - Eg) => g * T^(gamma+1) * Gamma(gamma+1) * exp(-Eg/T)
    y_u = sp.Symbol("y_u", positive=True)
    dos_int = sp.integrate(g_dos * (y_u / beta) ** gam * sp.exp(-beta * Eg - y_u) / beta, (y_u, 0, sp.oo))
    dos_expected = g_dos * sp.gamma(gam + 1) * beta ** (-(gam + 1)) * sp.exp(-beta * Eg)
    dos_diff = sp.simplify(dos_int - dos_expected)

    # General T-jump identity: R_E(T) = (E_app - E_iso) / E_iso = -T * E_iso'(T) / E_iso(T)
    E_iso_fn = sp.Function("E_iso")(T)
    ln_tau_gen = E_iso_fn / T
    E_app_gen = sp.simplify(-T ** 2 * sp.diff(ln_tau_gen, T))
    R_E_gen = sp.simplify((E_app_gen - E_iso_fn) / E_iso_fn)
    R_E_expected = -T * sp.diff(sp.log(E_iso_fn), T)
    R_E_id_ok = (sp.simplify(R_E_gen - R_E_expected) == 0)

    # Case 1: Arrhenius
    R_E_arr = sp.simplify((-T * sp.diff(sp.log(E0), T)))
    # Case 2: RFOT hyperbolic s_c = s0 * (1 - TK/T), E_iso = A / s_c^alpha
    sc_hyp = s0 * (1 - TK / T)
    E_iso_hyp = A_rfot / sc_hyp ** a_exp
    R_E_hyp = sp.simplify(-T * sp.diff(sp.log(E_iso_hyp), T))
    R_E_hyp_expected = a_exp * TK / (T - TK)
    # Case 3: RFOT constant Delta C_p: s_c = dCp * ln(T/TK), E_iso = A / s_c^alpha
    sc_log = dCp * sp.log(T / TK)
    E_iso_log = A_rfot / sc_log ** a_exp
    R_E_log = sp.simplify(-T * sp.diff(sp.log(E_iso_log), T))
    R_E_log_expected = a_exp / sp.log(T / TK)
    # Case 4: Parabolic law ln(tau/tau0) = J^2 (1/T - 1/T0)^2 => E_iso = J^2 (1/T - 1/T0)^2 * T
    E_iso_par = J ** 2 * T * (1 / T - 1 / T0) ** 2
    R_E_par = sp.simplify(-T * sp.diff(sp.log(E_iso_par), T))
    R_E_par_expected = (T0 + T) / (T0 - T)

    re_cases_ok = (
        (R_E_arr == 0)
        and (sp.simplify(R_E_hyp - R_E_hyp_expected) == 0)
        and (sp.simplify(R_E_log - R_E_log_expected) == 0)
        and (sp.simplify(R_E_par - R_E_par_expected) == 0)
        and (dos_diff == 0)
    )

    # Exact Tg/TK consistency bounds for Ozawa et al. 1905.08179 Fig. 8 liquids (m = 35, 48, 53, 78, 104)
    # With m_min = log10(tau_g / tau_0) = 16 and alpha = 0.55 (mid of 0.5-0.6)
    m_min = arb(16)
    alpha_mid = arb("0.55")
    liquids = [
        ("1-propanol", 35),
        ("propylene glycol", 48),
        ("glycerol", 53),
        ("OTP", 78),
        ("PC", 104),
    ]
    liq_rows = []
    ordering_ok = True
    for name, m_val in liquids:
        w = arb(m_val) / m_min - arb(1)
        ratio_hyp = arb(1) + alpha_mid / w
        ratio_log = (alpha_mid / w).exp()
        ratio_hyp_a1 = arb(1) + arb(1) / w
        ratio_log_a1 = (arb(1) / w).exp()
        if not (ratio_log > ratio_hyp > arb(1) and ratio_log_a1 > ratio_hyp_a1 > ratio_hyp):
            ordering_ok = False
        liq_rows.append({
            "liquid": name,
            "m_1905_fig8": m_val,
            "R_E_required": float(w.mid()),
            "Tg_over_TK_hyp_alpha0p55": float(ratio_hyp.mid()),
            "Tg_over_TK_const_dCp_alpha0p55": float(ratio_log.mid()),
            "Tg_over_TK_hyp_alpha1": float(ratio_hyp_a1.mid()),
            "Tg_over_TK_const_dCp_alpha1": float(ratio_log_a1.mid()),
            "parabolic_T0_over_Tg": float(((w + arb(1)) / (w - arb(1))).mid()) if w > arb(1) else None,
        })

    # Verify ASEER power-law gamma = 2.7 (2405.00788) Gamma(3.7) in Arb
    gam_aseer = arb("2.7")
    gamma_val = (gam_aseer + arb(1)).gamma()
    gamma_rec = (gam_aseer + arb(1)) * gam_aseer.gamma()  # wait: Gamma(z+1) = z*Gamma(z)
    gamma_rec_expected = gam_aseer * gam_aseer.gamma()
    gamma_err = abs(gamma_val - gamma_rec_expected)
    aseer_arb_ok = bool(gamma_err < arb("1e-75"))

    all_passed = bool(east_sym_ok and east_arb_ok and R_E_id_ok and re_cases_ok and ordering_ok and aseer_arb_ok)

    result = {
        "theorem": "T3_east_model_spurious_ag_and_tjump_discriminator",
        "arb_dps": ctx.dps,
        "t3a_east_model": {
            "ozawa_eq4_formula": "ln(tau/tau0) = C / (T * s_c^alpha) (with free ln tau0 intercept; no-intercept fixed-tau0 sensitivity also reported)",
            "thermo_identity_diff": str(thermo_diff),
            "alpha_eff_definition": "d ln(T ln(tau/tau0)) / d ln(1 / s_c)",
            "alpha_eff_symbolic": str(alpha_eff_sym),
            "limit_beta_times_alpha_eff": str(lim_beta_alpha),
            "limit_alpha_eff_beta_inf": str(lim_alpha_zero),
            "window_sim_1e1_1e5": w_sim,
            "window_ozawa_9dec_1e3_1e12": w_9dec,
            "window_deep_1e12_1e30": w_deep,
            "passed": bool(east_sym_ok and east_arb_ok),
        },
        "t3b_tjump_excess_barrier": {
            "aseer_dos_integral_diff": str(dos_diff),
            "aseer_gamma_3p7_arb": arb_str(gamma_val, 24),
            "aseer_gamma_recurrence_err_upper": float(gamma_err.rad() + abs(gamma_err.mid())),
            "R_E_general_identity_ok": bool(R_E_id_ok),
            "R_E_arrhenius": str(R_E_arr),
            "R_E_rfot_hyperbolic": str(R_E_hyp),
            "R_E_rfot_const_dCp": str(R_E_log),
            "R_E_parabolic": str(R_E_par),
            "m_min_assumed": 16.0,
            "alpha_mid_1905": 0.55,
            "molecular_liquids_table": liq_rows,
            "strict_ordering_exp_gt_linear": bool(ordering_ok),
            "passed": bool(R_E_id_ok and re_cases_ok and ordering_ok and aseer_arb_ok),
        },
        "passed": all_passed,
    }

    out = ROOT / "data" / "results_t3.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"T3 passed={all_passed} (9-dec R2={w_9dec['r2_best_generalized']:.6f}, alpha={w_9dec['best_generalized_alpha']}) -> {out}")
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
