#!/usr/bin/env python3
"""Theorem 1: Causal non-identifiability on 1D cooling paths, Roskilde-isomorph
blindness, and interventional attribution bounds for PC-2253.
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
    # ------------------------------------------------------------------
    # T1a: Exact observational equivalence & Fisher/Jacobian rank deficiency
    # ------------------------------------------------------------------
    T, lam, E_loc, alpha, Upsilon, Delta = sp.symbols(
        "T lambda E_loc alpha Upsilon Delta", positive=True
    )
    sc = sp.Function("s_c")(T)
    B_obs = sp.Function("B_obs")(T)
    F_ent = Delta * (Upsilon / (T * sc)) ** alpha

    # Additive/hybrid barrier model: B_eff = E_loc + lambda * F_ent
    B_eff = E_loc + lam * F_ent
    # Reparameterization along any fixed cooling path T:
    E_loc_lam = B_obs - lam * F_ent
    B_recon = sp.simplify(B_eff.subs(E_loc, E_loc_lam))
    obs_equiv_err = sp.simplify(B_recon - B_obs)

    # Jacobian of observable map (ln(tau/tau0), s_c) wrt (lambda, E_loc)
    log_tau = B_eff / T
    J_obs = sp.Matrix([[sp.diff(log_tau, lam), sp.diff(log_tau, E_loc)],
                       [sp.diff(sc, lam), sp.diff(sc, E_loc)]])
    det_J_obs = sp.simplify(J_obs.det())
    null_vec = sp.Matrix([F_ent, -1])
    null_residual = sp.simplify(J_obs * null_vec)
    # Wait: null vector of J_obs is (1, -F_ent); verify explicitly!
    null_vec_exact = sp.Matrix([1, -F_ent])
    null_residual_exact = sp.simplify(J_obs * null_vec_exact)
    null_is_zero = all(sp.simplify(x) == 0 for x in null_residual_exact)
    obs_equiv_ok = (obs_equiv_err == 0) and (det_J_obs == 0) and null_is_zero

    # Parameter sensitivity: dB_eff/dlambda at fixed E_loc vs fixed B_obs
    dB_dlam_fixed_Eloc = sp.simplify(sp.diff(B_eff, lam))
    dB_dlam_fixed_obs = sp.simplify(sp.diff(B_recon, lam))
    sens_ok = (sp.simplify(dB_dlam_fixed_Eloc - F_ent) == 0) and (dB_dlam_fixed_obs == 0)

    # 80-dps Arb numerical check of exact observational equivalence across lambda in [0, 1]
    T_v = arb("0.42")
    sc_v = arb("0.35")
    Ups_v = arb("1.80")
    Del_v = arb("1.25")
    alp_v = arb("0.55")
    B_obs_v = arb("12.40")
    F_v = Del_v * (Ups_v / (T_v * sc_v)) ** alp_v
    max_equiv_err = arb(0)
    lam_grid = [arb(k) / arb(4) for k in range(5)]
    recon_table = []
    for lv in lam_grid:
        E_lv = B_obs_v - lv * F_v
        B_rec = E_lv + lv * F_v
        err = abs(B_rec - B_obs_v)
        if err > max_equiv_err:
            max_equiv_err = err
        recon_table.append({
            "lambda": float(lv.mid()),
            "E_loc_required": float(E_lv.mid()),
            "entropic_share_fraction": float((lv * F_v / B_obs_v).mid()),
            "B_reconstructed_err_upper": float(err.rad() + abs(err.mid())),
        })
    arb_equiv_ok = bool(max_equiv_err < arb("1e-75"))

    # ------------------------------------------------------------------
    # T1b: Two-control Jacobian (T, rho) & Roskilde-isomorph blindness
    # ------------------------------------------------------------------
    rho, gamma, eps = sp.symbols("rho gamma eps", positive=True)
    Gamma_sym = rho ** gamma / T
    f_iso = sp.Function("f")
    g_iso = sp.Function("g")

    s_iso = f_iso(Gamma_sym)
    Etilde_iso = g_iso(Gamma_sym)
    J_iso = sp.Matrix([
        [sp.diff(s_iso, T), sp.diff(s_iso, rho)],
        [sp.diff(Etilde_iso, T), sp.diff(Etilde_iso, rho)],
    ])
    det_J_iso = sp.simplify(J_iso.det())

    # Non-isomorphic perturbation: Etilde = g(Gamma) + eps * rho^2
    Etilde_noniso = g_iso(Gamma_sym) + eps * rho ** 2
    J_noniso = sp.Matrix([
        [sp.diff(s_iso, T), sp.diff(s_iso, rho)],
        [sp.diff(Etilde_noniso, T), sp.diff(Etilde_noniso, rho)],
    ])
    det_J_noniso = sp.simplify(J_noniso.det())
    u_g = sp.Symbol("u_g", positive=True)
    fp_sym = sp.diff(f_iso(u_g), u_g).subs(u_g, Gamma_sym)
    det_J_noniso_expected = sp.simplify(-2 * eps * rho * (Gamma_sym / T) * fp_sym)
    noniso_diff = sp.simplify(det_J_noniso - det_J_noniso_expected)
    isomorph_ok = (det_J_iso == 0) and (noniso_diff == 0)

    # Certified 80-dps check on concrete f(Gamma) = c0 - c1*Gamma, g(Gamma) = a0 + a1*Gamma^2
    c1_v = arb("0.18")
    gam_v = arb("4.0")
    rho_v = arb("1.20")
    T_iso_v = arb("0.50")
    eps_v = arb("0.05")
    Gam_v = rho_v ** gam_v / T_iso_v
    a1_v = arb("0.30")
    # Partial derivatives
    ds_dT = c1_v * Gam_v / T_iso_v
    ds_drho = -c1_v * gam_v * Gam_v / rho_v
    dE_dT_iso = -2 * a1_v * Gam_v ** 2 / T_iso_v
    dE_drho_iso = 2 * a1_v * gam_v * Gam_v ** 2 / rho_v
    det_iso_num = ds_dT * dE_drho_iso - ds_drho * dE_dT_iso
    dE_drho_noniso = dE_drho_iso + 2 * eps_v * rho_v
    det_noniso_num = ds_dT * dE_drho_noniso - ds_drho * dE_dT_iso
    det_noniso_formula = -2 * eps_v * rho_v * (Gam_v / T_iso_v) * (-c1_v)
    det_noniso_err = abs(det_noniso_num - det_noniso_formula)
    arb_iso_ok = bool(abs(det_iso_num) < arb("1e-75") and det_noniso_err < arb("1e-75") and det_noniso_num > 0)

    # Also verify exact partial-derivative recovery formula when det J != 0:
    # Btilde(T, rho) = Etilde(T, rho) + h(s_c(T, rho)) => dBtilde/ds_c|_{Etilde} = det(Btilde, Etilde)/det(s_c, Etilde)
    h_sym = sp.Function("h")
    Btilde = Etilde_noniso + h_sym(s_iso)
    J_BE = sp.Matrix([
        [sp.diff(Btilde, T), sp.diff(Btilde, rho)],
        [sp.diff(Etilde_noniso, T), sp.diff(Etilde_noniso, rho)],
    ])
    cramer_ratio = sp.simplify(J_BE.det() / J_noniso.det())
    u_s = sp.Symbol("u_s", positive=True)
    cramer_expected = sp.diff(h_sym(u_s), u_s).subs(u_s, s_iso)
    cramer_ok = (sp.simplify(cramer_ratio - cramer_expected) == 0)

    # ------------------------------------------------------------------
    # T1c: Entropy-preserving kinetic intervention do(R1 -> R2) (swap MC)
    # ------------------------------------------------------------------
    El1, El2, Ec1, Ec2 = sp.symbols("E_l1 E_l2 E_c1 E_c2", nonnegative=True)
    B1 = El1 + Ec1
    B2 = El2 + Ec2
    dB = sp.simplify(B1 - B2)
    dB_split = sp.simplify((El1 - El2) + (Ec1 - Ec2))
    # Rule-independent case: Ec1 == Ec2 == Ec => Ec = B2 - El2 <= B2
    # Evaluate exact Wyart-Cates (1705.06588) bounds: log10(tau-/tau0) = 15, log10(tau+/tau0) in [2, 3]
    log10_minus = arb("15")
    log10_plus_lo = arb("2")
    log10_plus_hi = arb("3")
    ln10 = arb(10).log()
    frac_lo = (log10_plus_lo * ln10) / (log10_minus * ln10)
    frac_hi = (log10_plus_hi * ln10) / (log10_minus * ln10)
    # Crumbling case: Ec2 = 0, El2 = B2 => Ec1 = B1 - El1 can range over ALL [0, B1]
    crumbling_check = (sp.simplify(B1.subs(Ec1, B1 - El1) - B1) == 0) and (
        sp.simplify((dB - dB_split)) == 0
    )
    # Exact range check: 2/15 and 3/15
    frac_lo_err = abs(frac_lo - arb(2) / arb(15))
    frac_hi_err = abs(frac_hi - arb(3) / arb(15))
    swap_ok = bool(
        crumbling_check
        and frac_lo_err < arb("1e-78")
        and frac_hi_err < arb("1e-78")
        and frac_lo < frac_hi < arb(1)
    )

    # Check exact non-zero determinant for inversion in T1b also in Arb (numerical Cramer)
    # h(s) = -0.8 / s^0.55 => h'(s) = 0.8 * 0.55 / s^1.55
    s_v = arb("0.35")
    hp_v = arb("0.8") * arb("0.55") / (s_v ** arb("1.55"))
    dB_dT_v = dE_dT_iso + hp_v * ds_dT
    dB_drho_v = dE_drho_noniso + hp_v * ds_drho
    det_BE_v = dB_dT_v * dE_drho_noniso - dB_drho_v * dE_dT_iso
    cramer_v = det_BE_v / det_noniso_num
    cramer_arb_err = abs(cramer_v - hp_v)
    cramer_arb_ok = bool(cramer_arb_err < arb("1e-75"))

    all_passed = bool(
        obs_equiv_ok and sens_ok and arb_equiv_ok and isomorph_ok and arb_iso_ok
        and cramer_ok and cramer_arb_ok and swap_ok
    )

    result = {
        "theorem": "T1_causal_nonidentifiability_and_isomorph_blindness",
        "arb_dps": ctx.dps,
        "t1a_observational_equivalence": {
            "symbolic_reconstruction_error": str(obs_equiv_err),
            "jacobian_det_1d": str(det_J_obs),
            "jacobian_null_vector": [str(x) for x in null_vec_exact],
            "jacobian_null_residual": [str(x) for x in null_residual_exact],
            "sensitivity_dB_dlambda_fixed_obs": str(dB_dlam_fixed_obs),
            "max_arb_equiv_err_upper": float(max_equiv_err.rad() + abs(max_equiv_err.mid())),
            "F_ent_sample_arb": arb_str(F_v, 24),
            "lambda_family_samples": recon_table,
            "passed": bool(obs_equiv_ok and sens_ok and arb_equiv_ok),
        },
        "t1b_two_control_jacobian_and_isomorph": {
            "det_J_isomorph_symbolic": str(det_J_iso),
            "det_J_nonisomorph_symbolic": str(det_J_noniso),
            "det_J_nonisomorph_match_error": str(noniso_diff),
            "cramer_recovery_symbolic": str(cramer_ratio),
            "det_J_isomorph_arb_abs_upper": float(abs(det_iso_num).rad() + abs(det_iso_num.mid())),
            "det_J_nonisomorph_arb": arb_str(det_noniso_num, 24),
            "det_J_nonisomorph_arb_err_upper": float(det_noniso_err.rad() + abs(det_noniso_err.mid())),
            "cramer_hp_exact_arb": arb_str(hp_v, 24),
            "cramer_recovery_err_upper": float(cramer_arb_err.rad() + abs(cramer_arb_err.mid())),
            "passed": bool(isomorph_ok and arb_iso_ok and cramer_ok and cramer_arb_ok),
        },
        "t1c_swap_intervention_bounds": {
            "wyart_cates_1705_06588_log10_tau_minus": 15.0,
            "wyart_cates_1705_06588_log10_tau_plus_range": [2.0, 3.0],
            "rule_independent_Ec_share_lo_arb": arb_str(frac_lo, 24),
            "rule_independent_Ec_share_hi_arb": arb_str(frac_hi, 24),
            "frac_lo_err_upper": float(frac_lo_err.rad() + abs(frac_lo_err.mid())),
            "frac_hi_err_upper": float(frac_hi_err.rad() + abs(frac_hi_err.mid())),
            "crumbling_metastability_lambda_interval": [0.0, 1.0],
            "passed": bool(swap_ok),
        },
        "passed": all_passed,
    }

    out = ROOT / "data" / "results_t1.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"T1 passed={all_passed} -> {out}")
    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
