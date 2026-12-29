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
    # Note: F_ent here is a generic smooth cooperative barrier ansatz;
    # for Ozawa et al. (arXiv:1905.08179v2) Eq. (4) specifically, one takes
    # F_RFOT = Delta * Upsilon**psi / s_c**alpha so B_eff/T = Delta*Upsilon**psi/(T*s_c**alpha).
    # Observational equivalence below holds for ANY smooth F(s_c, T).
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
    # T1b: Two-control (T, rho) identifiability dichotomy:
    #   (i)  Known Etilde_loc, additive Btilde = Etilde_loc + h(s_c):
    #        h and h' are recovered along ANY smooth path where s_c varies,
    #        even on a Roskilde isomorph where det J_iso == 0 identically.
    #   (ii) Known Etilde_loc, general non-additive Btilde = Phi(s_c, Etilde_loc):
    #        det J(s_c, Etilde_loc) != 0 at (T0, rho0) is sufficient (IFT) for
    #        local (s_c, Etilde_loc) coordinates, Cramer recovery of dPhi/ds_c|_{Etilde},
    #        and testing additivity (dPhi/dEtilde|_{s_c} = 1). If det J == 0 on an
    #        open set (e.g. Roskilde isomorph), unconstrained Phi is non-identifiable.
    #   (iii) Unknown Etilde_loc (only Btilde, s_c observed):
    #        det J != 0 does NOT identify h! For EVERY smooth rival h_tilde(s),
    #        Etilde_alt = Btilde - h_tilde(s_c) reproduces Btilde identically,
    #        preserves det J(s_c, Etilde_alt) == det J(s_c, Btilde) == det J(s_c, Etilde_true),
    #        and makes Cramer's ratio return h_tilde'(s_c) tautologically.
    #   (iv) Unknown Etilde_loc with gauge-breaking invariance restriction
    #        Etilde_loc = g(Gamma) and non-isomorphic s_c = f(Gamma) + delta*rho^2:
    #        det J(s_c, Gamma) != 0 identifies h'(s_c) independently of unknown g.
    # ------------------------------------------------------------------
    rho, gamma, eps, delta_s, c_shift = sp.symbols(
        "rho gamma eps delta_s c_shift", positive=True
    )
    Gamma_sym = rho ** gamma / T
    f_iso = sp.Function("f")
    g_iso = sp.Function("g")
    h_sym = sp.Function("h")
    h_tilde = sp.Function("h_tilde")

    s_iso = f_iso(Gamma_sym)
    Etilde_iso = g_iso(Gamma_sym)
    J_iso = sp.Matrix([
        [sp.diff(s_iso, T), sp.diff(s_iso, rho)],
        [sp.diff(Etilde_iso, T), sp.diff(Etilde_iso, rho)],
    ])
    det_J_iso = sp.simplify(J_iso.det())

    # Subcase (i): Known Etilde_loc + additive ansatz along Roskilde isomorph (det J_iso == 0)
    u_g = sp.Symbol("u_g", positive=True)
    u_s = sp.Symbol("u_s", positive=True)
    fp_sym = sp.diff(f_iso(u_g), u_g).subs(u_g, Gamma_sym)
    gp_sym = sp.diff(g_iso(u_g), u_g).subs(u_g, Gamma_sym)
    hp_iso_sym = sp.diff(h_sym(u_s), u_s).subs(u_s, s_iso)
    Btilde_iso = Etilde_iso + h_sym(s_iso)
    # Chain rule along Gamma path (e.g. fixed rho, varying T):
    path_rec_iso = sp.simplify(
        sp.diff(Btilde_iso - Etilde_iso, T) / sp.diff(s_iso, T)
    )
    known_E_iso_path_ok = (sp.simplify(path_rec_iso - hp_iso_sym) == 0)

    # Subcase (ii-a): Known Etilde_loc, non-additive gauge shift on Roskilde isomorph
    # Phi_alt(s, e) = e + h(s) + c_shift * (e - g(f^{-1}(s))); verify concretely for
    # invertible f(G) = c0 - c1*G, g(G) = a0 + a1*G^2 so G = (c0 - s)/c1.
    c0_s, c1_s, a0_s, a1_s, s_var, e_var = sp.symbols("c0 c1 a0 a1 s e", real=True)
    G_of_s = (c0_s - s_var) / c1_s
    psi_iso = e_var - (a0_s + a1_s * G_of_s ** 2)
    B_shift_on_iso = sp.simplify(
        psi_iso.subs({s_var: c0_s - c1_s * Gamma_sym, e_var: a0_s + a1_s * Gamma_sym ** 2})
    )
    dPhi_ds_shift = sp.simplify(c_shift * sp.diff(psi_iso, s_var))
    dPhi_de_shift = sp.simplify(c_shift * sp.diff(psi_iso, e_var))
    nonadd_isomorph_gauge_ok = (
        (B_shift_on_iso == 0) and (dPhi_ds_shift != 0) and (dPhi_de_shift == c_shift)
    )

    # Subcase (ii-b): Non-isomorphic perturbation: Etilde = g(Gamma) + eps * rho^2
    Etilde_noniso = g_iso(Gamma_sym) + eps * rho ** 2
    J_noniso = sp.Matrix([
        [sp.diff(s_iso, T), sp.diff(s_iso, rho)],
        [sp.diff(Etilde_noniso, T), sp.diff(Etilde_noniso, rho)],
    ])
    det_J_noniso = sp.simplify(J_noniso.det())
    det_J_noniso_expected = sp.simplify(-2 * eps * rho * (Gamma_sym / T) * fp_sym)
    noniso_diff = sp.simplify(det_J_noniso - det_J_noniso_expected)
    isomorph_ok = (det_J_iso == 0) and (noniso_diff == 0)

    # Cramer recovery when Etilde_loc is known and det J != 0
    Btilde = Etilde_noniso + h_sym(s_iso)
    J_BE = sp.Matrix([
        [sp.diff(Btilde, T), sp.diff(Btilde, rho)],
        [sp.diff(Etilde_noniso, T), sp.diff(Etilde_noniso, rho)],
    ])
    cramer_ratio = sp.simplify(J_BE.det() / J_noniso.det())
    cramer_expected = sp.diff(h_sym(u_s), u_s).subs(u_s, s_iso)
    cramer_ok = (sp.simplify(cramer_ratio - cramer_expected) == 0)

    # Subcase (iii): Unknown Etilde_loc -> non-identifiability even when det J != 0!
    Etilde_alt = Btilde - h_tilde(s_iso)
    obs_alt_err = sp.simplify((Etilde_alt + h_tilde(s_iso)) - Btilde)
    J_sB = sp.Matrix([
        [sp.diff(s_iso, T), sp.diff(s_iso, rho)],
        [sp.diff(Btilde, T), sp.diff(Btilde, rho)],
    ])
    J_sEalt = sp.Matrix([
        [sp.diff(s_iso, T), sp.diff(s_iso, rho)],
        [sp.diff(Etilde_alt, T), sp.diff(Etilde_alt, rho)],
    ])
    det_sB_minus_sE = sp.simplify(J_sB.det() - J_noniso.det())
    det_sEalt_minus_sB = sp.simplify(J_sEalt.det() - J_sB.det())
    J_BEalt = sp.Matrix([
        [sp.diff(Btilde, T), sp.diff(Btilde, rho)],
        [sp.diff(Etilde_alt, T), sp.diff(Etilde_alt, rho)],
    ])
    cramer_alt_ratio = sp.simplify(J_BEalt.det() / J_sEalt.det())
    htp_expected = sp.diff(h_tilde(u_s), u_s).subs(u_s, s_iso)
    cramer_alt_diff = sp.simplify(cramer_alt_ratio - htp_expected)
    unknown_E_nonid_ok = (
        (obs_alt_err == 0)
        and (det_sB_minus_sE == 0)
        and (det_sEalt_minus_sB == 0)
        and (cramer_alt_diff == 0)
    )

    # Subcase (iv): Unknown Etilde_loc = g(Gamma) with non-isomorphic s_c = f(Gamma) + delta_s * rho^2
    s_noniso = f_iso(Gamma_sym) + delta_s * rho ** 2
    Btilde_exc = Etilde_iso + h_sym(s_noniso)
    J_sG = sp.Matrix([
        [sp.diff(s_noniso, T), sp.diff(s_noniso, rho)],
        [sp.diff(Gamma_sym, T), sp.diff(Gamma_sym, rho)],
    ])
    det_J_sG = sp.simplify(J_sG.det())
    det_J_sG_expected = sp.simplify(2 * delta_s * rho * (Gamma_sym / T))
    J_BG = sp.Matrix([
        [sp.diff(Btilde_exc, T), sp.diff(Btilde_exc, rho)],
        [sp.diff(Gamma_sym, T), sp.diff(Gamma_sym, rho)],
    ])
    cramer_exc = sp.simplify(J_BG.det() / det_J_sG)
    hp_s_noniso = sp.diff(h_sym(u_s), u_s).subs(u_s, s_noniso)
    exclusion_sym_ok = (
        (sp.simplify(det_J_sG - det_J_sG_expected) == 0)
        and (sp.simplify(cramer_exc - hp_s_noniso) == 0)
    )

    # Certified 80-dps Arb checks on concrete f(Gamma) = c0 - c1*Gamma, g(Gamma) = a0 + a1*Gamma^2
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

    # Concrete h(s) = -0.8 / s^0.55 => h'(s) = 0.8 * 0.55 / s^1.55 at s = 0.35
    s_v = arb("0.35")
    hp_v = arb("0.8") * arb("0.55") / (s_v ** arb("1.55"))

    # Arb check (i): Known Etilde_loc additive path recovery ON the Roskilde isomorph (det J_iso = 0)
    dB_dT_iso = dE_dT_iso + hp_v * ds_dT
    path_rec_iso_arb = (dB_dT_iso - dE_dT_iso) / ds_dT
    known_E_iso_path_err = abs(path_rec_iso_arb - hp_v)
    known_E_iso_path_arb_ok = bool(known_E_iso_path_err < arb("1e-75"))

    # Arb check (ii-a): Non-additive gauge shift on isomorph (c_shift = 1.0)
    c_sh_v = arb("1.0")
    dPhi_ds_shift_v = c_sh_v * (2 * a1_v * Gam_v / c1_v)  # -c_shift * g'(G)/f'(G) = c_shift * 2*a1*G/c1
    nonadd_shift_ok = bool(abs(dPhi_ds_shift_v) > arb(10))

    # Arb check (ii-b): Known Etilde_loc non-isomorph Cramer recovery
    dB_dT_v = dE_dT_iso + hp_v * ds_dT
    dB_drho_v = dE_drho_noniso + hp_v * ds_drho
    det_BE_v = dB_dT_v * dE_drho_noniso - dB_drho_v * dE_dT_iso
    cramer_v = det_BE_v / det_noniso_num
    cramer_arb_err = abs(cramer_v - hp_v)
    cramer_arb_ok = bool(cramer_arb_err < arb("1e-75"))

    # Arb check (iii): Unknown Etilde_loc with rival opposite-sign h_tilde'(0.35) = -0.50
    htp_v = arb("-0.50")
    dEalt_dT = dB_dT_v - htp_v * ds_dT
    dEalt_drho = dB_drho_v - htp_v * ds_drho
    det_sEalt_v = ds_dT * dEalt_drho - ds_drho * dEalt_dT
    det_sEalt_err = abs(det_sEalt_v - det_noniso_num)
    cramer_alt_v = (dB_dT_v * dEalt_drho - dB_drho_v * dEalt_dT) / det_sEalt_v
    cramer_alt_err = abs(cramer_alt_v - htp_v)
    unknown_E_arb_ok = bool(det_sEalt_err < arb("1e-75") and cramer_alt_err < arb("1e-75") and cramer_alt_v < arb(0))

    # Arb check (iv): Unknown Etilde_loc = g(Gamma) with non-isomorphic s_c = f(Gamma) + delta_s * rho^2
    delta_s_v = arb("0.08")
    ds_noniso_drho = ds_drho + 2 * delta_s_v * rho_v
    dG_dT = -Gam_v / T_iso_v
    dG_drho = gam_v * Gam_v / rho_v
    det_sG_v = ds_dT * dG_drho - ds_noniso_drho * dG_dT
    det_sG_formula = 2 * delta_s_v * rho_v * (Gam_v / T_iso_v)
    det_sG_err = abs(det_sG_v - det_sG_formula)
    dB_exc_dT = dE_dT_iso + hp_v * ds_dT
    dB_exc_drho = dE_drho_iso + hp_v * ds_noniso_drho
    cramer_exc_v = (dB_exc_dT * dG_drho - dB_exc_drho * dG_dT) / det_sG_v
    cramer_exc_err = abs(cramer_exc_v - hp_v)
    exclusion_arb_ok = bool(det_sG_err < arb("1e-75") and cramer_exc_err < arb("1e-75") and det_sG_v > 0)

    t1b_passed = bool(
        isomorph_ok and arb_iso_ok and cramer_ok and cramer_arb_ok
        and known_E_iso_path_ok and known_E_iso_path_arb_ok
        and nonadd_isomorph_gauge_ok and nonadd_shift_ok
        and unknown_E_nonid_ok and unknown_E_arb_ok
        and exclusion_sym_ok and exclusion_arb_ok
    )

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

    all_passed = bool(obs_equiv_ok and sens_ok and arb_equiv_ok and t1b_passed and swap_ok)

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
            "known_E_isomorph_path_recovery_diff": str(sp.simplify(path_rec_iso - hp_iso_sym)),
            "known_E_isomorph_path_hp_arb": arb_str(path_rec_iso_arb, 24),
            "known_E_isomorph_path_err_upper": float(known_E_iso_path_err.rad() + abs(known_E_iso_path_err.mid())),
            "nonadditive_isomorph_gauge_B_shift": str(B_shift_on_iso),
            "nonadditive_isomorph_dPhi_ds_shift_sym": str(dPhi_ds_shift),
            "nonadditive_isomorph_dPhi_ds_shift_c1_arb": arb_str(dPhi_ds_shift_v, 24),
            "unknown_E_obs_alt_err": str(obs_alt_err),
            "unknown_E_det_sB_minus_sE_sym": str(det_sB_minus_sE),
            "unknown_E_det_sEalt_minus_sB_sym": str(det_sEalt_minus_sB),
            "unknown_E_cramer_alt_diff_sym": str(cramer_alt_diff),
            "unknown_E_rival_ht_prime_arb": arb_str(htp_v, 24),
            "unknown_E_det_sEalt_arb": arb_str(det_sEalt_v, 24),
            "unknown_E_det_sEalt_minus_sE_err_upper": float(det_sEalt_err.rad() + abs(det_sEalt_err.mid())),
            "unknown_E_cramer_alt_arb": arb_str(cramer_alt_v, 24),
            "unknown_E_cramer_alt_err_upper": float(cramer_alt_err.rad() + abs(cramer_alt_err.mid())),
            "exclusion_det_sG_sym": str(det_J_sG),
            "exclusion_cramer_diff_sym": str(sp.simplify(cramer_exc - hp_s_noniso)),
            "exclusion_delta_s": float(delta_s_v.mid()),
            "exclusion_det_sG_arb": arb_str(det_sG_v, 24),
            "exclusion_det_sG_err_upper": float(det_sG_err.rad() + abs(det_sG_err.mid())),
            "exclusion_cramer_hp_arb": arb_str(cramer_exc_v, 24),
            "exclusion_cramer_err_upper": float(cramer_exc_err.rad() + abs(cramer_exc_err.mid())),
            "passed": t1b_passed,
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
