#!/usr/bin/env python3
"""Master verification suite for PC-2253:
1. Refuses -O / PYTHONOPTIMIZE.
2. Runs Theorems 1-6 (SymPy + 80-dps python-flint Arb).
3. Runs deterministic primary-source audit (21 arXiv PDFs + 4 Crossref DOIs).
4. Compiles & runs zero-dependency ISO C++17 crosscheck (-Werror) and cross-compares.
5. Verifies SHA-256 manifest.json and zero .pyc / zero redistributed PDFs or .tex.
6. Runs 38 adversarial tamper & revision-1 regression tests in isolated temporary directories.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

if (not __debug__) or os.environ.get("PYTHONOPTIMIZE", "") != "":
    sys.stderr.write("ERROR: Optimized Python mode (-O / PYTHONOPTIMIZE) is refused.\n")
    sys.exit(2)

ROOT = pathlib.Path(__file__).resolve().parent.parent


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(cmd, cwd=ROOT, env=None):
    merged_env = dict(os.environ)
    merged_env["PYTHONDONTWRITEBYTECODE"] = "1"
    merged_env["OPENBLAS_NUM_THREADS"] = "1"
    merged_env["OMP_NUM_THREADS"] = "1"
    merged_env["MKL_NUM_THREADS"] = "1"
    if env:
        merged_env.update(env)
    return subprocess.run(cmd, cwd=cwd, env=merged_env, capture_output=True, text=True)


def verify_manifest(root: pathlib.Path) -> tuple[bool, str]:
    mf_path = root / "manifest.json"
    if not mf_path.is_file():
        return False, "missing manifest.json"
    try:
        mf = json.loads(mf_path.read_text(encoding="utf-8"))
    except Exception as e:
        return False, f"bad manifest JSON: {e}"
    if mf.get("schema") != "pc-manifest/1" or mf.get("problem") != "PC-2253":
        return False, "bad manifest header"
    files = mf.get("files", {})
    if not isinstance(files, dict) or len(files) != mf.get("file_count"):
        return False, "file_count mismatch"
    exclude_dirs = {".git", "__pycache__", "work"}
    exclude_files = {"manifest.json", "scripts/crosscheck_bin"}
    actual = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if set(p.relative_to(root).parts[:-1]) & exclude_dirs:
            continue
        if rel in exclude_files or rel.endswith((".pyc", ".pyo", ".o")):
            continue
        actual[rel] = sha256_file(p)
    if set(actual.keys()) != set(files.keys()):
        return False, f"file set mismatch: extra={sorted(set(actual)-set(files))[:5]} missing={sorted(set(files)-set(actual))[:5]}"
    for k, h in files.items():
        if actual[k] != h:
            return False, f"sha256 mismatch on {k}"
    return True, f"{len(files)} files verified"


def validate_artifacts(root: pathlib.Path) -> tuple[bool, str]:
    """Dynamic validation of all JSON outputs, cross-checks, and repo hygiene."""
    for p in root.rglob("*"):
        if ".git" in p.parts:
            continue
        if p.is_file() and p.suffix.lower() in {".pyc", ".pyo", ".pdf", ".tex"}:
            return False, f"forbidden artifact {p.relative_to(root)}"

    try:
        t1 = json.loads((root / "data" / "results_t1.json").read_text(encoding="utf-8"))
        t2 = json.loads((root / "data" / "results_t2.json").read_text(encoding="utf-8"))
        t3 = json.loads((root / "data" / "results_t3.json").read_text(encoding="utf-8"))
        t4 = json.loads((root / "data" / "results_t4.json").read_text(encoding="utf-8"))
        t5 = json.loads((root / "data" / "results_t5.json").read_text(encoding="utf-8"))
        t6 = json.loads((root / "data" / "results_t6.json").read_text(encoding="utf-8"))
        au = json.loads((root / "data" / "audit_report.json").read_text(encoding="utf-8"))
        cc = json.loads((root / "data" / "crosscheck_results.json").read_text(encoding="utf-8"))
        sh = json.loads((root / "data" / "source_hashes.json").read_text(encoding="utf-8"))
    except Exception as e:
        return False, f"json load error: {e}"

    for name, obj in [("t1", t1), ("t2", t2), ("t3", t3), ("t4", t4), ("t5", t5), ("t6", t6), ("audit", au), ("cpp", cc)]:
        if obj.get("passed") is not True:
            return False, f"{name}.passed is not True"

    # Cross-check exact Python Arb vs C++17 numerical agreement
    def close(a, b, rtol=1e-9, atol=1e-11):
        return abs(float(a) - float(b)) <= atol + rtol * max(abs(float(a)), abs(float(b)))

    if not close(t1["t1b_two_control_jacobian_and_isomorph"]["det_J_nonisomorph_arb"], cc["t1"]["det_noniso"]):
        return False, "T1 Python vs C++ det_noniso mismatch"
    if not close(t1["t1b_two_control_jacobian_and_isomorph"]["known_E_isomorph_path_hp_arb"], cc["t1"]["known_E_iso_path_hp"]):
        return False, "T1b known-E isomorph path recovery mismatch"
    if not close(t1["t1b_two_control_jacobian_and_isomorph"]["unknown_E_det_sEalt_arb"], cc["t1"]["det_sEalt"]):
        return False, "T1b unknown-E det J invariance mismatch"
    if not close(t1["t1b_two_control_jacobian_and_isomorph"]["unknown_E_cramer_alt_arb"], cc["t1"]["cramer_alt"]):
        return False, "T1b unknown-E rival Cramer ratio mismatch"
    if not close(t1["t1b_two_control_jacobian_and_isomorph"]["exclusion_cramer_hp_arb"], cc["t1"]["cramer_exc"]):
        return False, "T1b exclusion-restriction Cramer recovery mismatch"
    if not close(t1["t1c_swap_intervention_bounds"]["rule_independent_Ec_share_hi_arb"], cc["t1"]["wc_share_hi"]):
        return False, "T1 Python vs C++ wc_share_hi mismatch"
    if not close(t2["cases"][2]["tau_esc_k0_arb"], cc["t2"]["tau0_closed_hybrid"], rtol=1e-11):
        return False, "T2 Python vs C++ tau0_hybrid mismatch"
    if not (cc["t2"]["kmc_z_score"] < 4.0 and cc["t2"]["zero_mismatch_ratio_K1_bE4"] <= 3.0):
        return False, "T2 C++ KMC/zero-mismatch check failed"
    # T2 exact 4-term split & K = exp(s_c R^d) - 1 regression checks
    m0 = t2["mosaic_sweep_E_loc_zero_d3_theta1p5"][0]
    m1 = t2["mosaic_sweep_E_loc_zero_d3_theta1p5"][1]
    if not close(m0["ln_tau_esc_k0_E0_arb"], cc["t2"]["mosaic_sc2_ln_tau"], rtol=1e-11):
        return False, "T2 mosaic s_c=2.0 Python vs C++ mismatch"
    if not close(m1["ln_tau_esc_k0_E0_arb"], cc["t2"]["mosaic_sc1_ln_tau"], rtol=1e-11):
        return False, "T2 mosaic s_c=1.0 Python vs C++ mismatch"
    if not close(m0["term_ln_1_plus_exp_over_Kp1_arb"], cc["t2"]["mosaic_sc2_term4"], rtol=1e-11):
        return False, "T2 omitted 4th term mismatch at s_c=2.0"
    if abs(float(m0["ln_tau_esc_k0_E0_arb"]) - (float(m0["bU_mosaic_arb"]) + float(m0["term_ln_1_plus_1_over_K_arb"]) + float(m0["term_ln_1_plus_exp_over_Kp1_arb"]))) > 1e-12:
        return False, "T2 4-term split identity failed at s_c=2.0"
    if not close(t3["t3a_east_model"]["window_ozawa_9dec_1e3_1e12"]["best_generalized_alpha"], cc["t3"]["east_9dec_best_alpha"], rtol=0, atol=1e-12):
        return False, "T3 Python vs C++ East alpha mismatch"
    if not close(t3["t3a_east_model"]["window_ozawa_9dec_1e3_1e12"]["no_intercept_best_alpha"], cc["t3"]["east_9dec_no_intercept_alpha"], rtol=0, atol=1e-12):
        return False, "T3 Python vs C++ East no-intercept alpha mismatch"
    if not close(t3["t3a_east_model"]["window_ozawa_9dec_1e3_1e12"]["alpha_eff_start_arb"], cc["t3"]["east_9dec_aeff_start"], rtol=1e-10):
        return False, "T3 Python vs C++ East alpha_eff_start mismatch"
    if not close(t3["t3a_east_model"]["window_ozawa_9dec_1e3_1e12"]["alpha_eff_end_arb"], cc["t3"]["east_9dec_aeff_end"], rtol=1e-10):
        return False, "T3 Python vs C++ East alpha_eff_end mismatch"
    if not close(t3["t3b_tjump_excess_barrier"]["aseer_gamma_3p7_arb"], cc["t3"]["aseer_gamma_3p7_gl64"], rtol=1e-10):
        return False, "T3 Python vs C++ Gamma(3.7) mismatch"
    if not close(t4["t4a_generalized_stokes_einstein"]["eta_star_arb"], cc["t4"]["eta_star"]):
        return False, "T4 Python vs C++ eta_star mismatch"
    if not close(t4["t4b_lambert_w_crumbling_bifurcation"]["sample_u_c_arb"], cc["t4"]["u_c"]):
        return False, "T4 Python vs C++ u_c mismatch"
    if not close(t4["t4b_lambert_w_crumbling_bifurcation"]["sample_L_c_arb"], cc["t4"]["L_c"]):
        return False, "T4 Python vs C++ L_c mismatch"
    if not close(t5["t5b_fwl_and_robustness_value"]["sensitivity_table"][2]["RV_arb"], cc["t5"]["RV_test"]):
        return False, "T5 Python vs C++ RV(r=0.6) mismatch"
    if t5["t5b_fwl_and_robustness_value"].get("novelty_claimed_for_RV") is not False or "10.1111/rssb.12348" not in t5["t5b_fwl_and_robustness_value"].get("prior_work_credit", ""):
        return False, "T5b Cinelli & Hazlett attribution missing or novelty flag invalid"
    if not close(t5["t5c_fisher_z_power_N200"]["r_partial_min_5sigma_at_N200_arb"], cc["t5"]["r_min_5sigma_N200"]):
        return False, "T5 Python vs C++ r_min_5sigma mismatch"
    if not close(t6["t6a_ozawa_1905_exponent_audit"]["rows"][0]["psi_arb"], cc["t6"]["psi_hs3d_gfl"]):
        return False, "T6 Python vs C++ HS3D GFL psi mismatch"
    if not close(t6["t6a_ozawa_1905_exponent_audit"]["rows"][6]["psi_arb"], cc["t6"]["psi_ssv2d"]):
        return False, "T6 Python vs C++ SSV2D psi mismatch"
    if t6["t6a_ozawa_1905_exponent_audit"].get("novelty_claimed_for_psi_theta_violation") is not False or "1905.08179" not in t6["t6a_ozawa_1905_exponent_audit"].get("prior_work_credit", ""):
        return False, "T6a Ozawa et al. attribution missing or novelty flag invalid"

    # Honest open-status check
    if t6["t6c_balance_sheet"]["existing_single_tests_establishing_causality"] != 0:
        return False, "T6 existing causal count altered"
    if t6["t6c_balance_sheet"]["pc2253_strictly_open_requiring_joint_intervention"] is not True:
        return False, "T6 open status altered"

    # Check source hashes & audit report consistency
    srcs = sh.get("sources", [])
    if len(srcs) != 21 or au.get("arxiv_pdf_count") != 21 or au.get("crossref_doi_count") != 4:
        return False, "source count mismatch"
    sha_re = re.compile(r"^[0-9a-f]{64}$")
    if not all(sha_re.match(s.get("pdf_sha256", "")) for s in srcs):
        return False, "invalid source sha256"

    # Check trace file privacy & schema
    trace_p = root / "trace" / "events.jsonl"
    if not trace_p.is_file():
        return False, "missing trace/events.jsonl"
    t_lines = [l for l in trace_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(t_lines) < 5:
        return False, "trace too short"
    leak_pat = re.compile(
        "("
        + "|".join([
            "/global/" + "homes/",
            "/p" + "scratch/",
            "gh" + "p_",
            "github_" + "pat_",
            "BEGIN [A-Z ]*PRIVATE KEY",
            "xhuang6" + "@",
        ])
        + ")"
    )
    for i, l in enumerate(t_lines):
        ev = json.loads(l)
        if ev.get("schema") != "pc-trace/1":
            return False, f"trace line {i+1} bad schema"
        if leak_pat.search(l):
            return False, f"trace line {i+1} privacy leak"

    return True, "all artifacts consistent"


def run_tamper_tests(root: pathlib.Path) -> tuple[int, int, list[dict]]:
    """Run 38 adversarial tamper & revision-1 regression tests on isolated temporary copies."""
    tests = []

    def copy_tree(dst: pathlib.Path):
        shutil.copytree(root, dst, ignore=shutil.ignore_patterns(".git", "__pycache__", "crosscheck_bin", "work"))

    def expect_reject(name: str, fn):
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td) / "repo"
            copy_tree(d)
            ok = fn(d)
            tests.append({"test": name, "rejected": bool(ok)})

    def mutate_json(path: pathlib.Path, fn):
        obj = json.loads(path.read_text(encoding="utf-8"))
        fn(obj)
        path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")

    def rejects_validate(d: pathlib.Path) -> bool:
        ok, _ = validate_artifacts(d)
        return not ok

    def rejects_manifest(d: pathlib.Path) -> bool:
        ok, _ = verify_manifest(d)
        return not ok

    # 1-2: Optimized Python refused
    expect_reject("01_python_dash_O_refused", lambda d: run_cmd([sys.executable, "-O", "-B", "scripts/check_all.py"], cwd=d).returncode != 0)
    expect_reject("02_PYTHONOPTIMIZE_1_refused", lambda d: run_cmd(["bash", "verify.sh"], cwd=d, env={"PYTHONOPTIMIZE": "1"}).returncode != 0)
    # 3-8: Flipped passed flags in T1..T6
    for idx in range(1, 7):
        def make_fn(k):
            def _f(d):
                mutate_json(d / "data" / f"results_t{k}.json", lambda o: o.__setitem__("passed", False))
                return rejects_validate(d)
            return _f
        expect_reject(f"0{idx+2}_flip_t{idx}_passed_false", make_fn(idx))
    # 9-10: Flipped audit & crosscheck passed
    expect_reject("09_flip_audit_passed_false", lambda d: (mutate_json(d / "data/audit_report.json", lambda o: o.__setitem__("passed", False)), rejects_validate(d))[1])
    expect_reject("10_flip_crosscheck_passed_false", lambda d: (mutate_json(d / "data/crosscheck_results.json", lambda o: o.__setitem__("passed", False)), rejects_validate(d))[1])
    # 11-16: Quantitative Python vs C++ mismatch tampering
    expect_reject("11_tamper_t1_det_noniso", lambda d: (mutate_json(d / "data/results_t1.json", lambda o: o["t1b_two_control_jacobian_and_isomorph"].__setitem__("det_J_nonisomorph_arb", "999.0")), rejects_validate(d))[1])
    expect_reject("12_tamper_t1_wc_share", lambda d: (mutate_json(d / "data/crosscheck_results.json", lambda o: o["t1"].__setitem__("wc_share_hi", 0.5)), rejects_validate(d))[1])
    expect_reject("13_tamper_t2_tau0", lambda d: (mutate_json(d / "data/results_t2.json", lambda o: o["cases"][2].__setitem__("tau_esc_k0_arb", "123.0")), rejects_validate(d))[1])
    expect_reject("14_tamper_t2_kmc_z", lambda d: (mutate_json(d / "data/crosscheck_results.json", lambda o: o["t2"].__setitem__("kmc_z_score", 9.9)), rejects_validate(d))[1])
    expect_reject("15_tamper_t3_east_alpha", lambda d: (mutate_json(d / "data/results_t3.json", lambda o: o["t3a_east_model"]["window_ozawa_9dec_1e3_1e12"].__setitem__("best_generalized_alpha", 1.23)), rejects_validate(d))[1])
    expect_reject("16_tamper_t3_gamma3p7", lambda d: (mutate_json(d / "data/crosscheck_results.json", lambda o: o["t3"].__setitem__("aseer_gamma_3p7_gl64", 4.5)), rejects_validate(d))[1])
    expect_reject("17_tamper_t4_eta_star", lambda d: (mutate_json(d / "data/results_t4.json", lambda o: o["t4a_generalized_stokes_einstein"].__setitem__("eta_star_arb", "0.5")), rejects_validate(d))[1])
    expect_reject("18_tamper_t4_u_c", lambda d: (mutate_json(d / "data/crosscheck_results.json", lambda o: o["t4"].__setitem__("u_c", 99.0)), rejects_validate(d))[1])
    expect_reject("19_tamper_t4_L_c", lambda d: (mutate_json(d / "data/results_t4.json", lambda o: o["t4b_lambert_w_crumbling_bifurcation"].__setitem__("sample_L_c_arb", "1.0")), rejects_validate(d))[1])
    expect_reject("20_tamper_t5_RV", lambda d: (mutate_json(d / "data/results_t5.json", lambda o: o["t5b_fwl_and_robustness_value"]["sensitivity_table"][2].__setitem__("RV_arb", "0.1")), rejects_validate(d))[1])
    expect_reject("21_tamper_t5_r_min_200", lambda d: (mutate_json(d / "data/crosscheck_results.json", lambda o: o["t5"].__setitem__("r_min_5sigma_N200", 0.9)), rejects_validate(d))[1])
    expect_reject("22_tamper_t6_psi_hs3d", lambda d: (mutate_json(d / "data/results_t6.json", lambda o: o["t6a_ozawa_1905_exponent_audit"]["rows"][0].__setitem__("psi_arb", "2.0")), rejects_validate(d))[1])
    expect_reject("23_tamper_t6_claim_closed", lambda d: (mutate_json(d / "data/results_t6.json", lambda o: o["t6c_balance_sheet"].__setitem__("existing_single_tests_establishing_causality", 1)), rejects_validate(d))[1])
    # 24-26: Forbidden files (.pdf, .tex, .pyc)
    expect_reject("24_inject_pdf_file", lambda d: ((d / "data/leaked.pdf").write_bytes(b"%PDF-1.4"), rejects_validate(d))[1])
    expect_reject("25_inject_tex_file", lambda d: ((d / "data/leaked.tex").write_text("\\documentclass{article}\n"), rejects_validate(d))[1])
    expect_reject("26_inject_pyc_file", lambda d: ((d / "scripts/bogus.pyc").write_bytes(b"\x00\x00"), rejects_validate(d))[1])
    # 27-28: Source hash corruption & trace privacy leak
    expect_reject("27_corrupt_source_sha256", lambda d: (mutate_json(d / "data/source_hashes.json", lambda o: o["sources"][0].__setitem__("pdf_sha256", "not_a_sha")), rejects_validate(d))[1])
    expect_reject("28_inject_trace_path_leak", lambda d: ((d / "trace/events.jsonl").write_text((d / "trace/events.jsonl").read_text() + '{"schema":"pc-trace/1","msg":"' + "/p" + "scratch/" + 'sd/x/secret"}\n'), rejects_validate(d))[1])
    # 29-30: Manifest integrity tampering
    expect_reject("29_tamper_proof_md_manifest", lambda d: ((d / "proof.md").write_text((d / "proof.md").read_text() + "\ntamper\n"), rejects_manifest(d))[1])
    expect_reject("30_tamper_extra_file_manifest", lambda d: ((d / "extra.txt").write_text("rogue"), rejects_manifest(d))[1])
    # 31-38: Revision 1 regression tests (points 1, 2a, 2b, 3a, 3b)
    expect_reject("31_tamper_t1b_known_E_iso_path", lambda d: (mutate_json(d / "data/results_t1.json", lambda o: o["t1b_two_control_jacobian_and_isomorph"].__setitem__("known_E_isomorph_path_hp_arb", "0.0")), rejects_validate(d))[1])
    expect_reject("32_tamper_t1b_unknown_E_cramer_alt", lambda d: (mutate_json(d / "data/results_t1.json", lambda o: o["t1b_two_control_jacobian_and_isomorph"].__setitem__("unknown_E_cramer_alt_arb", "2.239")), rejects_validate(d))[1])
    expect_reject("33_tamper_t2_omit_4th_split_term", lambda d: (mutate_json(d / "data/results_t2.json", lambda o: o["mosaic_sweep_E_loc_zero_d3_theta1p5"][0].__setitem__("term_ln_1_plus_exp_over_Kp1_arb", "0.0")), rejects_validate(d))[1])
    expect_reject("34_tamper_t2_sc2_ln_tau_mismatch", lambda d: (mutate_json(d / "data/crosscheck_results.json", lambda o: o["t2"].__setitem__("mosaic_sc2_ln_tau", 1.5175)), rejects_validate(d))[1])
    expect_reject("35_tamper_t3a_old_Tsc_alpha_0p21", lambda d: (mutate_json(d / "data/results_t3.json", lambda o: o["t3a_east_model"]["window_ozawa_9dec_1e3_1e12"].__setitem__("best_generalized_alpha", 0.21)), rejects_validate(d))[1])
    expect_reject("36_tamper_t3a_old_aeff_start", lambda d: (mutate_json(d / "data/results_t3.json", lambda o: o["t3a_east_model"]["window_ozawa_9dec_1e3_1e12"].__setitem__("alpha_eff_start_arb", "0.310049")), rejects_validate(d))[1])
    expect_reject("37_tamper_t5b_novelty_flag_true", lambda d: (mutate_json(d / "data/results_t5.json", lambda o: o["t5b_fwl_and_robustness_value"].__setitem__("novelty_claimed_for_RV", True)), rejects_validate(d))[1])
    expect_reject("38_tamper_t6a_novelty_flag_true", lambda d: (mutate_json(d / "data/results_t6.json", lambda o: o["t6a_ozawa_1905_exponent_audit"].__setitem__("novelty_claimed_for_psi_theta_violation", True)), rejects_validate(d))[1])

    rejected = sum(1 for t in tests if t["rejected"])
    return rejected, len(tests), tests


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-manifest", action="store_true")
    ap.add_argument("--skip-tamper", action="store_true")
    args = ap.parse_args()

    print("=== PC-2253 VERIFICATION SUITE ===")
    # 1. Run Theorems 1-6
    for k in range(1, 7):
        res = run_cmd([sys.executable, "-B", f"scripts/prove_theorem_{k}.py"])
        print(res.stdout.strip())
        if res.returncode != 0:
            sys.stderr.write(res.stderr)
            sys.exit(1)

    # 2. Run deterministic literature audit
    res = run_cmd([sys.executable, "-B", "scripts/audit_literature.py"])
    print(res.stdout.strip())
    if res.returncode != 0:
        sys.stderr.write(res.stderr)
        sys.exit(1)

    # 3. Compile & run ISO C++17 crosscheck (-Werror)
    bin_path = ROOT / "scripts" / "crosscheck_bin"
    comp = run_cmd([
        "g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
        "-o", str(bin_path), "scripts/crosscheck.cpp", "-lm",
    ])
    if comp.returncode != 0:
        sys.stderr.write("C++17 compile failed:\n" + comp.stderr)
        sys.exit(1)
    run_cc = run_cmd([str(bin_path)])
    print(run_cc.stdout.strip())
    if run_cc.returncode != 0:
        sys.stderr.write(run_cc.stderr)
        sys.exit(1)
    if bin_path.exists():
        bin_path.unlink()

    # 4. Validate artifacts & cross-agreement
    art_ok, art_msg = validate_artifacts(ROOT)
    print(f"Artifact validation: ok={art_ok} ({art_msg})")
    if not art_ok:
        sys.exit(1)

    # 5. Manifest check
    mf_ok = True
    if not args.skip_manifest:
        mf_ok, mf_msg = verify_manifest(ROOT)
        print(f"Manifest check: ok={mf_ok} ({mf_msg})")
        if not mf_ok:
            sys.exit(1)
    else:
        print("Manifest check: skipped (--skip-manifest)")

    # 6. Tamper suite
    tamper_ok = True
    if not args.skip_tamper:
        rej, tot, details = run_tamper_tests(ROOT)
        tamper_ok = (rej == tot)
        print(f"Tamper suite: {rej}/{tot} rejected (ok={tamper_ok})")
        if not tamper_ok:
            failed = [d["test"] for d in details if not d["rejected"]]
            sys.stderr.write(f"FAILED tamper tests: {failed}\n")
            sys.exit(1)
    else:
        print("Tamper suite: skipped (--skip-tamper)")

    pyc_count = sum(1 for p in ROOT.rglob("*.pyc") if ".git" not in p.parts)
    print(f"PYC_COUNT={pyc_count}")
    overall = bool(art_ok and mf_ok and tamper_ok and pyc_count == 0)
    print(f"OVERALL_PASSED={overall}")
    if not overall:
        sys.exit(1)


if __name__ == "__main__":
    main()
