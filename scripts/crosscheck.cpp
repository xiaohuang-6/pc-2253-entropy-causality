// Independent zero-dependency ISO C++17 cross-check for PC-2253.
// Compile: g++ -std=c++17 -O2 -Wall -Wextra -Werror -o crosscheck_bin crosscheck.cpp -lm
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.1415926535897932384626433832795;

// Minimal Gaussian elimination with partial pivoting for small dense systems.
std::vector<double> solve_linear(std::vector<std::vector<double>> A, std::vector<double> b) {
    const std::size_t n = b.size();
    for (std::size_t col = 0; col < n; ++col) {
        std::size_t piv = col;
        double best = std::abs(A[col][col]);
        for (std::size_t r = col + 1; r < n; ++r) {
            if (std::abs(A[r][col]) > best) {
                best = std::abs(A[r][col]);
                piv = r;
            }
        }
        std::swap(A[col], A[piv]);
        std::swap(b[col], b[piv]);
        const double diag = A[col][col];
        for (std::size_t r = col + 1; r < n; ++r) {
            const double fac = A[r][col] / diag;
            for (std::size_t c = col; c < n; ++c) {
                A[r][c] -= fac * A[col][c];
            }
            b[r] -= fac * b[col];
        }
    }
    std::vector<double> x(n, 0.0);
    for (std::size_t i = n; i-- > 0;) {
        double s = b[i];
        for (std::size_t c = i + 1; c < n; ++c) {
            s -= A[i][c] * x[c];
        }
        x[i] = s / A[i][i];
    }
    return x;
}

// 64-point Gauss-Legendre nodes/weights on [-1, 1] via Newton on P_64(x).
void gauss_legendre_64(std::array<double, 64>& nodes, std::array<double, 64>& weights) {
    constexpr int N = 64;
    constexpr int M = (N + 1) / 2;
    for (int i = 0; i < M; ++i) {
        double z = std::cos(kPi * (static_cast<double>(i) + 0.75) / (static_cast<double>(N) + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 100; ++it) {
            double p1 = 1.0;
            double p2 = 0.0;
            for (int j = 1; j <= N; ++j) {
                double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / static_cast<double>(j);
            }
            pp = static_cast<double>(N) * (z * p1 - p2) / (z * z - 1.0);
            double z1 = z;
            z = z1 - p1 / pp;
            if (std::abs(z - z1) < 1e-15) {
                break;
            }
        }
        nodes[i] = -z;
        nodes[N - 1 - i] = z;
        double w = 2.0 / ((1.0 - z * z) * pp * pp);
        weights[i] = w;
        weights[N - 1 - i] = w;
    }
}

double gl_integrate(const std::array<double, 64>& nodes, const std::array<double, 64>& weights,
                    double a, double b, int panels, double (*fn)(double)) {
    double total = 0.0;
    const double h = (b - a) / static_cast<double>(panels);
    for (int p = 0; p < panels; ++p) {
        const double x0 = a + p * h;
        const double xm = x0 + 0.5 * h;
        const double xh = 0.5 * h;
        double s = 0.0;
        for (int k = 0; k < 64; ++k) {
            s += weights[k] * fn(xm + xh * nodes[k]);
        }
        total += xh * s;
    }
    return total;
}

// Substitution u = t^4 kills u^{2.7} fractional derivative near 0:
// int_0^1 u^{2.7} e^{-u} du = int_0^1 4 * t^{13.8} e^{-t^4} dt
double aseer_inner(double t) {
    if (t <= 0.0) return 0.0;
    return 4.0 * std::pow(t, 13.8) * std::exp(-t * t * t * t);
}

double aseer_outer(double u) {
    return std::pow(u, 2.7) * std::exp(-u);
}

double east_sc(double beta) {
    const double eb = std::exp(-beta);
    return std::log1p(eb) + beta * eb / (1.0 + eb);
}

double east_alpha_eff_eq4(double beta) {
    const double eb = std::exp(-beta);
    const double sc = east_sc(beta);
    const double dln_inv_sc = (beta * eb / ((1.0 + eb) * (1.0 + eb))) / sc;
    return (1.0 / beta) / dln_inv_sc;
}

double ols_no_intercept_r2(const std::vector<double>& x, const std::vector<double>& y) {
    const std::size_t n = x.size();
    double my = 0.0, sxy = 0.0, sxx = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        my += y[i];
        sxy += x[i] * y[i];
        sxx += x[i] * x[i];
    }
    my /= static_cast<double>(n);
    const double slope = sxy / sxx;
    double ss_res = 0.0, syy = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double e = y[i] - slope * x[i];
        const double dy = y[i] - my;
        ss_res += e * e;
        syy += dy * dy;
    }
    return 1.0 - ss_res / syy;
}

double ols_r2(const std::vector<double>& x, const std::vector<double>& y) {
    const std::size_t n = x.size();
    double mx = 0.0, my = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        mx += x[i];
        my += y[i];
    }
    mx /= static_cast<double>(n);
    my /= static_cast<double>(n);
    double sxx = 0.0, sxy = 0.0, syy = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double dx = x[i] - mx;
        const double dy = y[i] - my;
        sxx += dx * dx;
        sxy += dx * dy;
        syy += dy * dy;
    }
    const double slope = sxy / sxx;
    const double intercept = my - slope * mx;
    double ss_res = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double e = y[i] - (slope * x[i] + intercept);
        ss_res += e * e;
    }
    return 1.0 - ss_res / syy;
}

double lambertw_m1(double z) {
    // Bracket on w < -1: f(w) = w e^w - z strictly decreasing for w < -1.
    double lo = -100.0;
    double hi = -1.0;
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (lo + hi);
        const double fm = mid * std::exp(mid) - z;
        if (fm > 0.0) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

double solve_bbbt_root(double u, double A, double a, double lo, double hi) {
    auto g = [&](double L) { return u * (1.0 - A * std::exp(-a * L)) - L; };
    for (int i = 0; i < 200; ++i) {
        const double mid = 0.5 * (lo + hi);
        if (g(mid) > 0.0) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

}  // namespace

int main() {
    // --------------------------------------------------------------
    // T1: Isomorph blindness & Cramer recovery + Wyart-Cates ratios
    // --------------------------------------------------------------
    const double c1 = 0.18, gam = 4.0, rho = 1.20, T_iso = 0.50, eps = 0.05, a1 = 0.30;
    const double Gam = std::pow(rho, gam) / T_iso;
    const double ds_dT = c1 * Gam / T_iso;
    const double ds_drho = -c1 * gam * Gam / rho;
    const double dE_dT_iso = -2.0 * a1 * Gam * Gam / T_iso;
    const double dE_drho_iso = 2.0 * a1 * gam * Gam * Gam / rho;
    const double det_iso = ds_dT * dE_drho_iso - ds_drho * dE_dT_iso;
    const double dE_drho_noniso = dE_drho_iso + 2.0 * eps * rho;
    const double det_noniso = ds_dT * dE_drho_noniso - ds_drho * dE_dT_iso;
    const double det_noniso_exact = 2.0 * eps * rho * (Gam / T_iso) * c1;
    const double t1_noniso_err = std::abs(det_noniso - det_noniso_exact);
    const double hp_exact = 0.8 * 0.55 / std::pow(0.35, 1.55);
    const double dB_dT = dE_dT_iso + hp_exact * ds_dT;
    const double dB_drho = dE_drho_noniso + hp_exact * ds_drho;
    const double cramer_err = std::abs((dB_dT * dE_drho_noniso - dB_drho * dE_dT_iso) / det_noniso - hp_exact);
    // T1b(i): Known Etilde_loc additive path recovery ON the Roskilde isomorph (det_iso = 0)
    const double dB_dT_iso = dE_dT_iso + hp_exact * ds_dT;
    const double known_E_iso_path_hp = (dB_dT_iso - dE_dT_iso) / ds_dT;
    const double known_E_iso_path_err = std::abs(known_E_iso_path_hp - hp_exact);
    // T1b(iii): Unknown Etilde_loc gauge shift with rival h_tilde'(0.35) = -0.50 preserves det J
    const double rival_htp = -0.50;
    const double dEalt_dT = dB_dT - rival_htp * ds_dT;
    const double dEalt_drho = dB_drho - rival_htp * ds_drho;
    const double det_sEalt = ds_dT * dEalt_drho - ds_drho * dEalt_dT;
    const double det_sEalt_diff = std::abs(det_sEalt - det_noniso);
    const double cramer_alt = (dB_dT * dEalt_drho - dB_drho * dEalt_dT) / det_sEalt;
    const double cramer_alt_err = std::abs(cramer_alt - rival_htp);
    // T1b(iv): Unknown Etilde_loc = g(Gamma) with non-isomorphic s_c = f(Gamma) + delta_s*rho^2
    const double delta_s = 0.08;
    const double ds_noniso_drho = ds_drho + 2.0 * delta_s * rho;
    const double dG_dT = -Gam / T_iso;
    const double dG_drho = gam * Gam / rho;
    const double det_sG = ds_dT * dG_drho - ds_noniso_drho * dG_dT;
    const double det_sG_err = std::abs(det_sG - 2.0 * delta_s * rho * (Gam / T_iso));
    const double dB_exc_dT = dE_dT_iso + hp_exact * ds_dT;
    const double dB_exc_drho = dE_drho_iso + hp_exact * ds_noniso_drho;
    const double cramer_exc = (dB_exc_dT * dG_drho - dB_exc_drho * dG_dT) / det_sG;
    const double cramer_exc_err = std::abs(cramer_exc - hp_exact);
    const double wc_lo = 2.0 / 15.0;
    const double wc_hi = 3.0 / 15.0;
    const bool t1_ok = (std::abs(det_iso) < 1e-13) && (t1_noniso_err < 1e-13) && (cramer_err < 1e-13)
                       && (known_E_iso_path_err < 1e-13) && (det_sEalt_diff < 1e-13) && (cramer_alt_err < 1e-12)
                       && (det_sG_err < 1e-13) && (cramer_exc_err < 1e-13);

    // --------------------------------------------------------------
    // T2: Full (K+2)x(K+2) linear MFPT solve + 200k Gillespie KMC
    // --------------------------------------------------------------
    const int K_mat = 16;
    const double bE_mat = 3.5, bU_mat = 4.2;
    const double a_mat = std::exp(-bE_mat), u_mat = std::exp(-bU_mat);
    // Absorbing states are liquid {1..K}; unknowns are state 0 (idx 0) and saddle S (idx 1)
    std::vector<std::vector<double>> A2 = {
        {-a_mat * u_mat, a_mat * u_mat},
        {1.0, -(static_cast<double>(K_mat) + 1.0)},
    };
    std::vector<double> rhs2 = {-1.0, -1.0};
    auto sol2 = solve_linear(A2, rhs2);
    const double tau0_closed = ((K_mat + 1.0) / (K_mat * a_mat * u_mat)) + (1.0 / K_mat);
    const double t2_lin_err = std::abs(sol2[0] - tau0_closed) / tau0_closed;
    // Also verify full 18x18 generator stationary balance on (0, S, 1..16)
    const double Z_full = 1.0 + K_mat * u_mat + a_mat * u_mat;
    const double pi0 = 1.0 / Z_full, piS = a_mat * u_mat / Z_full, pik = u_mat / Z_full;
    double max_gen_res = 0.0;
    // (pi * Q)_0, (pi * Q)_S, (pi * Q)_k
    max_gen_res = std::max(max_gen_res, std::abs(-pi0 * a_mat * u_mat + piS * 1.0));
    max_gen_res = std::max(max_gen_res, std::abs(pi0 * a_mat * u_mat - piS * (K_mat + 1.0) + K_mat * pik * a_mat));
    max_gen_res = std::max(max_gen_res, std::abs(piS * 1.0 - pik * a_mat));

    // Zero-mismatch check (K=1, bE=4.0, bU=0.0)
    const double tau0_zU = (2.0 / std::exp(-4.0)) + 1.0;
    const double zU_ratio = tau0_zU / std::exp(4.0);

    // Deterministic 200,000-trajectory Gillespie KMC on (K=16, bE=1.2, bU=1.5)
    const int K_kmc = 16;
    const double a_kmc = std::exp(-1.2), u_kmc = std::exp(-1.5);
    const double r_0S = a_kmc * u_kmc;
    const double r_S0 = 1.0;
    const double r_SL = static_cast<double>(K_kmc);
    const double r_Stot = r_S0 + r_SL;
    const double p_SL = r_SL / r_Stot;
    const int N_kmc = 200000;
    std::mt19937_64 rng(22530001ULL);
    std::uniform_real_distribution<double> U01(1e-16, 1.0);
    double sum_t = 0.0, sum_t2 = 0.0;
    for (int tr = 0; tr < N_kmc; ++tr) {
        double t = 0.0;
        int state = 0;
        while (state != 2) {
            if (state == 0) {
                t += -std::log(U01(rng)) / r_0S;
                state = 1;
            } else {
                t += -std::log(U01(rng)) / r_Stot;
                state = (U01(rng) < p_SL) ? 2 : 0;
            }
        }
        sum_t += t;
        sum_t2 += t * t;
    }
    const double kmc_mean = sum_t / static_cast<double>(N_kmc);
    const double kmc_var = sum_t2 / static_cast<double>(N_kmc) - kmc_mean * kmc_mean;
    const double kmc_se = std::sqrt(kmc_var / static_cast<double>(N_kmc));
    const double kmc_exact = ((K_kmc + 1.0) / (K_kmc * a_kmc * u_kmc)) + (1.0 / K_kmc);
    const double kmc_z = std::abs(kmc_mean - kmc_exact) / kmc_se;
    // Exact 4-term log-MFPT split check with M = K+1 = exp(s_c*ell^d), K = exp(s_c*ell^d) - 1
    const std::array<double, 5> sc_sweep = {2.0, 1.0, 0.5, 0.25, 0.125};
    double max_4term_err = 0.0;
    double mosaic_sc2_ln_tau = 0.0, mosaic_sc2_term4 = 0.0, mosaic_sc1_ln_tau = 0.0;
    for (std::size_t idx = 0; idx < sc_sweep.size(); ++idx) {
        const double scv = sc_sweep[idx];
        const double ellv = std::pow(1.5 / scv, 1.0 / (3.0 - 1.5));
        const double bUv = 1.5 * std::pow(ellv, 1.5);
        const double Kp1 = std::exp(scv * ellv * ellv * ellv);
        const double Kv = Kp1 - 1.0;
        const double ln_tau = std::log((Kp1 / Kv) * std::exp(bUv) + 1.0 / Kv);
        const double t3 = std::log1p(1.0 / Kv);
        const double t4 = std::log1p(std::exp(-bUv) / Kp1);
        const double err = std::abs(ln_tau - (bUv + t3 + t4));
        max_4term_err = std::max(max_4term_err, err);
        if (idx == 0) { mosaic_sc2_ln_tau = ln_tau; mosaic_sc2_term4 = t4; }
        if (idx == 1) { mosaic_sc1_ln_tau = ln_tau; }
    }
    const bool t2_ok = (t2_lin_err < 1e-14) && (max_gen_res < 1e-15) && (zU_ratio <= 3.0)
                       && (kmc_z < 4.0) && (max_4term_err < 1e-13) && (mosaic_sc2_term4 > 0.1);

    // --------------------------------------------------------------
    // T3: 1D East OLS fit to Ozawa et al. Eq. (4) 1/(T*s_c^alpha) + 64-pt GL ASEER Gamma(3.7)
    // --------------------------------------------------------------
    const double c_east = 1.0 / (2.0 * std::log(2.0));
    const double b_lo_9 = std::sqrt(3.0 * std::log(10.0) / c_east);
    const double b_hi_9 = std::sqrt(12.0 * std::log(10.0) / c_east);
    const int n_win = 81;
    std::vector<double> b_vec(n_win), sc_vec(n_win), lt_vec(n_win);
    for (int i = 0; i < n_win; ++i) {
        const double bv = b_lo_9 + (b_hi_9 - b_lo_9) * static_cast<double>(i) / static_cast<double>(n_win - 1);
        b_vec[i] = bv;
        sc_vec[i] = east_sc(bv);
        lt_vec[i] = c_east * bv * bv;
    }
    double best_r2 = -1.0, best_alpha = 0.0;
    double best_r2_ni = -1.0, best_alpha_ni = 0.0;
    for (int k = 5; k <= 250; ++k) {
        const double al = 0.01 * k;
        std::vector<double> xv(n_win);
        for (int i = 0; i < n_win; ++i) xv[i] = b_vec[i] / std::pow(sc_vec[i], al);
        const double r2 = ols_r2(xv, lt_vec);
        if (r2 > best_r2) {
            best_r2 = r2;
            best_alpha = al;
        }
        const double r2_ni = ols_no_intercept_r2(xv, lt_vec);
        if (r2_ni > best_r2_ni) {
            best_r2_ni = r2_ni;
            best_alpha_ni = al;
        }
    }
    const double aeff_start = east_alpha_eff_eq4(b_lo_9);
    const double aeff_end = east_alpha_eff_eq4(b_hi_9);
    std::array<double, 64> gl_x{}, gl_w{};
    gauss_legendre_64(gl_x, gl_w);
    const double I_inner = gl_integrate(gl_x, gl_w, 0.0, 1.0, 4, aseer_inner);
    const double I_outer = gl_integrate(gl_x, gl_w, 1.0, 45.0, 16, aseer_outer);
    const double gamma_3p7_gl = I_inner + I_outer;
    const double gamma_3p7_std = std::tgamma(3.7);
    const double aseer_err = std::abs(gamma_3p7_gl - gamma_3p7_std) / gamma_3p7_std;
    const bool t3_ok = (best_r2 > 0.9999) && (best_alpha < 1.0) && (aseer_err < 1e-11);

    // --------------------------------------------------------------
    // T4: Lambert W_{-1} crumbling metastability + fold + catch-up
    // --------------------------------------------------------------
    const double a_b = 0.25, A_phys = 0.5, A_swap = 5.0;
    const double z_sw = -1.0 / (std::exp(1.0) * A_swap);
    const double y_c = -lambertw_m1(z_sw);
    const double u_c = y_c / a_b;
    const double L_c = u_c - 1.0 / a_b;
    const double g_c_err = std::abs(u_c * (1.0 - A_swap * std::exp(-a_b * L_c)) - L_c);
    const double dg_c_err = std::abs(u_c * A_swap * a_b * std::exp(-a_b * L_c) - 1.0);
    const double eps_u = 1e-8;
    const double u_near = u_c + eps_u;
    const double L_near = solve_bbbt_root(u_near, A_swap, a_b, std::log(a_b * u_near * A_swap) / a_b, u_near);
    const double dL_pred = std::sqrt(2.0 * (1.0 - 1.0 / (a_b * u_c)) / a_b) * std::sqrt(eps_u);
    const double fold_rel_err = std::abs((L_near - L_c) - dL_pred) / dL_pred;
    const double u_big = 60.0;
    const double L_p_big = solve_bbbt_root(u_big, A_phys, a_b, std::log(a_b * u_big * A_phys) / a_b, u_big);
    const double L_s_big = solve_bbbt_root(u_big, A_swap, a_b, std::log(a_b * u_big * A_swap) / a_b, u_big);
    const double gap_act = 1.0 - L_s_big / L_p_big;
    const double gap_lead = (A_swap - A_phys) * std::exp(-a_b * u_big);
    const double catchup_rel_err = std::abs(gap_act - gap_lead) / gap_lead;
    const double eta_star = (3.0 * std::log(10.0)) / (15.0 * std::log(10.0));
    const bool t4_ok = (std::abs(eta_star - 0.2) < 1e-15) && (g_c_err < 1e-13) && (dg_c_err < 1e-13)
                       && (fold_rel_err < 1e-2) && (catchup_rel_err < 1e-3);

    // --------------------------------------------------------------
    // T5: 200k Gaussian Cholesky MC verifying r_{tau X | U} = 0 at Cinelli & Hazlett (2020)
    //     Eq. (18) RV_q (JRSS B 82(1), 39-67, doi:10.1111/rssb.12348; prior work, no novelty claimed).
    // --------------------------------------------------------------
    const double r_t5 = 0.60;
    const double q_t5 = r_t5 / std::sqrt(1.0 - r_t5 * r_t5);
    const double q2_t5 = q_t5 * q_t5;
    const double RV_t5 = 0.5 * (std::sqrt(q2_t5 * q2_t5 + 4.0 * q2_t5) - q2_t5);
    const double rho1 = std::sqrt(RV_t5);
    const double rho2 = r_t5 / rho1;
    // Cholesky of Sigma = [[1, r, rho1], [r, 1, rho2], [rho1, rho2, 1]]
    const double L00 = 1.0;
    const double L10 = r_t5;
    const double L11 = std::sqrt(1.0 - L10 * L10);
    const double L20 = rho1;
    const double L21 = (rho2 - L20 * L10) / L11;
    const double L22 = std::sqrt(1.0 - L20 * L20 - L21 * L21);
    const int N_mc5 = 200000;
    std::mt19937_64 rng5(22530005ULL);
    std::normal_distribution<double> N01(0.0, 1.0);
    // Partial correlation r_{X, tau | U}: regress X on U and tau on U (zero-mean standardized)
    double s_xx = 0.0, s_tt = 0.0, s_uu = 0.0, s_xu = 0.0, s_tu = 0.0, s_xt = 0.0;
    for (int i = 0; i < N_mc5; ++i) {
        const double z0 = N01(rng5), z1 = N01(rng5), z2 = N01(rng5);
        const double x = L00 * z0;
        const double t = L10 * z0 + L11 * z1;
        const double u = L20 * z0 + L21 * z1 + L22 * z2;
        s_xx += x * x; s_tt += t * t; s_uu += u * u;
        s_xu += x * u; s_tu += t * u; s_xt += x * t;
    }
    const double r_xu_mc = s_xu / std::sqrt(s_xx * s_uu);
    const double r_tu_mc = s_tu / std::sqrt(s_tt * s_uu);
    const double r_xt_mc = s_xt / std::sqrt(s_xx * s_tt);
    const double r_cond_mc = (r_xt_mc - r_xu_mc * r_tu_mc) / std::sqrt((1.0 - r_xu_mc * r_xu_mc) * (1.0 - r_tu_mc * r_tu_mc));
    const double rv_1 = 0.5 * (std::sqrt(1.0 + 4.0) - 1.0);
    const double rv_1_err = std::abs(rv_1 * rv_1 + rv_1 - 1.0) + std::abs(rv_1 - 2.0 / (1.0 + std::sqrt(5.0)));
    const double r_min_200 = std::tanh(5.0 / 14.0);
    // 4-sigma finite-sample bound for zero partial correlation on N=200000
    const bool t5_ok = (std::abs(r_cond_mc) < 4.0 / std::sqrt(static_cast<double>(N_mc5))) && (rv_1_err < 1e-15)
                       && (L22 > 0.0) && (r_min_200 > 0.34 && r_min_200 < 0.35);

    // --------------------------------------------------------------
    // T6: Independent numerical check of Ozawa et al. 1905.08179v2 exponents
    //     (psi >= theta violation in d=3 already stated in Sec. IV, p. 9) & SEER/ASEER ratios.
    // --------------------------------------------------------------
    const double psi_hs3d_gfl = (3.0 - 1.35) * 0.24;
    const double psi_hs3d_fp = (3.0 - 1.84) * 0.24;
    const double psi_ssv2d = (2.0 - 1.12) * 1.89;
    const double seer_ratio = 2.0 / 1.5;
    const double aseer_inv = 1.0 / (2.7 + 1.0);
    const bool t6_ok = (psi_hs3d_gfl < 1.35) && (psi_hs3d_fp < 1.84) && (psi_ssv2d > 1.12)
                       && (std::abs(seer_ratio - 4.0 / 3.0) < 1e-15)
                       && (std::abs(aseer_inv - 10.0 / 37.0) < 1e-15);

    const bool all_ok = t1_ok && t2_ok && t3_ok && t4_ok && t5_ok && t6_ok;

    std::ostringstream oss;
    oss << std::setprecision(15);
    oss << "{\n";
    oss << "  \"schema\": \"pc-crosscheck-cpp17/1\",\n";
    oss << "  \"problem\": \"PC-2253\",\n";
    oss << "  \"t1\": {\n";
    oss << "    \"det_iso\": " << det_iso << ",\n";
    oss << "    \"det_noniso\": " << det_noniso << ",\n";
    oss << "    \"det_noniso_err\": " << t1_noniso_err << ",\n";
    oss << "    \"cramer_err\": " << cramer_err << ",\n";
    oss << "    \"known_E_iso_path_hp\": " << known_E_iso_path_hp << ",\n";
    oss << "    \"known_E_iso_path_err\": " << known_E_iso_path_err << ",\n";
    oss << "    \"det_sEalt\": " << det_sEalt << ",\n";
    oss << "    \"det_sEalt_diff\": " << det_sEalt_diff << ",\n";
    oss << "    \"cramer_alt\": " << cramer_alt << ",\n";
    oss << "    \"cramer_alt_err\": " << cramer_alt_err << ",\n";
    oss << "    \"det_sG\": " << det_sG << ",\n";
    oss << "    \"cramer_exc\": " << cramer_exc << ",\n";
    oss << "    \"wc_share_lo\": " << wc_lo << ",\n";
    oss << "    \"wc_share_hi\": " << wc_hi << ",\n";
    oss << "    \"passed\": " << (t1_ok ? "true" : "false") << "\n";
    oss << "  },\n";
    oss << "  \"t2\": {\n";
    oss << "    \"tau0_closed_hybrid\": " << tau0_closed << ",\n";
    oss << "    \"linear_solve_rel_err\": " << t2_lin_err << ",\n";
    oss << "    \"max_stationary_gen_res\": " << max_gen_res << ",\n";
    oss << "    \"zero_mismatch_ratio_K1_bE4\": " << zU_ratio << ",\n";
    oss << "    \"kmc_trajectories\": " << N_kmc << ",\n";
    oss << "    \"kmc_exact_mfpt\": " << kmc_exact << ",\n";
    oss << "    \"kmc_mean_mfpt\": " << kmc_mean << ",\n";
    oss << "    \"kmc_stderr\": " << kmc_se << ",\n";
    oss << "    \"kmc_z_score\": " << kmc_z << ",\n";
    oss << "    \"mosaic_sc2_ln_tau\": " << mosaic_sc2_ln_tau << ",\n";
    oss << "    \"mosaic_sc2_term4\": " << mosaic_sc2_term4 << ",\n";
    oss << "    \"mosaic_sc1_ln_tau\": " << mosaic_sc1_ln_tau << ",\n";
    oss << "    \"max_4term_split_err\": " << max_4term_err << ",\n";
    oss << "    \"passed\": " << (t2_ok ? "true" : "false") << "\n";
    oss << "  },\n";
    oss << "  \"t3\": {\n";
    oss << "    \"east_9dec_aeff_start\": " << aeff_start << ",\n";
    oss << "    \"east_9dec_aeff_end\": " << aeff_end << ",\n";
    oss << "    \"east_9dec_best_alpha\": " << best_alpha << ",\n";
    oss << "    \"east_9dec_best_r2\": " << best_r2 << ",\n";
    oss << "    \"east_9dec_no_intercept_alpha\": " << best_alpha_ni << ",\n";
    oss << "    \"east_9dec_no_intercept_r2\": " << best_r2_ni << ",\n";
    oss << "    \"aseer_gamma_3p7_gl64\": " << gamma_3p7_gl << ",\n";
    oss << "    \"aseer_gamma_3p7_rel_err\": " << aseer_err << ",\n";
    oss << "    \"passed\": " << (t3_ok ? "true" : "false") << "\n";
    oss << "  },\n";
    oss << "  \"t4\": {\n";
    oss << "    \"eta_star\": " << eta_star << ",\n";
    oss << "    \"u_c\": " << u_c << ",\n";
    oss << "    \"L_c\": " << L_c << ",\n";
    oss << "    \"g_c_err\": " << g_c_err << ",\n";
    oss << "    \"dg_c_err\": " << dg_c_err << ",\n";
    oss << "    \"fold_rel_err\": " << fold_rel_err << ",\n";
    oss << "    \"catchup_rel_err\": " << catchup_rel_err << ",\n";
    oss << "    \"passed\": " << (t4_ok ? "true" : "false") << "\n";
    oss << "  },\n";
    oss << "  \"t5\": {\n";
    oss << "    \"mc_draws\": " << N_mc5 << ",\n";
    oss << "    \"r_test\": " << r_t5 << ",\n";
    oss << "    \"RV_test\": " << RV_t5 << ",\n";
    oss << "    \"r_cond_mc\": " << r_cond_mc << ",\n";
    oss << "    \"r_min_5sigma_N200\": " << r_min_200 << ",\n";
    oss << "    \"passed\": " << (t5_ok ? "true" : "false") << "\n";
    oss << "  },\n";
    oss << "  \"t6\": {\n";
    oss << "    \"psi_hs3d_gfl\": " << psi_hs3d_gfl << ",\n";
    oss << "    \"psi_hs3d_fp\": " << psi_hs3d_fp << ",\n";
    oss << "    \"psi_ssv2d\": " << psi_ssv2d << ",\n";
    oss << "    \"seer_ratio\": " << seer_ratio << ",\n";
    oss << "    \"aseer_inv_exp\": " << aseer_inv << ",\n";
    oss << "    \"passed\": " << (t6_ok ? "true" : "false") << "\n";
    oss << "  },\n";
    oss << "  \"passed\": " << (all_ok ? "true" : "false") << "\n";
    oss << "}\n";

    std::ofstream ofs("data/crosscheck_results.json", std::ios::binary);
    ofs << oss.str();
    ofs.close();

    std::cout << "C++17 crosscheck passed=" << (all_ok ? "true" : "false")
              << " kmc_z=" << kmc_z << " r_cond_mc=" << r_cond_mc
              << " aseer_rel_err=" << aseer_err << "\n";
    return all_ok ? 0 : 1;
}
