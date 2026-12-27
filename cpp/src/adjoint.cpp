#include "lattice/adjoint.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "lattice/dividends.hpp"
#include "lattice/tree.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace lattice {

namespace {

constexpr double kTimeEps = 1.0e-12;

/// Triangular offset for node (k, j), 0 <= j <= k <= N.
inline std::size_t tri_offset(int k) noexcept {
    return static_cast<std::size_t>(k) * static_cast<std::size_t>(k + 1) / 2U;
}

/// Peizer-Pratt Method 2 inversion h^{-1}(z; n) and its exact derivative dh^{-1}/dz.
std::pair<double, double> peizer_pratt_val_and_deriv(double z, int n) noexcept {
    const double nf = static_cast<double>(n);
    const double denom = nf + (1.0 / 3.0) + (0.1 / (nf + 1.0));
    const double c = (nf + (1.0 / 6.0)) / (denom * denom);
    const double cz2 = c * z * z;
    const double expo = std::exp(-cz2);
    // Use -expm1(-cz2) to preserve full float64 precision near z = 0 (ATM).
    const double one_minus_e = std::max(0.0, -std::expm1(-cz2));
    const double root = std::sqrt(one_minus_e);
    const double sign = (z >= 0.0) ? 1.0 : -1.0;
    const double val = 0.5 + 0.5 * sign * root;

    // Smooth analytic limit at z -> 0: dh/dz -> sqrt(c) / 2.
    double deriv = 0.0;
    if (std::abs(z) < 1.0e-7 || root < 1.0e-12) {
        deriv = 0.5 * std::sqrt(c);
    } else {
        deriv = (c * std::abs(z) * expo) / (2.0 * root);
    }
    return {val, deriv};
}

struct AdjointWorkspace {
    std::vector<double> pv_rem;
    std::vector<double> v_tape;
    // Bit-packed exercise flags: 1 bit per node -> (N+1)(N+2)/2 bits (~62 KB at N = 1,000).
    std::vector<std::uint64_t> ex_bits;
    std::vector<double> adj_cur;
    std::vector<double> adj_next;
    std::vector<double> bar_pv_rem;

    void resize_flags(std::size_t total_nodes) {
        const std::size_t n_words = (total_nodes + 63U) / 64U;
        if (ex_bits.size() < n_words) {
            ex_bits.resize(n_words);
        }
        std::fill_n(ex_bits.begin(), n_words, 0ULL);
    }

    inline void set_exercised(std::size_t idx) noexcept {
        ex_bits[idx >> 6U] |= (1ULL << (idx & 63U));
    }

    inline bool is_exercised(std::size_t idx) const noexcept {
        return ((ex_bits[idx >> 6U] >> (idx & 63U)) & 1ULL) != 0ULL;
    }
};

AdjointResult price_adjoint_impl(const OptionSpec& option, const Market& market,
                                 std::span<const Dividend> dividends, const TreeConfig& config,
                                 AdjointWorkspace& ws) {
    AdjointResult out{};
    if (option.maturity <= 0.0) {
        out.price = intrinsic_value(market.spot, option.strike, option.type);
        const double phi = payoff_sign(option.type);
        out.delta = (out.price > 0.0) ? phi : 0.0;
        return out;
    }

    const LatticeParams params = build_lattice_params(option, market, dividends, config);
    const int n = params.steps;
    const double dt = params.dt;
    const double s_star = params.s_star;
    const double u = params.u;
    const double d = params.d;
    const double ratio = u / d;
    const double p = params.p;
    const double one_minus_p = 1.0 - p;
    const double disc = params.discount;
    const double strike = option.strike;
    const double phi = payoff_sign(option.type);
    const bool is_call = (option.type == OptionType::Call);
    const bool is_american = (option.style == OptionStyle::American);

    if (s_star <= 0.0) {
        out.price = price_tree(option, market, dividends, config);
        return out;
    }

    const bool has_amer_divs = is_american && !dividends.empty();
    if (has_amer_divs) {
        fill_pv_dividends_schedule(dividends, market.rate, option.maturity, n, ws.pv_rem);
    }

    // Forward pass: reuse workspace triangular tape for V_{k,j} and bit-packed exercise flags.
    const std::size_t total_nodes = tri_offset(n + 1);
    if (ws.v_tape.size() < total_nodes) {
        ws.v_tape.resize(total_nodes);
    }
    ws.resize_flags(total_nodes);
    double* const v_tape = ws.v_tape.data();

    // Terminal layer k = n.
    {
        const std::size_t base_n = tri_offset(n);
        double spot_j = s_star * std::pow(d, n);
        for (int j = 0; j <= n; ++j) {
            const auto ju = static_cast<std::size_t>(j);
            const double payoff = is_call ? (spot_j - strike) : (strike - spot_j);
            if (payoff > 0.0) {
                v_tape[base_n + ju] = payoff;
                ws.set_exercised(base_n + ju);
            } else {
                v_tape[base_n + ju] = 0.0;
            }
            spot_j *= ratio;
        }
    }

    // Backward induction storing tape and bit-packed exercise decisions.
    for (int k = n - 1; k >= 0; --k) {
        const std::size_t base_k = tri_offset(k);
        const std::size_t base_next = tri_offset(k + 1);
        const double div_pv_k = has_amer_divs ? ws.pv_rem[static_cast<std::size_t>(k)] : 0.0;
        double s_node = is_american ? (s_star * std::pow(d, k)) : 0.0;

        for (int j = 0; j <= k; ++j) {
            const auto ju = static_cast<std::size_t>(j);
            const double cont =
                disc * (p * v_tape[base_next + ju + 1U] + one_minus_p * v_tape[base_next + ju]);
            if (is_american) {
                const double full_spot = s_node + div_pv_k;
                const double ex = is_call ? (full_spot - strike) : (strike - full_spot);
                if (ex > cont && ex > 0.0) {
                    v_tape[base_k + ju] = ex;
                    ws.set_exercised(base_k + ju);
                } else {
                    v_tape[base_k + ju] = cont;
                }
                s_node *= ratio;
            } else {
                v_tape[base_k + ju] = cont;
            }
        }
    }

    out.price = v_tape[0];

    // Reverse sweep (k = 0 -> n): propagate adjoints from V_{0,0} with bar{V}_{0,0} = 1.
    const auto n_plus_1 = static_cast<std::size_t>(n + 1);
    if (ws.adj_cur.size() < n_plus_1) {
        ws.adj_cur.resize(n_plus_1);
        ws.adj_next.resize(n_plus_1);
        ws.bar_pv_rem.resize(n_plus_1);
    }
    ws.adj_cur[0] = 1.0;
    if (has_amer_divs) {
        std::fill_n(ws.bar_pv_rem.begin(), n_plus_1, 0.0);
    }

    double bar_s_star = 0.0;
    double bar_u = 0.0;
    double bar_d = 0.0;
    double bar_p = 0.0;
    double bar_disc = 0.0;

    const double inv_u = 1.0 / u;
    const double inv_d = 1.0 / d;

    for (int k = 0; k < n; ++k) {
        std::fill_n(ws.adj_next.begin(), static_cast<std::size_t>(k + 2), 0.0);
        const std::size_t base_k = tri_offset(k);
        const std::size_t base_next = tri_offset(k + 1);

        double m_kj = is_american ? std::pow(d, k) : 0.0;
        const double disc_p = disc * p;
        const double disc_1mp = disc * one_minus_p;

        for (int j = 0; j <= k; ++j) {
            const auto ju = static_cast<std::size_t>(j);
            const double w = ws.adj_cur[ju];
            if (w != 0.0) {
                if (ws.is_exercised(base_k + ju)) {
                    const double w_phi = w * phi;
                    bar_s_star += w_phi * m_kj;
                    if (has_amer_divs) {
                        ws.bar_pv_rem[static_cast<std::size_t>(k)] += w_phi;
                    }
                    const double w_phi_s = w_phi * s_star * m_kj;
                    bar_u += w_phi_s * static_cast<double>(j) * inv_u;
                    bar_d += w_phi_s * static_cast<double>(k - j) * inv_d;
                } else {
                    const double v_up = v_tape[base_next + ju + 1U];
                    const double v_dn = v_tape[base_next + ju];
                    bar_disc += w * (p * v_up + one_minus_p * v_dn);
                    bar_p += w * disc * (v_up - v_dn);
                    ws.adj_next[ju + 1U] += w * disc_p;
                    ws.adj_next[ju] += w * disc_1mp;
                }
            }
            if (is_american) {
                m_kj *= ratio;
            }
        }
        ws.adj_cur.swap(ws.adj_next);
    }

    // Terminal layer k = n adjoints.
    {
        const std::size_t base_n = tri_offset(n);
        double m_nj = std::pow(d, n);
        for (int j = 0; j <= n; ++j) {
            const auto ju = static_cast<std::size_t>(j);
            const double w = ws.adj_cur[ju];
            if (w != 0.0 && ws.is_exercised(base_n + ju)) {
                const double w_phi = w * phi;
                bar_s_star += w_phi * m_nj;
                const double w_phi_s = w_phi * s_star * m_nj;
                bar_u += w_phi_s * static_cast<double>(j) * inv_u;
                bar_d += w_phi_s * static_cast<double>(n - j) * inv_d;
            }
            m_nj *= ratio;
        }
    }

    // Chain rule through lattice parameterisation (CRR or Leisen-Reimer).
    const double growth = std::exp((market.rate - market.yield) * dt);
    const double ddisc_dr = -dt * disc;

    double du_ds_star = 0.0;
    double dd_ds_star = 0.0;
    double dp_ds_star = 0.0;
    double du_dsigma = 0.0;
    double dd_dsigma = 0.0;
    double dp_dsigma = 0.0;
    double du_dr = 0.0;
    double dd_dr = 0.0;
    double dp_dr = 0.0;

    bool used_lr = false;
    if (config.method == TreeMethod::LeisenReimer && market.volatility > 1.0e-12) {
        const double sqrt_t = std::sqrt(option.maturity);
        const double sig_sqrt_t = market.volatility * sqrt_t;
        const double d1 =
            (std::log(s_star / strike) +
             (market.rate - market.yield + 0.5 * market.volatility * market.volatility) *
                 option.maturity) /
            sig_sqrt_t;
        const double d2 = d1 - sig_sqrt_t;
        const auto [p_val, dp_dd2] = peizer_pratt_val_and_deriv(d2, n);
        const auto [pp_val, dpp_dd1] = peizer_pratt_val_and_deriv(d1, n);

        if (p_val > 1.0e-12 && p_val < 1.0 - 1.0e-12 && pp_val > 1.0e-12 &&
            pp_val < 1.0 - 1.0e-12) {
            used_lr = true;
            // Partials of d1 and d2 w.r.t. (s_star, sigma, r).
            const double dd1_ds_star = 1.0 / (s_star * sig_sqrt_t);
            const double dd2_ds_star = dd1_ds_star;

            const double dd1_dsigma = (-d1 / market.volatility) + sqrt_t;
            const double dd2_dsigma = dd1_dsigma - sqrt_t;

            const double dd1_dr = sqrt_t / market.volatility;
            const double dd2_dr = dd1_dr;

            // u = growth * (p' / p), d = growth * ((1 - p') / (1 - p)).
            const double du_dpp = growth / p_val;
            const double du_dp = -growth * pp_val / (p_val * p_val);
            const double dd_dpp = -growth / (1.0 - p_val);
            const double dd_dp = growth * (1.0 - pp_val) / ((1.0 - p_val) * (1.0 - p_val));

            dp_ds_star = dp_dd2 * dd2_ds_star;
            const double dpp_ds_star = dpp_dd1 * dd1_ds_star;
            du_ds_star = du_dpp * dpp_ds_star + du_dp * dp_ds_star;
            dd_ds_star = dd_dpp * dpp_ds_star + dd_dp * dp_ds_star;

            dp_dsigma = dp_dd2 * dd2_dsigma;
            const double dpp_dsigma = dpp_dd1 * dd1_dsigma;
            du_dsigma = du_dpp * dpp_dsigma + du_dp * dp_dsigma;
            dd_dsigma = dd_dpp * dpp_dsigma + dd_dp * dp_dsigma;

            dp_dr = dp_dd2 * dd2_dr;
            const double dpp_dr = dpp_dd1 * dd1_dr;
            du_dr = dt * u + du_dpp * dpp_dr + du_dp * dp_dr;
            dd_dr = dt * d + dd_dpp * dpp_dr + dd_dp * dp_dr;
        }
    }

    if (!used_lr) {
        // Exact CRR Jacobians.
        const double sqrt_dt = std::sqrt(dt);
        du_dsigma = sqrt_dt * u;
        dd_dsigma = -sqrt_dt * d;
        const double denom = u - d;
        if (std::abs(denom) > 1.0e-15) {
            const double dp_du = -p / denom;
            const double dp_dd = -(1.0 - p) / denom;
            dp_dsigma = dp_du * du_dsigma + dp_dd * dd_dsigma;
            dp_dr = (dt * growth) / denom;
        }
    }

    // Total sensitivity w.r.t. escrowed spot S*.
    const double bar_s_star_total =
        bar_s_star + bar_u * du_ds_star + bar_d * dd_ds_star + bar_p * dp_ds_star;

    // Delta = dV/dS = dV/dS* * (dS*/dS = 1).
    out.delta = bar_s_star_total;

    // Vega = dV/dsigma.
    out.vega = bar_u * du_dsigma + bar_d * dd_dsigma + bar_p * dp_dsigma;

    // Rho = dV/dr (tree discounting + growth/p + escrowed dividend discounting terms!).
    double rho_total = bar_disc * ddisc_dr + bar_u * du_dr + bar_d * dd_dr + bar_p * dp_dr;

    // Discrete dividend sensitivities and dividend discounting contribution to rho.
    double total_div_sens = 0.0;
    for (const auto& div : dividends) {
        if (div.amount > 0.0 && div.t > kTimeEps && div.t <= option.maturity + kTimeEps) {
            const double df0 = std::exp(-market.rate * div.t);
            // dS*/dD_m = -exp(-r * t_m), dS*/dr += +t_m * D_m * exp(-r * t_m).
            double dv_dd_m = -bar_s_star_total * df0;
            rho_total += bar_s_star_total * div.t * div.amount * df0;

            if (has_amer_divs) {
                for (int k = 0; k < n; ++k) {
                    const double bpk = ws.bar_pv_rem[static_cast<std::size_t>(k)];
                    if (bpk == 0.0) {
                        continue;
                    }
                    const double t_k = static_cast<double>(k) * dt;
                    if (div.t > t_k + kTimeEps) {
                        const double tau = div.t - t_k;
                        const double dfk = std::exp(-market.rate * tau);
                        dv_dd_m += bpk * dfk;
                        rho_total -= bpk * tau * div.amount * dfk;
                    }
                }
            }
            total_div_sens += dv_dd_m;
        }
    }

    out.rho = rho_total;
    out.div_sensitivity = total_div_sens;
    return out;
}

} // namespace

AdjointResult price_adjoint(const OptionSpec& option, const Market& market,
                            std::span<const Dividend> dividends, const TreeConfig& config) {
    AdjointWorkspace ws;
    return price_adjoint_impl(option, market, dividends, config, ws);
}

double adjoint_gamma(const OptionSpec& option, const Market& market,
                     std::span<const Dividend> dividends, const TreeConfig& config,
                     double spot_rel_bump) {
    // Central difference of two adjoint deltas (two extra AAD passes).
    const double ds = std::max(spot_rel_bump * market.spot, 1.0e-4);
    Market m_up = market;
    Market m_dn = market;
    m_up.spot = market.spot + ds;
    m_dn.spot = std::max(market.spot - ds, 1.0e-6);

    AdjointWorkspace ws;
    const double d_up = price_adjoint_impl(option, m_up, dividends, config, ws).delta;
    const double d_dn = price_adjoint_impl(option, m_dn, dividends, config, ws).delta;
    return (d_up - d_dn) / (m_up.spot - m_dn.spot);
}

std::vector<AdjointResult> price_adjoint_batch(const OptionBatch& batch, const TreeConfig& config,
                                               int num_threads) {
    batch.validate();
    const std::size_t count = batch.size();
    std::vector<AdjointResult> results(count);
    if (count == 0) {
        return results;
    }

    const bool has_dividends = !batch.div_offsets.empty();

#ifdef _OPENMP
    const int threads = (num_threads > 0) ? num_threads : omp_get_max_threads();
#pragma omp parallel num_threads(threads)
    {
        std::vector<Dividend> local_divs;
        AdjointWorkspace ws;
#pragma omp for schedule(dynamic, 32)
        for (std::ptrdiff_t idx = 0; idx < static_cast<std::ptrdiff_t>(count); ++idx) {
            const auto i = static_cast<std::size_t>(idx);
            const OptionSpec opt{
                batch.strikes[i],
                batch.maturities[i],
                batch.is_call[i] ? OptionType::Call : OptionType::Put,
                batch.is_american[i] ? OptionStyle::American : OptionStyle::European,
            };
            const Market mkt{
                batch.spots[i],
                batch.rates[i],
                batch.yields[i],
                batch.volatilities[i],
            };
            local_divs.clear();
            if (has_dividends) {
                const auto start = batch.div_offsets[i];
                const auto end = batch.div_offsets[i + 1];
                for (std::int32_t d = start; d < end; ++d) {
                    local_divs.push_back(Dividend{batch.div_times[static_cast<std::size_t>(d)],
                                                  batch.div_amounts[static_cast<std::size_t>(d)]});
                }
            }
            results[i] = price_adjoint_impl(opt, mkt, local_divs, config, ws);
        }
    }
#else
    (void)num_threads;
    std::vector<Dividend> local_divs;
    AdjointWorkspace ws;
    for (std::size_t i = 0; i < count; ++i) {
        const OptionSpec opt{
            batch.strikes[i],
            batch.maturities[i],
            batch.is_call[i] ? OptionType::Call : OptionType::Put,
            batch.is_american[i] ? OptionStyle::American : OptionStyle::European,
        };
        const Market mkt{
            batch.spots[i],
            batch.rates[i],
            batch.yields[i],
            batch.volatilities[i],
        };
        local_divs.clear();
        if (has_dividends) {
            const auto start = batch.div_offsets[i];
            const auto end = batch.div_offsets[i + 1];
            for (std::int32_t d = start; d < end; ++d) {
                local_divs.push_back(Dividend{batch.div_times[static_cast<std::size_t>(d)],
                                              batch.div_amounts[static_cast<std::size_t>(d)]});
            }
        }
        results[i] = price_adjoint_impl(opt, mkt, local_divs, config, ws);
    }
#endif

    return results;
}

} // namespace lattice
