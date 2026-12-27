#include "lattice/greeks.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "lattice/tree.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace lattice {

Greeks greeks_fd(const OptionSpec& option, const Market& market,
                 std::span<const Dividend> dividends, const TreeConfig& config,
                 const FiniteDiffConfig& fd_config) {
    Greeks g{};
    const double base_price = price_tree(option, market, dividends, config);
    g.price = base_price;

    // Delta and Gamma via central differences in spot S.
    const double ds = std::max(fd_config.spot_rel_bump * market.spot, 1.0e-4);
    Market m_s_up = market;
    Market m_s_dn = market;
    m_s_up.spot = market.spot + ds;
    m_s_dn.spot = std::max(market.spot - ds, 1.0e-6);
    const double actual_ds_dn = market.spot - m_s_dn.spot;
    const double v_s_up = price_tree(option, m_s_up, dividends, config);
    const double v_s_dn = price_tree(option, m_s_dn, dividends, config);
    g.delta = (v_s_up - v_s_dn) / (ds + actual_ds_dn);
    if (std::abs(actual_ds_dn - ds) < 1.0e-12) {
        g.gamma = (v_s_up - 2.0 * base_price + v_s_dn) / (ds * ds);
    }

    // Vega via central differences in volatility sigma.
    const double dvol = fd_config.vol_bump;
    Market m_v_up = market;
    Market m_v_dn = market;
    m_v_up.volatility = market.volatility + dvol;
    m_v_dn.volatility = std::max(market.volatility - dvol, 1.0e-6);
    const double v_vol_up = price_tree(option, m_v_up, dividends, config);
    const double v_vol_dn = price_tree(option, m_v_dn, dividends, config);
    g.vega = (v_vol_up - v_vol_dn) / (m_v_up.volatility - m_v_dn.volatility);

    // Rho via central differences in risk-free rate r.
    const double dr = fd_config.rate_bump;
    Market m_r_up = market;
    Market m_r_dn = market;
    m_r_up.rate = market.rate + dr;
    m_r_dn.rate = market.rate - dr;
    const double v_r_up = price_tree(option, m_r_up, dividends, config);
    const double v_r_dn = price_tree(option, m_r_dn, dividends, config);
    g.rho = (v_r_up - v_r_dn) / (2.0 * dr);

    // Theta = dV/dt = -dV/dT (holding calendar ex-dates fixed by shifting t_m with T).
    if (option.maturity > 0.0) {
        const double dt_bump = std::min(fd_config.time_bump, 0.5 * option.maturity);
        if (dt_bump > 1.0e-9) {
            OptionSpec opt_shorter = option;
            opt_shorter.maturity = option.maturity - dt_bump;

            std::vector<Dividend> divs_shorter;
            divs_shorter.reserve(dividends.size());
            for (const auto& d : dividends) {
                const double t_new = d.t - dt_bump;
                if (t_new > 1.0e-12) {
                    divs_shorter.push_back(Dividend{t_new, d.amount});
                }
            }
            const double v_shorter = price_tree(opt_shorter, market, divs_shorter, config);
            // Forward-in-time difference: (V(t + dt) - V(t)) / dt
            g.theta = (v_shorter - base_price) / dt_bump;
        }
    }

    // Parallel discrete dividend sensitivity dV/dD across active dividends (0 < t_m <= T).
    bool has_active_div = false;
    double min_active_amt = 0.0;
    for (const auto& d : dividends) {
        if (d.amount > 0.0 && d.t > 1.0e-12 && d.t <= option.maturity + 1.0e-12) {
            if (!has_active_div || d.amount < min_active_amt) {
                min_active_amt = d.amount;
            }
            has_active_div = true;
        }
    }

    if (has_active_div) {
        const double dd = std::min(fd_config.div_bump, 0.5 * min_active_amt);
        if (dd > 1.0e-12) {
            std::vector<Dividend> divs_up(dividends.begin(), dividends.end());
            std::vector<Dividend> divs_dn(dividends.begin(), dividends.end());
            for (std::size_t i = 0; i < dividends.size(); ++i) {
                if (dividends[i].amount > 0.0 && dividends[i].t > 1.0e-12 &&
                    dividends[i].t <= option.maturity + 1.0e-12) {
                    divs_up[i].amount += dd;
                    divs_dn[i].amount -= dd;
                }
            }
            const double v_d_up = price_tree(option, market, divs_up, config);
            const double v_d_dn = price_tree(option, market, divs_dn, config);
            g.div_sensitivity = (v_d_up - v_d_dn) / (2.0 * dd);
        }
    }

    return g;
}

std::vector<Greeks> greeks_fd_batch(const OptionBatch& batch, const TreeConfig& config,
                                    const FiniteDiffConfig& fd_config, int num_threads) {
    batch.validate();
    const std::size_t count = batch.size();
    std::vector<Greeks> results(count);
    if (count == 0) {
        return results;
    }

    const bool has_dividends = !batch.div_offsets.empty();

#ifdef _OPENMP
    const int threads = (num_threads > 0) ? num_threads : omp_get_max_threads();
#pragma omp parallel num_threads(threads)
    {
        std::vector<Dividend> local_divs;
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
            results[i] = greeks_fd(opt, mkt, local_divs, config, fd_config);
        }
    }
#else
    (void)num_threads;
    std::vector<Dividend> local_divs;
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
        results[i] = greeks_fd(opt, mkt, local_divs, config, fd_config);
    }
#endif

    return results;
}

} // namespace lattice
