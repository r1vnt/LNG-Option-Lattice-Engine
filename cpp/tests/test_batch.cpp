#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "lattice/adjoint.hpp"
#include "lattice/batch.hpp"
#include "lattice/greeks.hpp"
#include "lattice/tree.hpp"

namespace {

int g_failures = 0;

void check_near(double actual, double expected, double tol, const char* label) {
    if (!std::isfinite(actual) || std::abs(actual - expected) > tol) {
        std::cerr << "[FAIL] " << label << ": actual=" << actual << " expected=" << expected
                  << " diff=" << std::abs(actual - expected) << " tol=" << tol << "\n";
        ++g_failures;
    }
}

} // namespace

int main() {
    using namespace lattice;

    // Build a heterogeneous batch covering LNG (discrete divs), UNG (negative q), SPY, and ^SPX.
    OptionBatch batch;
    batch.div_offsets.push_back(0);

    const int n_options = 64;
    std::vector<std::vector<Dividend>> per_option_divs(static_cast<std::size_t>(n_options));

    for (int i = 0; i < n_options; ++i) {
        const int kind = i % 4;
        if (kind == 0) {
            // LNG American call with quarterly discrete dividends
            batch.spots.push_back(215.0 + 0.5 * (i % 7));
            batch.strikes.push_back(200.0 + 5.0 * (i % 6));
            batch.maturities.push_back(0.5 + 0.1 * (i % 5));
            batch.rates.push_back(0.043);
            batch.yields.push_back(0.0);
            batch.volatilities.push_back(0.28 + 0.01 * (i % 5));
            batch.is_call.push_back(1);
            batch.is_american.push_back(1);
            per_option_divs[static_cast<std::size_t>(i)] = {{0.15, 0.625}, {0.40, 0.625},
                                                            {0.65, 0.625}};
        } else if (kind == 1) {
            // UNG American put with negative carry q < 0
            batch.spots.push_back(14.5);
            batch.strikes.push_back(12.0 + 1.0 * (i % 6));
            batch.maturities.push_back(0.25 + 0.15 * (i % 4));
            batch.rates.push_back(0.043);
            batch.yields.push_back(-0.18);
            batch.volatilities.push_back(0.55);
            batch.is_call.push_back(0);
            batch.is_american.push_back(1);
        } else if (kind == 2) {
            // SPY American put with discrete dividend
            batch.spots.push_back(600.0);
            batch.strikes.push_back(580.0 + 10.0 * (i % 5));
            batch.maturities.push_back(0.4);
            batch.rates.push_back(0.043);
            batch.yields.push_back(0.0);
            batch.volatilities.push_back(0.16);
            batch.is_call.push_back(0);
            batch.is_american.push_back(1);
            per_option_divs[static_cast<std::size_t>(i)] = {{0.20, 1.80}};
        } else {
            // ^SPX European call
            batch.spots.push_back(6010.0);
            batch.strikes.push_back(5900.0 + 50.0 * (i % 5));
            batch.maturities.push_back(0.5);
            batch.rates.push_back(0.043);
            batch.yields.push_back(0.013);
            batch.volatilities.push_back(0.15);
            batch.is_call.push_back(1);
            batch.is_american.push_back(0);
        }

        for (const auto& d : per_option_divs[static_cast<std::size_t>(i)]) {
            batch.div_times.push_back(d.t);
            batch.div_amounts.push_back(d.amount);
        }
        batch.div_offsets.push_back(static_cast<std::int32_t>(batch.div_times.size()));
    }

    const TreeConfig cfg{150, TreeMethod::CRR};

    // 1. Batch prices must equal single-option price_tree bit-for-bit across 1, 2, and all threads.
    const std::vector<double> p_t1 = price_batch(batch, 150, Method::CRR, 1);
    const std::vector<double> p_t2 = price_batch(batch, 150, Method::CRR, 2);
    const std::vector<double> p_all = price_batch(batch, 150, Method::CRR, 0);

    for (std::size_t i = 0; i < batch.size(); ++i) {
        const OptionSpec opt{
            batch.strikes[i],
            batch.maturities[i],
            batch.is_call[i] ? OptionType::Call : OptionType::Put,
            batch.is_american[i] ? OptionStyle::American : OptionStyle::European,
        };
        const Market mkt{batch.spots[i], batch.rates[i], batch.yields[i], batch.volatilities[i]};
        const double single = price_tree(opt, mkt, per_option_divs[i], cfg);

        check_near(p_t1[i], single, 1.0e-14, "Batch(1 thread) == single price_tree");
        check_near(p_t2[i], p_t1[i], 0.0, "Batch(2 threads) bit-identical to Batch(1 thread)");
        check_near(p_all[i], p_t1[i], 0.0, "Batch(all threads) bit-identical to Batch(1 thread)");
    }

    // 2. Batch AAD invariance across thread counts.
    const auto aad_t1 = price_adjoint_batch(batch, cfg, 1);
    const auto aad_t4 = price_adjoint_batch(batch, cfg, 4);
    for (std::size_t i = 0; i < batch.size(); ++i) {
        check_near(aad_t4[i].price, aad_t1[i].price, 0.0, "AAD batch price thread-invariant");
        check_near(aad_t4[i].delta, aad_t1[i].delta, 0.0, "AAD batch delta thread-invariant");
        check_near(aad_t4[i].vega, aad_t1[i].vega, 0.0, "AAD batch vega thread-invariant");
        check_near(aad_t4[i].rho, aad_t1[i].rho, 0.0, "AAD batch rho thread-invariant");
        check_near(aad_t4[i].div_sensitivity, aad_t1[i].div_sensitivity, 0.0,
                   "AAD batch div_sensitivity thread-invariant");
    }

    if (g_failures == 0) {
        std::cout << "[PASS] test_batch\n";
        return EXIT_SUCCESS;
    }
    return EXIT_FAILURE;
}
