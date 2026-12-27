#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "lattice/black_scholes.hpp"
#include "lattice/dividends.hpp"
#include "lattice/tree.hpp"

namespace {

int g_failures = 0;

void check_true(bool cond, const char* label) {
    if (!cond) {
        std::cerr << "[FAIL] " << label << "\n";
        ++g_failures;
    }
}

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

    // 1. European option with discrete dividends must equal BS on S* = S - PV(D).
    {
        const Market mkt{220.0, 0.043, 0.0, 0.28};
        const std::vector<Dividend> divs = {
            {0.15, 0.625},
            {0.40, 0.625},
            {0.65, 0.625},
            {0.90, 0.625},
            {1.20, 0.625}, // After maturity -> must be ignored
        };
        const OptionSpec euro_call{210.0, 1.0, OptionType::Call, OptionStyle::European};
        const OptionSpec euro_put{210.0, 1.0, OptionType::Put, OptionStyle::European};

        Market escrowed_mkt = mkt;
        escrowed_mkt.spot = escrowed_spot(mkt.spot, divs, mkt.rate, euro_call.maturity);

        const double bs_c = black_scholes_price(euro_call, escrowed_mkt);
        const double bs_p = black_scholes_price(euro_put, escrowed_mkt);

        const TreeConfig lr_cfg{201, TreeMethod::LeisenReimer};
        const double tree_c = price_tree(euro_call, mkt, divs, lr_cfg);
        const double tree_p = price_tree(euro_put, mkt, divs, lr_cfg);

        check_near(tree_c, bs_c, 1.0e-3, "European discrete-div call == BS(S - PV(D))");
        check_near(tree_p, bs_p, 1.0e-3, "European discrete-div put == BS(S - PV(D))");

        // European put-call parity WITH discrete dividends: C - P == (S - PV(D)) - K * exp(-rT)
        const double pcp_rhs =
            escrowed_mkt.spot - euro_call.strike * std::exp(-mkt.rate * euro_call.maturity);
        check_near(tree_c - tree_p, pcp_rhs, 1.0e-10, "European discrete-div put-call parity");
    }

    // 2. Single-dividend American call exercises ONLY at the step immediately before the ex-date.
    {
        const Market mkt{220.0, 0.04, 0.0, 0.25};
        const std::vector<Dividend> one_div = {{0.50, 4.0}};
        const OptionSpec amer_call{180.0, 1.0, OptionType::Call, OptionStyle::American};
        const int steps = 200; // ex-date sits at k = 100 -> early exercise strictly at k = 99
        const ExerciseBoundaryResult bnd =
            price_tree_with_boundary(amer_call, mkt, one_div, TreeConfig{steps, TreeMethod::CRR});

        check_true(bnd.exercise_counts[99] > 0,
                   "Single-dividend American call exercises right before ex-date (k=99)");
        int elsewhere = 0;
        for (int k = 0; k < steps; ++k) {
            if (k != 99) {
                elsewhere += bnd.exercise_counts[static_cast<std::size_t>(k)];
            }
        }
        check_true(elsewhere == 0,
                   "Single-dividend American call NEVER exercises on any other step");
    }

    // 3. Multi-dividend American call early exercise occurs ONLY immediately before ex-dates!
    //    Use a large discrete dividend ($4.00) on a deep ITM call so optimal early exercise
    //    is clearly triggered at the ex-date step, and verify ZERO early exercise elsewhere.
    {
        const Market mkt{220.0, 0.04, 0.0, 0.25};
        const std::vector<Dividend> divs = {
            {0.25, 4.0},
            {0.75, 4.0},
        };
        const OptionSpec amer_call{180.0, 1.0, OptionType::Call, OptionStyle::American};
        const OptionSpec euro_call{180.0, 1.0, OptionType::Call, OptionStyle::European};

        const int steps = 200; // dt = 0.005; ex-dates sit exactly at k=50 (t=0.25) and k=150 (t=0.75)
        const TreeConfig cfg{steps, TreeMethod::CRR};

        const double euro_price = price_tree(euro_call, mkt, divs, cfg);
        const ExerciseBoundaryResult bnd = price_tree_with_boundary(amer_call, mkt, divs, cfg);

        check_true(bnd.price > euro_price + 0.5,
                   "American call with discrete dividends exceeds European value");

        // Steps k = 49 (t = 0.245, just before t=0.25) and k = 149 (t = 0.745, just before t=0.75)
        // must exhibit early exercise, while ALL other interior steps k < steps must have ZERO!
        check_true(bnd.exercise_counts[49] > 0, "Early exercise occurs right before 1st ex-date");
        check_true(bnd.exercise_counts[149] > 0, "Early exercise occurs right before 2nd ex-date");

        int non_ex_step_exercises = 0;
        for (int k = 0; k < steps; ++k) {
            if (k != 49 && k != 149) {
                non_ex_step_exercises += bnd.exercise_counts[static_cast<std::size_t>(k)];
            }
        }
        check_true(non_ex_step_exercises == 0,
                   "American call NEVER exercises early on non-ex-dividend steps");
    }

    if (g_failures == 0) {
        std::cout << "[PASS] test_dividends\n";
        return EXIT_SUCCESS;
    }
    return EXIT_FAILURE;
}
