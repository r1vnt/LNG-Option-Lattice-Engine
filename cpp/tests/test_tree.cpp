#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

#include "lattice/black_scholes.hpp"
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

    // 1. European CRR converges to Black-Scholes within 1 cent ($0.01) at N = 1,000;
    //    Leisen-Reimer within 1 cent ($0.01) at N = 101.
    {
        const Market mkt{100.0, 0.05, 0.01, 0.25};
        const OptionSpec call{105.0, 1.0, OptionType::Call, OptionStyle::European};
        const OptionSpec put{105.0, 1.0, OptionType::Put, OptionStyle::European};

        const double bs_c = black_scholes_price(call, mkt);
        const double bs_p = black_scholes_price(put, mkt);

        const double crr_c = price_tree(call, mkt, {}, TreeConfig{1000, TreeMethod::CRR});
        const double crr_p = price_tree(put, mkt, {}, TreeConfig{1000, TreeMethod::CRR});
        const double lr_c = price_tree(call, mkt, {}, TreeConfig{101, TreeMethod::LeisenReimer});
        const double lr_p = price_tree(put, mkt, {}, TreeConfig{101, TreeMethod::LeisenReimer});

        check_near(crr_c, bs_c, 0.01, "CRR European call within 1 cent at N=1000");
        check_near(crr_p, bs_p, 0.01, "CRR European put within 1 cent at N=1000");
        check_near(lr_c, bs_c, 0.01, "LR European call within 1 cent at N=101");
        check_near(lr_p, bs_p, 0.01, "LR European put within 1 cent at N=101");

        // European put-call parity on the lattice (without discrete dividends)
        const double rhs = mkt.spot * std::exp(-mkt.yield * call.maturity) -
                           call.strike * std::exp(-mkt.rate * call.maturity);
        check_near(crr_c - crr_p, rhs, 1.0e-10, "CRR European put-call parity");
        check_near(lr_c - lr_p, rhs, 1.0e-10, "LR European put-call parity");
    }

    // 2. American bounds & early exercise premium on non-dividend put and zero-dividend call
    {
        const Market mkt{100.0, 0.06, 0.0, 0.25};
        const OptionSpec euro_put{110.0, 1.0, OptionType::Put, OptionStyle::European};
        const OptionSpec amer_put{110.0, 1.0, OptionType::Put, OptionStyle::American};
        const OptionSpec euro_call{100.0, 1.0, OptionType::Call, OptionStyle::European};
        const OptionSpec amer_call{100.0, 1.0, OptionType::Call, OptionStyle::American};

        const TreeConfig cfg{300, TreeMethod::CRR};
        const double ep = price_tree(euro_put, mkt, {}, cfg);
        const double ap = price_tree(amer_put, mkt, {}, cfg);
        const double ec = price_tree(euro_call, mkt, {}, cfg);
        const double ac = price_tree(amer_call, mkt, {}, cfg);

        check_true(ap > ep + 0.2, "American put has positive early-exercise premium");
        check_true(ap >= 10.0, "American put >= intrinsic value");
        check_near(ac, ec, 1.0e-12, "Non-dividend American call equals European call (Merton)");
    }

    // 3. Negative carry q down to -10% and -20% (UNG-style carry)
    for (double q_neg : {-0.10, -0.20}) {
        const Market ung_mkt{14.5, 0.043, q_neg, 0.55};
        const OptionSpec euro_call{15.0, 0.5, OptionType::Call, OptionStyle::European};
        const OptionSpec amer_call{15.0, 0.5, OptionType::Call, OptionStyle::American};
        const OptionSpec euro_put{16.0, 0.5, OptionType::Put, OptionStyle::European};
        const OptionSpec amer_put{16.0, 0.5, OptionType::Put, OptionStyle::American};

        const double bs_ec = black_scholes_price(euro_call, ung_mkt);
        const double lr_ec =
            price_tree(euro_call, ung_mkt, {}, TreeConfig{151, TreeMethod::LeisenReimer});
        const double lr_ac =
            price_tree(amer_call, ung_mkt, {}, TreeConfig{151, TreeMethod::LeisenReimer});
        const double lr_ep =
            price_tree(euro_put, ung_mkt, {}, TreeConfig{151, TreeMethod::LeisenReimer});
        const double lr_ap =
            price_tree(amer_put, ung_mkt, {}, TreeConfig{151, TreeMethod::LeisenReimer});

        check_near(lr_ec, bs_ec, 1.0e-3, "Negative-q European call matches Merton BS");
        check_near(lr_ac, lr_ec, 1.0e-12, "Negative-q American call equals European call");
        check_true(lr_ap >= lr_ep, "Negative-q American put >= European put");
    }

    // 4. Throws std::domain_error when dt is too large for drift (p outside (0, 1))
    {
        bool threw = false;
        try {
            const Market extreme_drift{100.0, 0.50, 0.0, 0.05};
            const OptionSpec opt{100.0, 1.0, OptionType::Call, OptionStyle::European};
            (void)price_tree(opt, extreme_drift, {}, TreeConfig{2, TreeMethod::CRR});
        } catch (const std::domain_error&) {
            threw = true;
        }
        check_true(threw, "CRR throws std::domain_error when p falls outside (0, 1)");
    }

    if (g_failures == 0) {
        std::cout << "[PASS] test_tree\n";
        return EXIT_SUCCESS;
    }
    return EXIT_FAILURE;
}
