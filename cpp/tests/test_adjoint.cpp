#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "lattice/adjoint.hpp"
#include "lattice/greeks.hpp"

namespace {

int g_failures = 0;

void check_close(double aad, double fd, double abs_tol, double rel_tol, const char* label) {
    const double diff = std::abs(aad - fd);
    const double limit = abs_tol + rel_tol * std::max(std::abs(aad), std::abs(fd));
    if (!std::isfinite(aad) || !std::isfinite(fd) || diff > limit) {
        std::cerr << "[FAIL] " << label << ": aad=" << aad << " fd=" << fd << " diff=" << diff
                  << " limit=" << limit << "\n";
        ++g_failures;
    }
}

void verify_case(const char* name, const lattice::OptionSpec& opt, const lattice::Market& mkt,
                 const std::vector<lattice::Dividend>& divs, const lattice::TreeConfig& cfg) {
    const lattice::FiniteDiffConfig fd_cfg{1.0e-5, 1.0e-5, 1.0e-5, 1.0 / 365.0, 1.0e-4};
    const lattice::AdjointResult aad = lattice::price_adjoint(opt, mkt, divs, cfg);
    const lattice::Greeks fd = lattice::greeks_fd(opt, mkt, divs, cfg, fd_cfg);

    check_close(aad.price, fd.price, 1.0e-12, 1.0e-12, name);
    check_close(aad.delta, fd.delta, 5.0e-4, 2.0e-3, name);
    check_close(aad.vega, fd.vega, 2.0e-3, 2.0e-3, name);
    check_close(aad.rho, fd.rho, 2.0e-3, 2.0e-3, name);
    check_close(aad.div_sensitivity, fd.div_sensitivity, 5.0e-4, 2.0e-3, name);
}

} // namespace

int main() {
    using namespace lattice;

    // 1. European call & put (^SPX-like) under both CRR and Leisen-Reimer
    {
        const Market spx{6000.0, 0.043, 0.013, 0.16};
        const OptionSpec call{6050.0, 0.5, OptionType::Call, OptionStyle::European};
        const OptionSpec put{5950.0, 0.5, OptionType::Put, OptionStyle::European};

        verify_case("SPX Euro Call CRR", call, spx, {}, TreeConfig{250, TreeMethod::CRR});
        verify_case("SPX Euro Put CRR", put, spx, {}, TreeConfig{250, TreeMethod::CRR});
        verify_case("SPX Euro Call LR", call, spx, {}, TreeConfig{151, TreeMethod::LeisenReimer});
        verify_case("SPX Euro Put LR", put, spx, {}, TreeConfig{151, TreeMethod::LeisenReimer});
    }

    // 2. American put (strong early exercise boundary) under CRR & Leisen-Reimer
    {
        const Market mkt{100.0, 0.055, 0.0, 0.28};
        const OptionSpec put{108.0, 0.75, OptionType::Put, OptionStyle::American};

        verify_case("American Put CRR", put, mkt, {}, TreeConfig{300, TreeMethod::CRR});
        verify_case("American Put LR", put, mkt, {}, TreeConfig{201, TreeMethod::LeisenReimer});
    }

    // 3. Cheniere (LNG) American call with quarterly discrete dividends (early exercise before ex-dates)
    {
        const Market lng{220.0, 0.043, 0.0, 0.28};
        const std::vector<Dividend> divs = {
            {0.15, 0.625},
            {0.40, 0.625},
            {0.65, 0.625},
            {0.90, 0.625},
        };
        const OptionSpec call_itm{195.0, 1.0, OptionType::Call, OptionStyle::American};
        const OptionSpec call_atm{220.0, 1.0, OptionType::Call, OptionStyle::American};

        verify_case("LNG ITM Amer Call Divs CRR", call_itm, lng, divs,
                    TreeConfig{300, TreeMethod::CRR});
        verify_case("LNG ATM Amer Call Divs CRR", call_atm, lng, divs,
                    TreeConfig{300, TreeMethod::CRR});
        verify_case("LNG ATM Amer Call Divs LR", call_atm, lng, divs,
                    TreeConfig{201, TreeMethod::LeisenReimer});
    }

    // 4. Cheniere deep ITM call with large dividend (guaranteed early exercise)
    {
        const Market lng_big{220.0, 0.04, 0.0, 0.24};
        const std::vector<Dividend> big_divs = {{0.25, 4.0}, {0.75, 4.0}};
        const OptionSpec deep_call{185.0, 1.0, OptionType::Call, OptionStyle::American};

        verify_case("LNG Deep ITM Early-Ex Call CRR", deep_call, lng_big, big_divs,
                    TreeConfig{300, TreeMethod::CRR});
    }

    // 5. UNG American put with negative carry q = -0.18
    {
        const Market ung{14.5, 0.043, -0.18, 0.55};
        const OptionSpec put{15.5, 0.5, OptionType::Put, OptionStyle::American};
        verify_case("UNG Negative-q Amer Put CRR", put, ung, {}, TreeConfig{300, TreeMethod::CRR});
    }

    if (g_failures == 0) {
        std::cout << "[PASS] test_adjoint\n";
        return EXIT_SUCCESS;
    }
    return EXIT_FAILURE;
}
