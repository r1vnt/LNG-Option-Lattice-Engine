#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

#include "lattice/adjoint.hpp"
#include "lattice/black_scholes.hpp"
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
                 const std::vector<lattice::Dividend>& divs, const lattice::TreeConfig& cfg,
                 double tol = 1.0e-5) {
    // Tight central-difference bumps so O(h^2) truncation stays well below 1e-6 on smooth nodes.
    const lattice::FiniteDiffConfig fd_cfg{1.0e-6, 1.0e-6, 1.0e-6, 1.0 / 365.0, 1.0e-6};
    const lattice::AdjointResult aad = lattice::price_adjoint(opt, mkt, divs, cfg);
    const lattice::Greeks fd = lattice::greeks_fd(opt, mkt, divs, cfg, fd_cfg);

    check_close(aad.price, fd.price, 1.0e-12, 1.0e-12, name);
    check_close(aad.delta, fd.delta, tol, tol, name);
    check_close(aad.vega, fd.vega, tol, tol, name);
    check_close(aad.rho, fd.rho, tol, tol, name);
    check_close(aad.div_sensitivity, fd.div_sensitivity, tol, tol, name);
}

} // namespace

int main() {
    using namespace lattice;

    // 1. European call & put (^SPX-like) under both CRR and Leisen-Reimer: AAD == FD to 1e-6
    {
        const Market spx{6000.0, 0.043, 0.013, 0.16};
        const OptionSpec call{6050.0, 0.5, OptionType::Call, OptionStyle::European};
        const OptionSpec put{5950.0, 0.5, OptionType::Put, OptionStyle::European};

        verify_case("SPX Euro Call CRR (1e-6)", call, spx, {}, TreeConfig{250, TreeMethod::CRR},
                    1.0e-6);
        verify_case("SPX Euro Put CRR (1e-6)", put, spx, {}, TreeConfig{250, TreeMethod::CRR},
                    1.0e-6);
        verify_case("SPX Euro Call LR (1e-6)", call, spx, {},
                    TreeConfig{151, TreeMethod::LeisenReimer}, 1.0e-6);
        verify_case("SPX Euro Put LR (1e-6)", put, spx, {},
                    TreeConfig{151, TreeMethod::LeisenReimer}, 1.0e-6);
    }

    // 2. American put (strong early exercise boundary) under CRR & Leisen-Reimer: AAD == FD to 1e-6
    {
        const Market mkt{100.0, 0.055, 0.0, 0.28};
        const OptionSpec put{108.0, 0.75, OptionType::Put, OptionStyle::American};

        verify_case("American Put CRR (1e-6)", put, mkt, {}, TreeConfig{300, TreeMethod::CRR},
                    1.0e-6);
        verify_case("American Put LR (1e-6)", put, mkt, {},
                    TreeConfig{201, TreeMethod::LeisenReimer}, 1.0e-6);

        // Gamma in C++ via central difference of two adjoint deltas
        const double g_aad = adjoint_gamma(put, mkt, {}, TreeConfig{300, TreeMethod::CRR}, 0.01);
        const double g_bs = black_scholes_greeks(
                                OptionSpec{108.0, 0.75, OptionType::Put, OptionStyle::European},
                                mkt)
                                .gamma;
        if (!std::isfinite(g_aad) || g_aad <= 0.0 || std::abs(g_aad - g_bs) > 0.02) {
            std::cerr << "[FAIL] adjoint_gamma American put: g_aad=" << g_aad << " g_bs=" << g_bs
                      << "\n";
            ++g_failures;
        }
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

        verify_case("LNG ITM Amer Call Divs CRR (1e-6)", call_itm, lng, divs,
                    TreeConfig{300, TreeMethod::CRR}, 1.0e-6);
        verify_case("LNG ATM Amer Call Divs CRR (1e-6)", call_atm, lng, divs,
                    TreeConfig{300, TreeMethod::CRR}, 1.0e-6);
        verify_case("LNG ATM Amer Call Divs LR (1e-6)", call_atm, lng, divs,
                    TreeConfig{201, TreeMethod::LeisenReimer}, 1.0e-6);
    }

    // 4. Cheniere deep ITM call with large dividend (guaranteed early exercise)
    {
        const Market lng_big{220.0, 0.04, 0.0, 0.24};
        const std::vector<Dividend> big_divs = {{0.25, 4.0}, {0.75, 4.0}};
        const OptionSpec deep_call{185.0, 1.0, OptionType::Call, OptionStyle::American};

        verify_case("LNG Deep ITM Early-Ex Call CRR (1e-6)", deep_call, lng_big, big_divs,
                    TreeConfig{300, TreeMethod::CRR}, 1.0e-6);
    }

    // 5. UNG American put with negative carry q = -0.18
    {
        const Market ung{14.5, 0.043, -0.18, 0.55};
        const OptionSpec put{15.5, 0.5, OptionType::Put, OptionStyle::American};
        verify_case("UNG Negative-q Amer Put CRR (1e-6)", put, ung, {},
                    TreeConfig{300, TreeMethod::CRR}, 1.0e-6);
    }

    if (g_failures == 0) {
        std::cout << "[PASS] test_adjoint\n";
        return EXIT_SUCCESS;
    }
    return EXIT_FAILURE;
}
