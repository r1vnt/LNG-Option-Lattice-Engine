#include <cmath>
#include <cstdlib>
#include <iostream>

#include "lattice/black_scholes.hpp"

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

    // 1. Known textbook reference value (S=100, K=100, T=1, r=0.05, q=0, sigma=0.20)
    // Exact BS call = 10.450583572185565, put = 5.573526022256971
    {
        const Market mkt{100.0, 0.05, 0.0, 0.20};
        const OptionSpec call{100.0, 1.0, OptionType::Call, OptionStyle::European};
        const OptionSpec put{100.0, 1.0, OptionType::Put, OptionStyle::European};

        const BSResult c = black_scholes_greeks(call, mkt);
        const BSResult p = black_scholes_greeks(put, mkt);

        check_near(c.price, 10.4505835722, 1.0e-8, "BS ATM call price");
        check_near(p.price, 5.5735260223, 1.0e-8, "BS ATM put price");
        check_near(c.price - p.price, mkt.spot - call.strike * std::exp(-mkt.rate * call.maturity),
                   1.0e-10, "Put-call parity (q=0)");
        check_near(c.delta - p.delta, 1.0, 1.0e-10, "Delta parity (q=0)");
        check_near(c.gamma, p.gamma, 1.0e-10, "Gamma equality");
        check_near(c.vega, p.vega, 1.0e-10, "Vega equality");
    }

    // 2. Put-call parity with positive yield q (SPY) and negative yield q (UNG contango)
    for (double q : {0.015, -0.18}) {
        const Market mkt{215.0, 0.043, q, 0.34};
        const OptionSpec call{210.0, 0.75, OptionType::Call, OptionStyle::European};
        const OptionSpec put{210.0, 0.75, OptionType::Put, OptionStyle::European};

        const double c = black_scholes_price(call, mkt);
        const double p = black_scholes_price(put, mkt);
        const double rhs = mkt.spot * std::exp(-q * call.maturity) -
                           call.strike * std::exp(-mkt.rate * call.maturity);
        check_near(c - p, rhs, 1.0e-10, "Merton put-call parity (positive/negative q)");
    }

    // 3. Analytical Greeks vs central finite differences on BS price (negative q = -0.15)
    {
        const Market mkt{14.5, 0.043, -0.15, 0.55};
        const OptionSpec opt{15.0, 0.5, OptionType::Call, OptionStyle::European};
        const BSResult g = black_scholes_greeks(opt, mkt);

        const double ds = 1.0e-4;
        Market m_up = mkt;
        Market m_dn = mkt;
        m_up.spot += ds;
        m_dn.spot -= ds;
        const double fd_delta = (black_scholes_price(opt, m_up) - black_scholes_price(opt, m_dn)) /
                                (2.0 * ds);
        const double fd_gamma =
            (black_scholes_price(opt, m_up) - 2.0 * g.price + black_scholes_price(opt, m_dn)) /
            (ds * ds);

        const double dv = 1.0e-5;
        m_up = mkt;
        m_dn = mkt;
        m_up.volatility += dv;
        m_dn.volatility -= dv;
        const double fd_vega =
            (black_scholes_price(opt, m_up) - black_scholes_price(opt, m_dn)) / (2.0 * dv);

        const double dr = 1.0e-5;
        m_up = mkt;
        m_dn = mkt;
        m_up.rate += dr;
        m_dn.rate -= dr;
        const double fd_rho =
            (black_scholes_price(opt, m_up) - black_scholes_price(opt, m_dn)) / (2.0 * dr);

        const double dt = 1.0e-5;
        OptionSpec o_up = opt;
        OptionSpec o_dn = opt;
        o_up.maturity += dt;
        o_dn.maturity -= dt;
        const double fd_theta =
            -(black_scholes_price(o_up, mkt) - black_scholes_price(o_dn, mkt)) / (2.0 * dt);

        check_near(g.delta, fd_delta, 1.0e-6, "BS delta vs FD");
        check_near(g.gamma, fd_gamma, 1.0e-4, "BS gamma vs FD");
        check_near(g.vega, fd_vega, 1.0e-5, "BS vega vs FD");
        check_near(g.rho, fd_rho, 1.0e-5, "BS rho vs FD");
        check_near(g.theta, fd_theta, 1.0e-4, "BS theta vs FD");
    }

    if (g_failures == 0) {
        std::cout << "[PASS] test_black_scholes\n";
        return EXIT_SUCCESS;
    }
    return EXIT_FAILURE;
}
