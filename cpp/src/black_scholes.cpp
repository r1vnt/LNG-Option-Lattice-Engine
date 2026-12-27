#include "lattice/black_scholes.hpp"

#include <cmath>
#include <numbers>
#include <stdexcept>

namespace lattice {

namespace {

constexpr double kInvSqrt2Pi = 0.39894228040143267793994605993438;
constexpr double kInvSqrt2 = 0.70710678118654752440084436210485;

} // namespace

double norm_pdf(double x) noexcept {
    return kInvSqrt2Pi * std::exp(-0.5 * x * x);
}

double norm_cdf(double x) noexcept {
    return 0.5 * std::erfc(-x * kInvSqrt2);
}

BSResult black_scholes_greeks(const OptionSpec& option, const Market& market) {
    if (market.spot < 0.0 || option.strike <= 0.0) {
        throw std::invalid_argument("black_scholes requires spot >= 0 and strike > 0");
    }
    if (option.maturity < 0.0 || market.volatility < 0.0) {
        throw std::invalid_argument("black_scholes requires maturity >= 0 and volatility >= 0");
    }

    BSResult res{};
    const double s = market.spot;
    const double k = option.strike;
    const double t = option.maturity;
    const double r = market.rate;
    const double q = market.yield;
    const double sig = market.volatility;

    if (t <= 0.0 || s == 0.0) {
        res.price = intrinsic_value(s, k, option.type);
        if (option.type == OptionType::Call) {
            res.delta = (s > k) ? 1.0 : 0.0;
        } else {
            res.delta = (s < k) ? -1.0 : 0.0;
        }
        return res;
    }

    const double disc_r = std::exp(-r * t);
    const double disc_q = std::exp(-q * t);

    if (sig <= 1.0e-12) {
        const double fwd_diff = s * disc_q - k * disc_r;
        if (option.type == OptionType::Call) {
            if (fwd_diff > 0.0) {
                res.price = fwd_diff;
                res.delta = disc_q;
                res.rho = t * k * disc_r;
                res.theta = q * s * disc_q - r * k * disc_r;
            }
        } else {
            if (fwd_diff < 0.0) {
                res.price = -fwd_diff;
                res.delta = -disc_q;
                res.rho = -t * k * disc_r;
                res.theta = r * k * disc_r - q * s * disc_q;
            }
        }
        return res;
    }

    const double sqrt_t = std::sqrt(t);
    const double sig_sqrt_t = sig * sqrt_t;
    const double d1 = (std::log(s / k) + (r - q + 0.5 * sig * sig) * t) / sig_sqrt_t;
    const double d2 = d1 - sig_sqrt_t;

    const double pdf_d1 = norm_pdf(d1);
    const double cdf_d1 = norm_cdf(d1);
    const double cdf_d2 = norm_cdf(d2);

    res.gamma = (disc_q * pdf_d1) / (s * sig_sqrt_t);
    res.vega = s * disc_q * pdf_d1 * sqrt_t;

    const double common_theta = -(s * disc_q * pdf_d1 * sig) / (2.0 * sqrt_t);

    if (option.type == OptionType::Call) {
        res.price = s * disc_q * cdf_d1 - k * disc_r * cdf_d2;
        res.delta = disc_q * cdf_d1;
        res.theta = common_theta + q * s * disc_q * cdf_d1 - r * k * disc_r * cdf_d2;
        res.rho = k * t * disc_r * cdf_d2;
    } else {
        const double cdf_neg_d1 = norm_cdf(-d1);
        const double cdf_neg_d2 = norm_cdf(-d2);
        res.price = k * disc_r * cdf_neg_d2 - s * disc_q * cdf_neg_d1;
        res.delta = -disc_q * cdf_neg_d1;
        res.theta = common_theta - q * s * disc_q * cdf_neg_d1 + r * k * disc_r * cdf_neg_d2;
        res.rho = -k * t * disc_r * cdf_neg_d2;
    }

    return res;
}

double black_scholes_price(const OptionSpec& option, const Market& market) {
    return black_scholes_greeks(option, market).price;
}

} // namespace lattice
