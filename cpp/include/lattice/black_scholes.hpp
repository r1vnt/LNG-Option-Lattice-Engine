#pragma once

#include "lattice/types.hpp"

namespace lattice {

struct BSResult {
    double price{0.0};
    double delta{0.0};
    double gamma{0.0};
    double vega{0.0};
    double theta{0.0}; // Per year (dV/dT with negative sign, i.e., dV/dt)
    double rho{0.0};
};

/// Standard normal probability density function phi(x).
double norm_pdf(double x) noexcept;

/// Standard normal cumulative distribution function Phi(x).
double norm_cdf(double x) noexcept;

/// Merton Black-Scholes European option price with continuous yield q (supports q < 0).
double black_scholes_price(const OptionSpec& option, const Market& market);

/// Merton Black-Scholes European option price and analytical Greeks.
BSResult black_scholes_greeks(const OptionSpec& option, const Market& market);

} // namespace lattice
