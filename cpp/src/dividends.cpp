#include "lattice/dividends.hpp"

#include <algorithm>
#include <cmath>

namespace lattice {

namespace {

constexpr double kTimeEps = 1.0e-12;

} // namespace

double pv_dividends(std::span<const Dividend> dividends, double rate, double maturity) noexcept {
    if (dividends.empty() || maturity <= 0.0) {
        return 0.0;
    }
    double pv = 0.0;
    for (const auto& div : dividends) {
        if (div.amount > 0.0 && div.t > kTimeEps && div.t <= maturity + kTimeEps) {
            pv += div.amount * std::exp(-rate * div.t);
        }
    }
    return pv;
}

double escrowed_spot(double spot, std::span<const Dividend> dividends, double rate,
                     double maturity) noexcept {
    const double adjusted = spot - pv_dividends(dividends, rate, maturity);
    return adjusted > 0.0 ? adjusted : 0.0;
}

double pv_dividends_remaining(std::span<const Dividend> dividends, double rate, double maturity,
                              double t_k) noexcept {
    if (dividends.empty() || maturity <= 0.0) {
        return 0.0;
    }
    double pv = 0.0;
    for (const auto& div : dividends) {
        if (div.amount > 0.0 && div.t > t_k + kTimeEps && div.t <= maturity + kTimeEps) {
            pv += div.amount * std::exp(-rate * (div.t - t_k));
        }
    }
    return pv;
}

void fill_pv_dividends_schedule(std::span<const Dividend> dividends, double rate, double maturity,
                                int steps, std::vector<double>& out) {
    out.assign(static_cast<std::size_t>(steps + 1), 0.0);
    if (dividends.empty() || maturity <= 0.0 || steps <= 0) {
        return;
    }
    const double dt = maturity / static_cast<double>(steps);
    for (int k = 0; k < steps; ++k) {
        const double t_k = static_cast<double>(k) * dt;
        out[static_cast<std::size_t>(k)] = pv_dividends_remaining(dividends, rate, maturity, t_k);
    }
    out[static_cast<std::size_t>(steps)] = 0.0;
}

std::vector<double> pv_dividends_schedule(std::span<const Dividend> dividends, double rate,
                                          double maturity, int steps) {
    std::vector<double> schedule;
    fill_pv_dividends_schedule(dividends, rate, maturity, steps, schedule);
    return schedule;
}

} // namespace lattice
