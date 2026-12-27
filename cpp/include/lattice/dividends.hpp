#pragma once

#include <cstddef>
#include <span>
#include <vector>

#include "lattice/types.hpp"

namespace lattice {

/// Present value at t = 0 of all discrete dividends with 0 < t_m <= maturity.
double pv_dividends(std::span<const Dividend> dividends, double rate, double maturity) noexcept;

/// Escrowed (dividend-free) spot S* = max(S - PV(D), 0).
double escrowed_spot(double spot, std::span<const Dividend> dividends, double rate,
                     double maturity) noexcept;

/// Remaining present value of discrete dividends at time t_k:
///     PV_rem(t_k) = sum_{t_k < t_m <= maturity} D_m * exp(-r * (t_m - t_k)).
/// Note strict inequality t_k < t_m: at t_k < t_m the stock is still cum-dividend;
/// once t_k >= t_m the dividend has gone ex-dividend and is excluded.
double pv_dividends_remaining(std::span<const Dividend> dividends, double rate, double maturity,
                              double t_k) noexcept;

/// Concise alias matching pv_remaining(divs, r, t, T).
inline double pv_remaining(std::span<const Dividend> dividends, double rate, double t,
                           double maturity) noexcept {
    return pv_dividends_remaining(dividends, rate, maturity, t);
}

/// Precompute PV_rem(t_k) for every step k = 0..steps (length steps + 1).
std::vector<double> pv_dividends_schedule(std::span<const Dividend> dividends, double rate,
                                          double maturity, int steps);

/// Fill an existing buffer of size >= steps + 1 with PV_rem(t_k) for k = 0..steps.
void fill_pv_dividends_schedule(std::span<const Dividend> dividends, double rate, double maturity,
                                int steps, std::vector<double>& out);

} // namespace lattice
