#pragma once

#include <span>
#include <vector>

#include "lattice/batch.hpp"
#include "lattice/types.hpp"

namespace lattice {

struct Greeks {
    double price{0.0};
    double delta{0.0};
    double gamma{0.0};
    double vega{0.0};
    double theta{0.0};           // dV/dt = -dV/dT (per year)
    double rho{0.0};             // dV/dr
    double div_sensitivity{0.0}; // Parallel shift dV/dD across active discrete dividends
};

struct FiniteDiffConfig {
    double spot_rel_bump{1.0e-4};  // Relative spot bump: dS = max(1e-4 * S, 1e-4)
    double vol_bump{1.0e-4};       // Absolute volatility bump: dsigma = 1e-4
    double rate_bump{1.0e-4};      // Absolute rate bump: dr = 1e-4 (1 bp)
    double time_bump{1.0 / 365.0}; // dT (1 calendar day)
    double div_bump{1.0e-4};       // Parallel cash dividend bump dD = 1e-4
};

/// Compute price and central finite-difference Greeks for a single option.
Greeks greeks_fd(const OptionSpec& option, const Market& market,
                 std::span<const Dividend> dividends = {}, const TreeConfig& config = {},
                 const FiniteDiffConfig& fd_config = {});

/// Compute central finite-difference Greeks for a batch of options using OpenMP.
std::vector<Greeks> greeks_fd_batch(const OptionBatch& batch, const TreeConfig& config = {},
                                    const FiniteDiffConfig& fd_config = {}, int num_threads = 0);

} // namespace lattice
