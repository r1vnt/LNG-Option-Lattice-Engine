#pragma once

#include <span>
#include <vector>

#include "lattice/batch.hpp"
#include "lattice/types.hpp"

namespace lattice {

struct AdjointResult {
    double price{0.0};
    double delta{0.0};           // dV/dS
    double vega{0.0};            // dV/dsigma
    double rho{0.0};             // dV/dr (includes dividend discounting terms)
    double div_sensitivity{0.0}; // Sum_m dV/dD_m (parallel shift across active dividends)
};

/// Hand-written reverse-mode Adjoint (AAD) binomial pricer.
/// Forward pass records node values and exercise flags; a single reverse sweep computes
/// exact price, delta, vega, rho, and discrete dividend sensitivity.
AdjointResult price_adjoint(const OptionSpec& option, const Market& market,
                            std::span<const Dividend> dividends = {},
                            const TreeConfig& config = {});

/// Batch AAD pricer parallelised over options with OpenMP.
std::vector<AdjointResult> price_adjoint_batch(const OptionBatch& batch,
                                               const TreeConfig& config = {},
                                               int num_threads = 0);

} // namespace lattice
