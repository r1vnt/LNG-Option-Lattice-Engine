#pragma once

#include <span>
#include <vector>

#include "lattice/types.hpp"

namespace lattice {

struct LatticeParams {
    int steps{0}; // Effective step count (Leisen-Reimer enforces odd N)
    double dt{0.0};
    double u{1.0};
    double d{1.0};
    double p{0.5};
    double discount{1.0};
    double s_star{0.0}; // Escrowed spot S - PV(D)
};

struct ExerciseBoundaryResult {
    double price{0.0};
    int steps{0};
    /// Time t_k (years) for each step k = 0..steps.
    std::vector<double> times;
    /// Earliest optimal exercise stock price S_k* at step k (NaN when no node exercises at step k).
    std::vector<double> boundary_spot;
    /// Number of lattice nodes exercising early at each step k.
    std::vector<int> exercise_counts;
};

struct TreeScratch {
    std::vector<double> values;
    std::vector<double> pv_rem;
};

/// Compute effective step count (Leisen-Reimer rounds even N up to N + 1).
int effective_steps(int steps, TreeMethod method) noexcept;

/// Build CRR or Leisen-Reimer lattice parameters around escrowed spot S*.
LatticeParams build_lattice_params(const OptionSpec& option, const Market& market,
                                   std::span<const Dividend> dividends, const TreeConfig& config);

/// Price a single option reusing caller-owned scratch buffers (zero reallocation per call).
double price_tree(const OptionSpec& option, const Market& market,
                  std::span<const Dividend> dividends, const TreeConfig& config,
                  TreeScratch& scratch);

/// Price a single European or American option with optional discrete escrowed dividends.
/// Uses one reused 1D std::vector<double> for backward induction.
double price_tree(const OptionSpec& option, const Market& market,
                  std::span<const Dividend> dividends = {}, const TreeConfig& config = {});

/// Price an American/European option and extract the optimal early-exercise boundary per step.
ExerciseBoundaryResult price_tree_with_boundary(const OptionSpec& option, const Market& market,
                                                std::span<const Dividend> dividends = {},
                                                const TreeConfig& config = {});

} // namespace lattice
