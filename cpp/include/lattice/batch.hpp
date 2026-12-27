#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "lattice/types.hpp"

namespace lattice {

/// Struct-of-Arrays (SoA) batch of options with CSR-style discrete dividend arrays.
/// For option i in [0, size()):
///   dividends span indices [div_offsets[i], div_offsets[i + 1]) in div_times / div_amounts.
struct OptionBatch {
    std::vector<double> spots;
    std::vector<double> strikes;
    std::vector<double> maturities;
    std::vector<double> rates;
    std::vector<double> yields;
    std::vector<double> volatilities;
    std::vector<std::uint8_t> is_call;     // 1 = Call, 0 = Put
    std::vector<std::uint8_t> is_american; // 1 = American, 0 = European

    // CSR-style discrete dividends: div_offsets has length size() + 1 (or empty if no dividends).
    std::vector<std::int32_t> div_offsets;
    std::vector<double> div_times;
    std::vector<double> div_amounts;

    std::size_t size() const noexcept { return spots.size(); }
    bool empty() const noexcept { return spots.empty(); }

    /// Validate array lengths and CSR offset monotonicity; throws std::invalid_argument on mismatch.
    void validate() const;
};

/// Price a batch of options in parallel with OpenMP.
/// If num_threads > 0, overrides OpenMP thread count for this call.
std::vector<double> price_batch(const OptionBatch& batch, const TreeConfig& config = {},
                                int num_threads = 0);

} // namespace lattice
