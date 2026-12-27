#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "lattice/types.hpp"

namespace lattice {

/// Non-owning Struct-of-Arrays view for zero-copy batch pricing (e.g., from NumPy buffers).
struct BatchView {
    const double* spots{nullptr};
    const double* strikes{nullptr};
    const double* maturities{nullptr};
    const double* rates{nullptr};
    const double* yields{nullptr};
    const double* volatilities{nullptr};
    const std::uint8_t* is_call{nullptr};
    const std::uint8_t* is_american{nullptr};
    std::size_t count{0};

    // Optional CSR-style discrete dividends: div_offsets has length count + 1 when non-null.
    const std::int32_t* div_offsets{nullptr};
    const double* div_times{nullptr};
    const double* div_amounts{nullptr};
    std::size_t num_dividends{0};

    std::size_t size() const noexcept { return count; }
    bool empty() const noexcept { return count == 0; }

    /// Validate non-null pointers and CSR offset monotonicity; throws std::invalid_argument.
    void validate() const;
};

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

    /// Non-owning zero-copy view of this batch's buffers.
    BatchView view() const noexcept;
};

using BatchInput = OptionBatch;

/// Set the default OpenMP thread count for subsequent parallel batch calls.
void set_num_threads(int num_threads);

/// Price a non-owning BatchView directly into caller-allocated output buffer (length view.size()).
void price_batch_into(const BatchView& batch, double* out_prices, const TreeConfig& config = {},
                      int num_threads = 0);

/// Price a batch of options in parallel with OpenMP (dynamic scheduling + per-thread scratch).
/// If num_threads > 0, overrides OpenMP thread count for this call.
std::vector<double> price_batch(const OptionBatch& batch, const TreeConfig& config = {},
                                int num_threads = 0);

/// Convenience overload matching price_batch(batch, N, method).
inline std::vector<double> price_batch(const BatchInput& batch, int steps, Method method,
                                       int num_threads = 0) {
    return price_batch(batch, TreeConfig{steps, method}, num_threads);
}

} // namespace lattice
