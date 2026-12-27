#include "lattice/batch.hpp"

#include <stdexcept>
#include <vector>

#include "lattice/tree.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace lattice {

void OptionBatch::validate() const {
    const std::size_t n = spots.size();
    if (strikes.size() != n || maturities.size() != n || rates.size() != n || yields.size() != n ||
        volatilities.size() != n || is_call.size() != n || is_american.size() != n) {
        throw std::invalid_argument("OptionBatch arrays must all have the same length");
    }

    if (div_times.size() != div_amounts.size()) {
        throw std::invalid_argument("OptionBatch div_times and div_amounts must have equal length");
    }

    if (!div_offsets.empty()) {
        if (div_offsets.size() != n + 1) {
            throw std::invalid_argument("OptionBatch div_offsets must have length size() + 1");
        }
        if (div_offsets.front() != 0) {
            throw std::invalid_argument("OptionBatch div_offsets[0] must be 0");
        }
        for (std::size_t i = 0; i < n; ++i) {
            if (div_offsets[i] < 0 || div_offsets[i] > div_offsets[i + 1]) {
                throw std::invalid_argument("OptionBatch div_offsets must be non-decreasing");
            }
        }
        if (static_cast<std::size_t>(div_offsets.back()) != div_times.size()) {
            throw std::invalid_argument(
                "OptionBatch div_offsets.back() must equal div_times.size()");
        }
    } else if (!div_times.empty()) {
        throw std::invalid_argument("OptionBatch has dividend data but empty div_offsets");
    }
}

std::vector<double> price_batch(const OptionBatch& batch, const TreeConfig& config,
                                int num_threads) {
    batch.validate();
    const std::size_t count = batch.size();
    std::vector<double> prices(count, 0.0);
    if (count == 0) {
        return prices;
    }

    const bool has_dividends = !batch.div_offsets.empty();

#ifdef _OPENMP
    const int threads = (num_threads > 0) ? num_threads : omp_get_max_threads();
#pragma omp parallel num_threads(threads)
    {
        std::vector<Dividend> local_divs;
#pragma omp for schedule(static)
        for (std::ptrdiff_t idx = 0; idx < static_cast<std::ptrdiff_t>(count); ++idx) {
            const auto i = static_cast<std::size_t>(idx);
            const OptionSpec opt{
                batch.strikes[i],
                batch.maturities[i],
                batch.is_call[i] ? OptionType::Call : OptionType::Put,
                batch.is_american[i] ? OptionStyle::American : OptionStyle::European,
            };
            const Market mkt{
                batch.spots[i],
                batch.rates[i],
                batch.yields[i],
                batch.volatilities[i],
            };

            local_divs.clear();
            if (has_dividends) {
                const auto start = batch.div_offsets[i];
                const auto end = batch.div_offsets[i + 1];
                local_divs.reserve(static_cast<std::size_t>(end - start));
                for (std::int32_t d = start; d < end; ++d) {
                    local_divs.push_back(Dividend{batch.div_times[static_cast<std::size_t>(d)],
                                                  batch.div_amounts[static_cast<std::size_t>(d)]});
                }
            }

            prices[i] = price_tree(opt, mkt, local_divs, config);
        }
    }
#else
    (void)num_threads;
    std::vector<Dividend> local_divs;
    for (std::size_t i = 0; i < count; ++i) {
        const OptionSpec opt{
            batch.strikes[i],
            batch.maturities[i],
            batch.is_call[i] ? OptionType::Call : OptionType::Put,
            batch.is_american[i] ? OptionStyle::American : OptionStyle::European,
        };
        const Market mkt{
            batch.spots[i],
            batch.rates[i],
            batch.yields[i],
            batch.volatilities[i],
        };

        local_divs.clear();
        if (has_dividends) {
            const auto start = batch.div_offsets[i];
            const auto end = batch.div_offsets[i + 1];
            for (std::int32_t d = start; d < end; ++d) {
                local_divs.push_back(Dividend{batch.div_times[static_cast<std::size_t>(d)],
                                              batch.div_amounts[static_cast<std::size_t>(d)]});
            }
        }
        prices[i] = price_tree(opt, mkt, local_divs, config);
    }
#endif

    return prices;
}

} // namespace lattice
