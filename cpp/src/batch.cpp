#include "lattice/batch.hpp"

#include <stdexcept>
#include <vector>

#include "lattice/tree.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace lattice {

void BatchView::validate() const {
    if (count > 0 && (!spots || !strikes || !maturities || !rates || !yields || !volatilities ||
                      !is_call || !is_american)) {
        throw std::invalid_argument("BatchView pointers must be non-null when count > 0");
    }

    if (div_offsets != nullptr) {
        if (div_offsets[0] != 0) {
            throw std::invalid_argument("BatchView div_offsets[0] must be 0");
        }
        for (std::size_t i = 0; i < count; ++i) {
            if (div_offsets[i] < 0 || div_offsets[i] > div_offsets[i + 1]) {
                throw std::invalid_argument("BatchView div_offsets must be non-decreasing");
            }
        }
        if (static_cast<std::size_t>(div_offsets[count]) != num_dividends) {
            throw std::invalid_argument(
                "BatchView div_offsets[count] must equal num_dividends");
        }
        if (num_dividends > 0 && (!div_times || !div_amounts)) {
            throw std::invalid_argument(
                "BatchView div_times and div_amounts must be non-null when num_dividends > 0");
        }
    } else if (num_dividends > 0) {
        throw std::invalid_argument("BatchView has dividend data but null div_offsets");
    }
}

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

BatchView OptionBatch::view() const noexcept {
    BatchView v{};
    v.spots = spots.data();
    v.strikes = strikes.data();
    v.maturities = maturities.data();
    v.rates = rates.data();
    v.yields = yields.data();
    v.volatilities = volatilities.data();
    v.is_call = is_call.data();
    v.is_american = is_american.data();
    v.count = spots.size();
    if (!div_offsets.empty()) {
        v.div_offsets = div_offsets.data();
        v.div_times = div_times.data();
        v.div_amounts = div_amounts.data();
        v.num_dividends = div_times.size();
    }
    return v;
}

void set_num_threads(int num_threads) {
    if (num_threads <= 0) {
        throw std::invalid_argument("num_threads must be positive");
    }
#ifdef _OPENMP
    omp_set_num_threads(num_threads);
#else
    (void)num_threads;
#endif
}

void price_batch_into(const BatchView& batch, double* out_prices, const TreeConfig& config,
                      int num_threads) {
    batch.validate();
    const std::size_t count = batch.size();
    if (count == 0) {
        return;
    }
    if (out_prices == nullptr) {
        throw std::invalid_argument("out_prices must be non-null");
    }

    const bool has_dividends = (batch.div_offsets != nullptr);

#ifdef _OPENMP
    const int threads = (num_threads > 0) ? num_threads : omp_get_max_threads();
#pragma omp parallel num_threads(threads)
    {
        TreeScratch scratch;
        std::vector<Dividend> local_divs;
#pragma omp for schedule(dynamic, 32)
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

            out_prices[i] = price_tree(opt, mkt, local_divs, config, scratch);
        }
    }
#else
    (void)num_threads;
    TreeScratch scratch;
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
        out_prices[i] = price_tree(opt, mkt, local_divs, config, scratch);
    }
#endif
}

std::vector<double> price_batch(const OptionBatch& batch, const TreeConfig& config,
                                int num_threads) {
    batch.validate();
    std::vector<double> prices(batch.size(), 0.0);
    price_batch_into(batch.view(), prices.data(), config, num_threads);
    return prices;
}

} // namespace lattice
