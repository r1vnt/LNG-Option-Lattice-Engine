#include <chrono>
#include <iomanip>
#include <iostream>
#include <vector>

#include "lattice/adjoint.hpp"
#include "lattice/batch.hpp"
#include "lattice/greeks.hpp"
#include "lattice/tree.hpp"

#ifdef LATTICE_HAS_GBENCH
#include <benchmark/benchmark.h>
#endif

namespace {

lattice::OptionBatch make_lng_batch(std::size_t count) {
    lattice::OptionBatch batch;
    batch.spots.reserve(count);
    batch.strikes.reserve(count);
    batch.maturities.reserve(count);
    batch.rates.reserve(count);
    batch.yields.reserve(count);
    batch.volatilities.reserve(count);
    batch.is_call.reserve(count);
    batch.is_american.reserve(count);
    batch.div_offsets.reserve(count + 1);
    batch.div_offsets.push_back(0);

    for (std::size_t i = 0; i < count; ++i) {
        batch.spots.push_back(220.0);
        batch.strikes.push_back(180.0 + static_cast<double>(i % 80));
        batch.maturities.push_back(0.25 + 0.05 * static_cast<double>(i % 20));
        batch.rates.push_back(0.043);
        batch.yields.push_back(0.0);
        batch.volatilities.push_back(0.25 + 0.005 * static_cast<double>(i % 20));
        batch.is_call.push_back(static_cast<std::uint8_t>(i % 2));
        batch.is_american.push_back(1U);

        batch.div_times.push_back(0.15);
        batch.div_amounts.push_back(0.625);
        batch.div_times.push_back(0.40);
        batch.div_amounts.push_back(0.625);
        batch.div_offsets.push_back(static_cast<std::int32_t>(batch.div_times.size()));
    }
    return batch;
}

} // namespace

#ifdef LATTICE_HAS_GBENCH

static void BM_SingleOption(benchmark::State& state) {
    const int steps = static_cast<int>(state.range(0));
    const lattice::OptionSpec opt{215.0, 1.0, lattice::OptionType::Call,
                                  lattice::OptionStyle::American};
    const lattice::Market mkt{220.0, 0.043, 0.0, 0.28};
    const std::vector<lattice::Dividend> divs = {{0.15, 0.625}, {0.40, 0.625}, {0.65, 0.625}};
    const lattice::TreeConfig cfg{steps, lattice::TreeMethod::CRR};

    for (auto _ : state) {
        double p = lattice::price_tree(opt, mkt, divs, cfg);
        benchmark::DoNotOptimize(p);
    }
}
BENCHMARK(BM_SingleOption)->Arg(100)->Arg(200)->Arg(500)->Arg(1000);

static void BM_BatchPrice(benchmark::State& state) {
    const auto batch_size = static_cast<std::size_t>(state.range(0));
    const int threads = static_cast<int>(state.range(1));
    const auto batch = make_lng_batch(batch_size);
    const lattice::TreeConfig cfg{200, lattice::TreeMethod::CRR};

    for (auto _ : state) {
        auto prices = lattice::price_batch(batch, cfg, threads);
        benchmark::DoNotOptimize(prices);
    }
}
BENCHMARK(BM_BatchPrice)
    ->Args({256, 1})
    ->Args({256, 6})
    ->Args({2048, 1})
    ->Args({2048, 6})
    ->Args({2048, 12});

static void BM_AdjointVsFD(benchmark::State& state) {
    const bool use_aad = (state.range(0) == 1);
    const auto batch = make_lng_batch(256);
    const lattice::TreeConfig cfg{200, lattice::TreeMethod::CRR};

    for (auto _ : state) {
        if (use_aad) {
            auto res = lattice::price_adjoint_batch(batch, cfg, 0);
            benchmark::DoNotOptimize(res);
        } else {
            auto res = lattice::greeks_fd_batch(batch, cfg, {}, 0);
            benchmark::DoNotOptimize(res);
        }
    }
}
BENCHMARK(BM_AdjointVsFD)->Arg(0)->Arg(1);

BENCHMARK_MAIN();

#else

int main() {
    using clock = std::chrono::steady_clock;

    std::cout << std::fixed << std::setprecision(3);
    std::cout << "=== LNG Lattice C++ Benchmark (standalone fallback; install Google Benchmark for "
                 "full suite) ===\n";

    // 1. Single-option scaling with steps
    {
        const lattice::OptionSpec opt{215.0, 1.0, lattice::OptionType::Call,
                                      lattice::OptionStyle::American};
        const lattice::Market mkt{220.0, 0.043, 0.0, 0.28};
        const std::vector<lattice::Dividend> divs = {{0.15, 0.625}, {0.40, 0.625}, {0.65, 0.625}};
        for (int steps : {100, 200, 500, 1000}) {
            const int iters = (steps <= 200) ? 500 : 100;
            volatile double sink = 0.0;
            const auto t0 = clock::now();
            for (int r = 0; r < iters; ++r) {
                sink = lattice::price_tree(opt, mkt, divs, {steps, lattice::TreeMethod::CRR});
            }
            const auto t1 = clock::now();
            const double us =
                std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
            std::cout << "Single CRR (N=" << std::setw(4) << steps << "): " << std::setw(8) << us
                      << " us/option  (price=" << sink << ")\n";
        }
    }

    // 2. Batch OpenMP scaling
    {
        const auto batch = make_lng_batch(2048);
        const lattice::TreeConfig cfg{200, lattice::TreeMethod::CRR};
        for (int threads : {1, 2, 4, 6, 12}) {
            const auto t0 = clock::now();
            const auto prices = lattice::price_batch(batch, cfg, threads);
            const auto t1 = clock::now();
            const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            std::cout << "Batch 2048 CRR (N=200, threads=" << std::setw(2) << threads
                      << "): " << std::setw(7) << ms << " ms  (p0=" << prices[0] << ")\n";
        }
    }

    // 3. Hand-written AAD vs Central Finite Differences
    {
        const auto batch = make_lng_batch(512);
        const lattice::TreeConfig cfg{200, lattice::TreeMethod::CRR};
        const auto t0 = clock::now();
        const auto fd = lattice::greeks_fd_batch(batch, cfg, {}, 0);
        const auto t1 = clock::now();
        const auto aad = lattice::price_adjoint_batch(batch, cfg, 0);
        const auto t2 = clock::now();

        const double fd_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double aad_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        std::cout << "Greeks 512 opts (N=200): FD=" << fd_ms << " ms | AAD=" << aad_ms
                  << " ms | speedup=" << (fd_ms / aad_ms) << "x  (delta0=" << aad[0].delta
                  << ", fd_delta0=" << fd[0].delta << ")\n";
    }
    return 0;
}

#endif
