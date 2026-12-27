#include "tree_kernel.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace lattice {

namespace {

constexpr double kTimeEps = 1.0e-12;

void check_cuda(cudaError_t err, const char* context) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(err));
    }
}

__device__ double dev_peizer_pratt_inv(double z, int n) {
    const double nf = static_cast<double>(n);
    const double denom = nf + (1.0 / 3.0) + (0.1 / (nf + 1.0));
    const double ratio = z / denom;
    const double one_minus_e = fmax(0.0, -expm1(-(ratio * ratio) * (nf + (1.0 / 6.0))));
    const double term = sqrt(one_minus_e);
    const double sign = (z >= 0.0) ? 1.0 : -1.0;
    return 0.5 + 0.5 * sign * term;
}

/// One CUDA thread block per option; double-buffered in shared memory (<= 48 KB, N <= ~3,000 in
/// float64) with automatic global-memory fallback for larger step counts.
__global__ void binomial_batch_kernel(
    const double* __restrict__ spots, const double* __restrict__ strikes,
    const double* __restrict__ maturities, const double* __restrict__ rates,
    const double* __restrict__ yields, const double* __restrict__ vols,
    const std::uint8_t* __restrict__ is_call_arr, const std::uint8_t* __restrict__ is_amer_arr,
    const std::int32_t* __restrict__ div_offsets, const double* __restrict__ div_times,
    const double* __restrict__ div_amounts, int has_divs, int steps, int method,
    double* __restrict__ global_buf, int use_shared, double* __restrict__ out_prices) {
    const int i = blockIdx.x;
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;

    const double S = spots[i];
    const double K = strikes[i];
    const double T = maturities[i];
    const double r = rates[i];
    const double q = yields[i];
    const double sigma = vols[i];
    const bool is_call = (is_call_arr[i] != 0);
    const bool is_american = (is_amer_arr[i] != 0);

    if (T <= 0.0) {
        if (tid == 0) {
            const double raw = is_call ? (S - K) : (K - S);
            out_prices[i] = raw > 0.0 ? raw : 0.0;
        }
        return;
    }

    const int n = (method == 1 && (steps % 2 == 0)) ? (steps + 1) : steps;
    const double dt = T / static_cast<double>(n);
    const double disc = exp(-r * dt);
    const double growth = exp((r - q) * dt);

    const int d_start = has_divs ? div_offsets[i] : 0;
    const int d_end = has_divs ? div_offsets[i + 1] : 0;

    double pv0 = 0.0;
    for (int m = d_start; m < d_end; ++m) {
        const double tm = div_times[m];
        const double dm = div_amounts[m];
        if (dm > 0.0 && tm > kTimeEps && tm <= T + kTimeEps) {
            pv0 += dm * exp(-r * tm);
        }
    }
    const double s_star = fmax(S - pv0, 0.0);

    double u = 1.0;
    double d = 1.0;
    double p = 0.5;
    bool used_lr = false;
    if (method == 1 && s_star > 0.0 && sigma > 1.0e-12) {
        const double sig_sqrt_t = sigma * sqrt(T);
        const double d1 = (log(s_star / K) + (r - q + 0.5 * sigma * sigma) * T) / sig_sqrt_t;
        const double d2 = d1 - sig_sqrt_t;
        const double p_lr = dev_peizer_pratt_inv(d2, n);
        const double pp_lr = dev_peizer_pratt_inv(d1, n);
        if (p_lr > 1.0e-12 && p_lr < 1.0 - 1.0e-12 && pp_lr > 1.0e-12 && pp_lr < 1.0 - 1.0e-12) {
            p = p_lr;
            u = growth * (pp_lr / p_lr);
            d = growth * ((1.0 - pp_lr) / (1.0 - p_lr));
            used_lr = true;
        }
    }
    if (!used_lr) {
        const double vol_step = sigma * sqrt(dt);
        u = exp(vol_step);
        d = exp(-vol_step);
        p = (fabs(u - d) <= 1.0e-15) ? 0.5 : ((growth - d) / (u - d));
    }
    const double one_minus_p = 1.0 - p;

    extern __shared__ double smem[];
    __shared__ double s_pv_rem;
    double* v_cur = use_shared ? smem : (global_buf + static_cast<std::size_t>(i) * 2U * (n + 1));
    double* v_next = v_cur + (n + 1);

    // Terminal payoffs at k = n.
    for (int j = tid; j <= n; j += bdim) {
        const double spot_j = s_star * pow(u, static_cast<double>(j)) *
                              pow(d, static_cast<double>(n - j));
        const double payoff = is_call ? (spot_j - K) : (K - spot_j);
        v_cur[j] = payoff > 0.0 ? payoff : 0.0;
    }
    __syncthreads();

    // Backward induction k = n - 1 .. 0 (thread 0 loads per-step dividend PV into shared memory).
    for (int k = n - 1; k >= 0; --k) {
        if (tid == 0) {
            double pv_rem = 0.0;
            if (is_american && d_start < d_end) {
                const double t_k = static_cast<double>(k) * dt;
                for (int m = d_start; m < d_end; ++m) {
                    const double tm = div_times[m];
                    const double dm = div_amounts[m];
                    if (dm > 0.0 && tm > t_k + kTimeEps && tm <= T + kTimeEps) {
                        pv_rem += dm * exp(-r * (tm - t_k));
                    }
                }
            }
            s_pv_rem = pv_rem;
        }
        __syncthreads();
        const double pv_rem = s_pv_rem;

        for (int j = tid; j <= k; j += bdim) {
            double val = disc * (p * v_cur[j + 1] + one_minus_p * v_cur[j]);
            if (is_american) {
                const double spot_kj = s_star * pow(u, static_cast<double>(j)) *
                                           pow(d, static_cast<double>(k - j)) +
                                       pv_rem;
                const double ex = is_call ? (spot_kj - K) : (K - spot_kj);
                if (ex > val) {
                    val = ex;
                }
            }
            v_next[j] = val;
        }
        __syncthreads();

        double* tmp = v_cur;
        v_cur = v_next;
        v_next = tmp;
    }

    if (tid == 0) {
        out_prices[i] = v_cur[0];
    }
}

} // namespace

bool cuda_available() noexcept {
    int count = 0;
    const cudaError_t err = cudaGetDeviceCount(&count);
    return (err == cudaSuccess) && (count > 0);
}

std::vector<double> price_batch_cuda(const OptionBatch& batch, const TreeConfig& config) {
    batch.validate();
    const std::size_t count = batch.size();
    std::vector<double> prices(count, 0.0);
    if (count == 0) {
        return prices;
    }
    if (!cuda_available()) {
        throw std::runtime_error("No CUDA device detected");
    }

    const int n_eff =
        (config.method == TreeMethod::LeisenReimer && (config.steps % 2 == 0))
            ? (config.steps + 1)
            : config.steps;
    const std::size_t shmem_bytes = 2U * static_cast<std::size_t>(n_eff + 1) * sizeof(double);
    // Use fast double-buffered shared memory up to 48 KB (~3,000 steps in float64); fall back to
    // per-option global memory buffers for larger step counts.
    const bool use_shared = (shmem_bytes <= 48U * 1024U);
    const std::size_t launch_shmem = use_shared ? shmem_bytes : 0U;

    double *d_spots = nullptr, *d_strikes = nullptr, *d_mats = nullptr, *d_rates = nullptr;
    double *d_yields = nullptr, *d_vols = nullptr, *d_out = nullptr, *d_global_buf = nullptr;
    std::uint8_t *d_is_call = nullptr, *d_is_amer = nullptr;
    std::int32_t* d_div_offsets = nullptr;
    double *d_div_times = nullptr, *d_div_amounts = nullptr;

    const bool has_divs = !batch.div_offsets.empty();
    const std::size_t n_divs = batch.div_times.size();

    auto cleanup = [&]() {
        cudaFree(d_spots);
        cudaFree(d_strikes);
        cudaFree(d_mats);
        cudaFree(d_rates);
        cudaFree(d_yields);
        cudaFree(d_vols);
        cudaFree(d_is_call);
        cudaFree(d_is_amer);
        cudaFree(d_div_offsets);
        cudaFree(d_div_times);
        cudaFree(d_div_amounts);
        cudaFree(d_global_buf);
        cudaFree(d_out);
    };

    try {
        check_cuda(cudaMalloc(&d_spots, count * sizeof(double)), "cudaMalloc spots");
        check_cuda(cudaMalloc(&d_strikes, count * sizeof(double)), "cudaMalloc strikes");
        check_cuda(cudaMalloc(&d_mats, count * sizeof(double)), "cudaMalloc maturities");
        check_cuda(cudaMalloc(&d_rates, count * sizeof(double)), "cudaMalloc rates");
        check_cuda(cudaMalloc(&d_yields, count * sizeof(double)), "cudaMalloc yields");
        check_cuda(cudaMalloc(&d_vols, count * sizeof(double)), "cudaMalloc vols");
        check_cuda(cudaMalloc(&d_is_call, count * sizeof(std::uint8_t)), "cudaMalloc is_call");
        check_cuda(cudaMalloc(&d_is_amer, count * sizeof(std::uint8_t)), "cudaMalloc is_american");
        check_cuda(cudaMalloc(&d_out, count * sizeof(double)), "cudaMalloc out_prices");

        check_cuda(cudaMemcpy(d_spots, batch.spots.data(), count * sizeof(double),
                              cudaMemcpyHostToDevice),
                   "cudaMemcpy spots");
        check_cuda(cudaMemcpy(d_strikes, batch.strikes.data(), count * sizeof(double),
                              cudaMemcpyHostToDevice),
                   "cudaMemcpy strikes");
        check_cuda(cudaMemcpy(d_mats, batch.maturities.data(), count * sizeof(double),
                              cudaMemcpyHostToDevice),
                   "cudaMemcpy maturities");
        check_cuda(cudaMemcpy(d_rates, batch.rates.data(), count * sizeof(double),
                              cudaMemcpyHostToDevice),
                   "cudaMemcpy rates");
        check_cuda(cudaMemcpy(d_yields, batch.yields.data(), count * sizeof(double),
                              cudaMemcpyHostToDevice),
                   "cudaMemcpy yields");
        check_cuda(cudaMemcpy(d_vols, batch.volatilities.data(), count * sizeof(double),
                              cudaMemcpyHostToDevice),
                   "cudaMemcpy vols");
        check_cuda(cudaMemcpy(d_is_call, batch.is_call.data(), count * sizeof(std::uint8_t),
                              cudaMemcpyHostToDevice),
                   "cudaMemcpy is_call");
        check_cuda(cudaMemcpy(d_is_amer, batch.is_american.data(), count * sizeof(std::uint8_t),
                              cudaMemcpyHostToDevice),
                   "cudaMemcpy is_american");

        if (has_divs) {
            check_cuda(cudaMalloc(&d_div_offsets, (count + 1) * sizeof(std::int32_t)),
                       "cudaMalloc div_offsets");
            check_cuda(cudaMemcpy(d_div_offsets, batch.div_offsets.data(),
                                  (count + 1) * sizeof(std::int32_t), cudaMemcpyHostToDevice),
                       "cudaMemcpy div_offsets");
            if (n_divs > 0) {
                check_cuda(cudaMalloc(&d_div_times, n_divs * sizeof(double)),
                           "cudaMalloc div_times");
                check_cuda(cudaMalloc(&d_div_amounts, n_divs * sizeof(double)),
                           "cudaMalloc div_amounts");
                check_cuda(cudaMemcpy(d_div_times, batch.div_times.data(), n_divs * sizeof(double),
                                      cudaMemcpyHostToDevice),
                           "cudaMemcpy div_times");
                check_cuda(cudaMemcpy(d_div_amounts, batch.div_amounts.data(),
                                      n_divs * sizeof(double), cudaMemcpyHostToDevice),
                           "cudaMemcpy div_amounts");
            }
        }

        if (!use_shared) {
            check_cuda(
                cudaMalloc(&d_global_buf, count * 2U * static_cast<std::size_t>(n_eff + 1) *
                                              sizeof(double)),
                "cudaMalloc global_buf");
        }

        const int threads = 256;
        binomial_batch_kernel<<<static_cast<unsigned int>(count), threads, launch_shmem>>>(
            d_spots, d_strikes, d_mats, d_rates, d_yields, d_vols, d_is_call, d_is_amer,
            d_div_offsets, d_div_times, d_div_amounts, has_divs ? 1 : 0, config.steps,
            static_cast<int>(config.method), d_global_buf, use_shared ? 1 : 0, d_out);
        check_cuda(cudaGetLastError(), "binomial_batch_kernel launch");
        check_cuda(cudaDeviceSynchronize(), "binomial_batch_kernel sync");

        check_cuda(cudaMemcpy(prices.data(), d_out, count * sizeof(double), cudaMemcpyDeviceToHost),
                   "cudaMemcpy out_prices");
    } catch (...) {
        cleanup();
        throw;
    }

    cleanup();
    return prices;
}

} // namespace lattice
