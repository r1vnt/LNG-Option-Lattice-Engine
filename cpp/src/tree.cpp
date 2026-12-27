#include "lattice/tree.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

#include "lattice/dividends.hpp"

namespace lattice {

namespace {

/// Peizer-Pratt Method 2 inversion h^{-1}(z; n) for Leisen-Reimer (1996).
double peizer_pratt_inv(double z, int n) noexcept {
    const double nf = static_cast<double>(n);
    const double denom = nf + (1.0 / 3.0) + (0.1 / (nf + 1.0));
    const double ratio = z / denom;
    // Use -expm1(-x) to avoid catastrophic cancellation in 1 - exp(-x) near z = 0 (ATM).
    const double one_minus_e = std::max(0.0, -std::expm1(-(ratio * ratio) * (nf + (1.0 / 6.0))));
    const double term = std::sqrt(one_minus_e);
    const double sign = (z >= 0.0) ? 1.0 : -1.0;
    return 0.5 + 0.5 * sign * term;
}

} // namespace

int effective_steps(int steps, TreeMethod method) noexcept {
    if (steps <= 0) {
        return 0;
    }
    // Leisen-Reimer (1996) uses the Peizer-Pratt inversion centered on the strike; forcing
    // N odd places the central node at the strike and eliminates even-odd oscillation.
    if (method == TreeMethod::LeisenReimer && (steps % 2 == 0)) {
        return steps + 1;
    }
    return steps;
}

LatticeParams build_lattice_params(const OptionSpec& option, const Market& market,
                                   std::span<const Dividend> dividends, const TreeConfig& config) {
    if (config.steps <= 0) {
        throw std::invalid_argument("TreeConfig.steps must be positive");
    }
    if (option.strike <= 0.0 || market.spot < 0.0 || option.maturity < 0.0 ||
        market.volatility < 0.0) {
        throw std::invalid_argument("Invalid option or market inputs for binomial tree");
    }

    const int n = effective_steps(config.steps, config.method);
    const double dt = option.maturity / static_cast<double>(n);
    const double s_star = escrowed_spot(market.spot, dividends, market.rate, option.maturity);

    LatticeParams params{};
    params.steps = n;
    params.dt = dt;
    params.discount = std::exp(-market.rate * dt);
    params.s_star = s_star;

    const double growth = std::exp((market.rate - market.yield) * dt);

    if (config.method == TreeMethod::LeisenReimer && s_star > 0.0 && option.maturity > 0.0 &&
        market.volatility > 1.0e-12) {
        const double sqrt_t = std::sqrt(option.maturity);
        const double sig_sqrt_t = market.volatility * sqrt_t;
        const double d1 =
            (std::log(s_star / option.strike) +
             (market.rate - market.yield + 0.5 * market.volatility * market.volatility) *
                 option.maturity) /
            sig_sqrt_t;
        const double d2 = d1 - sig_sqrt_t;

        const double p = peizer_pratt_inv(d2, n);
        const double p_prime = peizer_pratt_inv(d1, n);

        // Guard extreme deep ITM/OTM strikes where p -> 0 or 1.
        if (p > 1.0e-12 && p < 1.0 - 1.0e-12 && p_prime > 1.0e-12 && p_prime < 1.0 - 1.0e-12) {
            params.p = p;
            params.u = growth * (p_prime / p);
            params.d = growth * ((1.0 - p_prime) / (1.0 - p));
            return params;
        }
    }

    // Standard Cox-Ross-Rubinstein (1979) parameters.
    const double vol_step = market.volatility * std::sqrt(dt);
    params.u = std::exp(vol_step);
    params.d = std::exp(-vol_step);
    if (std::abs(params.u - params.d) <= 1.0e-15) {
        params.p = 0.5;
    } else {
        params.p = (growth - params.d) / (params.u - params.d);
        if (!(params.p > 0.0 && params.p < 1.0)) {
            throw std::domain_error(
                "CRR risk-neutral probability p fell outside (0, 1); increase steps N so "
                "sigma*sqrt(dt) > |r - q|*dt");
        }
    }
    return params;
}

double price_tree(const OptionSpec& option, const Market& market,
                  std::span<const Dividend> dividends, const TreeConfig& config,
                  TreeScratch& scratch) {
    if (option.maturity <= 0.0) {
        return intrinsic_value(market.spot, option.strike, option.type);
    }

    const LatticeParams params = build_lattice_params(option, market, dividends, config);
    const int n = params.steps;
    const double s_star = params.s_star;

    if (s_star <= 0.0) {
        // Escrowed spot collapsed; evaluate deterministic intrinsic/discounted boundary.
        const double pv0 = pv_dividends(dividends, market.rate, option.maturity);
        const double terminal_payoff = intrinsic_value(0.0, option.strike, option.type);
        const double euro_val = terminal_payoff * std::exp(-market.rate * option.maturity);
        if (option.style == OptionStyle::American) {
            return std::max(euro_val, intrinsic_value(pv0, option.strike, option.type));
        }
        return euro_val;
    }

    const double u = params.u;
    const double d = params.d;
    const double ratio = u / d;
    const double p = params.p;
    const double one_minus_p = 1.0 - p;
    const double disc = params.discount;
    const double strike = option.strike;
    const bool is_call = (option.type == OptionType::Call);
    const bool is_american = (option.style == OptionStyle::American);

    // One reused 1D array for backward induction (reusing caller-supplied scratch buffer).
    auto& values = scratch.values;
    values.resize(static_cast<std::size_t>(n + 1));

    // Terminal payoffs at k = n (PV_rem(T) = 0).
    double spot_j = s_star * std::pow(d, n);
    for (int j = 0; j <= n; ++j) {
        const double payoff = is_call ? (spot_j - strike) : (strike - spot_j);
        values[static_cast<std::size_t>(j)] = payoff > 0.0 ? payoff : 0.0;
        spot_j *= ratio;
    }

    auto& pv_rem = scratch.pv_rem;
    if (is_american && !dividends.empty()) {
        fill_pv_dividends_schedule(dividends, market.rate, option.maturity, n, pv_rem);
    } else {
        pv_rem.clear();
    }

    // Backward induction from k = n - 1 down to 0.
    for (int k = n - 1; k >= 0; --k) {
        if (!is_american) {
            for (int j = 0; j <= k; ++j) {
                const auto idx = static_cast<std::size_t>(j);
                values[idx] = disc * (p * values[idx + 1] + one_minus_p * values[idx]);
            }
        } else {
            const double div_pv_k = pv_rem.empty() ? 0.0 : pv_rem[static_cast<std::size_t>(k)];
            double s_node = s_star * std::pow(d, k);
            for (int j = 0; j <= k; ++j) {
                const auto idx = static_cast<std::size_t>(j);
                const double cont = disc * (p * values[idx + 1] + one_minus_p * values[idx]);
                const double full_spot = s_node + div_pv_k;
                const double ex = is_call ? (full_spot - strike) : (strike - full_spot);
                values[idx] = (ex > cont) ? ex : cont;
                s_node *= ratio;
            }
        }
    }

    return values[0];
}

double price_tree(const OptionSpec& option, const Market& market,
                  std::span<const Dividend> dividends, const TreeConfig& config) {
    TreeScratch scratch;
    return price_tree(option, market, dividends, config, scratch);
}

ExerciseBoundaryResult price_tree_with_boundary(const OptionSpec& option, const Market& market,
                                                std::span<const Dividend> dividends,
                                                const TreeConfig& config) {
    ExerciseBoundaryResult result{};
    if (option.maturity <= 0.0) {
        result.price = intrinsic_value(market.spot, option.strike, option.type);
        result.steps = 0;
        result.times = {0.0};
        result.boundary_spot = {result.price > 0.0 ? market.spot
                                                   : std::numeric_limits<double>::quiet_NaN()};
        result.exercise_counts = {result.price > 0.0 ? 1 : 0};
        return result;
    }

    const LatticeParams params = build_lattice_params(option, market, dividends, config);
    const int n = params.steps;
    const double s_star = params.s_star;
    const double u = params.u;
    const double d = params.d;
    const double ratio = u / d;
    const double p = params.p;
    const double one_minus_p = 1.0 - p;
    const double disc = params.discount;
    const double strike = option.strike;
    const bool is_call = (option.type == OptionType::Call);
    const bool is_american = (option.style == OptionStyle::American);
    const double nan = std::numeric_limits<double>::quiet_NaN();

    result.steps = n;
    result.times.resize(static_cast<std::size_t>(n + 1));
    result.boundary_spot.assign(static_cast<std::size_t>(n + 1), nan);
    result.exercise_counts.assign(static_cast<std::size_t>(n + 1), 0);
    for (int k = 0; k <= n; ++k) {
        result.times[static_cast<std::size_t>(k)] = static_cast<double>(k) * params.dt;
    }

    std::vector<double> values(static_cast<std::size_t>(n + 1));
    std::vector<double> pv_rem;
    if (!dividends.empty()) {
        fill_pv_dividends_schedule(dividends, market.rate, option.maturity, n, pv_rem);
    }

    // Terminal layer k = n.
    double spot_j = s_star * std::pow(d, n);
    for (int j = 0; j <= n; ++j) {
        const double payoff = is_call ? (spot_j - strike) : (strike - spot_j);
        values[static_cast<std::size_t>(j)] = payoff > 0.0 ? payoff : 0.0;
        if (payoff > 0.0) {
            result.exercise_counts[static_cast<std::size_t>(n)] += 1;
            double& bnd = result.boundary_spot[static_cast<std::size_t>(n)];
            if (std::isnan(bnd)) {
                bnd = spot_j;
            } else {
                bnd = is_call ? std::min(bnd, spot_j) : std::max(bnd, spot_j);
            }
        }
        spot_j *= ratio;
    }

    constexpr double kExerciseTol = 1.0e-12;

    for (int k = n - 1; k >= 0; --k) {
        const double div_pv_k = pv_rem.empty() ? 0.0 : pv_rem[static_cast<std::size_t>(k)];
        double s_node = s_star * std::pow(d, k);
        for (int j = 0; j <= k; ++j) {
            const auto idx = static_cast<std::size_t>(j);
            const double cont = disc * (p * values[idx + 1] + one_minus_p * values[idx]);
            if (is_american) {
                const double full_spot = s_node + div_pv_k;
                const double ex = is_call ? (full_spot - strike) : (strike - full_spot);
                if (ex > cont + kExerciseTol && ex > 0.0) {
                    values[idx] = ex;
                    result.exercise_counts[static_cast<std::size_t>(k)] += 1;
                    double& bnd = result.boundary_spot[static_cast<std::size_t>(k)];
                    if (std::isnan(bnd)) {
                        bnd = full_spot;
                    } else {
                        // Critical boundary: lowest exercising spot for calls, highest for puts.
                        bnd = is_call ? std::min(bnd, full_spot) : std::max(bnd, full_spot);
                    }
                } else {
                    values[idx] = cont;
                }
            } else {
                values[idx] = cont;
            }
            s_node *= ratio;
        }
    }

    result.price = values[0];
    return result;
}

} // namespace lattice
