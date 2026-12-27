#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "../cuda/tree_kernel.hpp"
#include "lattice/adjoint.hpp"
#include "lattice/batch.hpp"
#include "lattice/black_scholes.hpp"
#include "lattice/dividends.hpp"
#include "lattice/greeks.hpp"
#include "lattice/tree.hpp"
#include "lattice/types.hpp"

namespace py = pybind11;

namespace {

using DoubleArray = py::array_t<double, py::array::c_style | py::array::forcecast>;
using UInt8Array = py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>;
using Int32Array = py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>;

lattice::BatchView make_batch_view_from_numpy(
    const DoubleArray& spots, const DoubleArray& strikes, const DoubleArray& maturities,
    const DoubleArray& rates, const DoubleArray& yields, const DoubleArray& volatilities,
    const UInt8Array& is_call, const UInt8Array& is_american,
    const std::optional<Int32Array>& div_offsets, const std::optional<DoubleArray>& div_times,
    const std::optional<DoubleArray>& div_amounts) {
    const auto b_spots = spots.request();
    const auto b_strikes = strikes.request();
    const auto b_maturities = maturities.request();
    const auto b_rates = rates.request();
    const auto b_yields = yields.request();
    const auto b_vols = volatilities.request();
    const auto b_call = is_call.request();
    const auto b_amer = is_american.request();

    if (b_spots.ndim != 1 || b_strikes.ndim != 1 || b_maturities.ndim != 1 || b_rates.ndim != 1 ||
        b_yields.ndim != 1 || b_vols.ndim != 1 || b_call.ndim != 1 || b_amer.ndim != 1) {
        throw std::invalid_argument("All batch input arrays must be 1D");
    }
    const auto n = static_cast<std::size_t>(b_spots.shape[0]);
    if (static_cast<std::size_t>(b_strikes.shape[0]) != n ||
        static_cast<std::size_t>(b_maturities.shape[0]) != n ||
        static_cast<std::size_t>(b_rates.shape[0]) != n ||
        static_cast<std::size_t>(b_yields.shape[0]) != n ||
        static_cast<std::size_t>(b_vols.shape[0]) != n ||
        static_cast<std::size_t>(b_call.shape[0]) != n ||
        static_cast<std::size_t>(b_amer.shape[0]) != n) {
        throw std::invalid_argument("All batch input arrays must have the same length");
    }

    lattice::BatchView view{};
    view.spots = static_cast<const double*>(b_spots.ptr);
    view.strikes = static_cast<const double*>(b_strikes.ptr);
    view.maturities = static_cast<const double*>(b_maturities.ptr);
    view.rates = static_cast<const double*>(b_rates.ptr);
    view.yields = static_cast<const double*>(b_yields.ptr);
    view.volatilities = static_cast<const double*>(b_vols.ptr);
    view.is_call = static_cast<const std::uint8_t*>(b_call.ptr);
    view.is_american = static_cast<const std::uint8_t*>(b_amer.ptr);
    view.count = n;

    if (div_offsets.has_value()) {
        const auto b_off = div_offsets->request();
        if (b_off.ndim != 1 || static_cast<std::size_t>(b_off.shape[0]) != n + 1) {
            throw std::invalid_argument("div_offsets must be a 1D int32 array of length B + 1");
        }
        view.div_offsets = static_cast<const std::int32_t*>(b_off.ptr);
        if (div_times.has_value() && div_amounts.has_value()) {
            const auto b_dt = div_times->request();
            const auto b_da = div_amounts->request();
            if (b_dt.ndim != 1 || b_da.ndim != 1 || b_dt.shape[0] != b_da.shape[0]) {
                throw std::invalid_argument("div_times and div_amounts must be equal-length 1D");
            }
            view.div_times = static_cast<const double*>(b_dt.ptr);
            view.div_amounts = static_cast<const double*>(b_da.ptr);
            view.num_dividends = static_cast<std::size_t>(b_dt.shape[0]);
        } else if (div_times.has_value() || div_amounts.has_value()) {
            throw std::invalid_argument("Provide both div_times and div_amounts together");
        }
    } else if (div_times.has_value() || div_amounts.has_value()) {
        throw std::invalid_argument("div_offsets is required when div_times/div_amounts are given");
    }

    view.validate();
    return view;
}

lattice::OptionBatch build_batch_from_numpy(
    const DoubleArray& spots, const DoubleArray& strikes, const DoubleArray& maturities,
    const DoubleArray& rates, const DoubleArray& yields, const DoubleArray& volatilities,
    const UInt8Array& is_call, const UInt8Array& is_american,
    const std::optional<Int32Array>& div_offsets, const std::optional<DoubleArray>& div_times,
    const std::optional<DoubleArray>& div_amounts) {
    lattice::OptionBatch batch;
    const auto copy_d = [](const DoubleArray& arr, std::vector<double>& dst) {
        const auto buf = arr.request();
        if (buf.ndim != 1) {
            throw std::invalid_argument("Expected 1D float64 array");
        }
        const auto* ptr = static_cast<const double*>(buf.ptr);
        dst.assign(ptr, ptr + buf.shape[0]);
    };
    const auto copy_u8 = [](const UInt8Array& arr, std::vector<std::uint8_t>& dst) {
        const auto buf = arr.request();
        if (buf.ndim != 1) {
            throw std::invalid_argument("Expected 1D uint8/bool array");
        }
        const auto* ptr = static_cast<const std::uint8_t*>(buf.ptr);
        dst.assign(ptr, ptr + buf.shape[0]);
    };

    copy_d(spots, batch.spots);
    copy_d(strikes, batch.strikes);
    copy_d(maturities, batch.maturities);
    copy_d(rates, batch.rates);
    copy_d(yields, batch.yields);
    copy_d(volatilities, batch.volatilities);
    copy_u8(is_call, batch.is_call);
    copy_u8(is_american, batch.is_american);

    if (div_offsets.has_value()) {
        const auto buf = div_offsets->request();
        if (buf.ndim != 1) {
            throw std::invalid_argument("div_offsets must be 1D int32 array");
        }
        const auto* ptr = static_cast<const std::int32_t*>(buf.ptr);
        batch.div_offsets.assign(ptr, ptr + buf.shape[0]);
    }
    if (div_times.has_value()) {
        copy_d(*div_times, batch.div_times);
    }
    if (div_amounts.has_value()) {
        copy_d(*div_amounts, batch.div_amounts);
    }

    batch.validate();
    return batch;
}

DoubleArray vec_to_numpy(const std::vector<double>& vec) {
    DoubleArray arr(static_cast<py::ssize_t>(vec.size()));
    auto buf = arr.request();
    auto* dst = static_cast<double*>(buf.ptr);
    std::copy(vec.begin(), vec.end(), dst);
    return arr;
}

} // namespace

PYBIND11_MODULE(_lattice, m) {
    m.doc() = "C++/OpenMP/CUDA binomial option lattice engine (_lattice)";

    py::enum_<lattice::OptionStyle>(m, "OptionStyle")
        .value("European", lattice::OptionStyle::European)
        .value("American", lattice::OptionStyle::American);

    py::enum_<lattice::OptionType>(m, "OptionType")
        .value("Call", lattice::OptionType::Call)
        .value("Put", lattice::OptionType::Put);

    py::enum_<lattice::TreeMethod>(m, "TreeMethod")
        .value("CRR", lattice::TreeMethod::CRR)
        .value("LeisenReimer", lattice::TreeMethod::LeisenReimer);

    py::class_<lattice::Dividend>(m, "Dividend")
        .def(py::init<double, double>(), py::arg("t") = 0.0, py::arg("amount") = 0.0)
        .def_readwrite("t", &lattice::Dividend::t)
        .def_readwrite("amount", &lattice::Dividend::amount);

    py::class_<lattice::OptionSpec>(m, "OptionSpec")
        .def(py::init<double, double, lattice::OptionType, lattice::OptionStyle>(),
             py::arg("strike") = 100.0, py::arg("maturity") = 1.0,
             py::arg("type") = lattice::OptionType::Call,
             py::arg("style") = lattice::OptionStyle::American)
        .def_readwrite("strike", &lattice::OptionSpec::strike)
        .def_readwrite("maturity", &lattice::OptionSpec::maturity)
        .def_readwrite("type", &lattice::OptionSpec::type)
        .def_readwrite("style", &lattice::OptionSpec::style);

    py::class_<lattice::Market>(m, "Market")
        .def(py::init<double, double, double, double>(), py::arg("spot") = 100.0,
             py::arg("rate") = 0.0, py::arg("yield") = 0.0, py::arg("volatility") = 0.2)
        .def_readwrite("spot", &lattice::Market::spot)
        .def_readwrite("rate", &lattice::Market::rate)
        .def_readwrite("yield", &lattice::Market::yield)
        .def_readwrite("volatility", &lattice::Market::volatility);

    py::class_<lattice::TreeConfig>(m, "TreeConfig")
        .def(py::init<int, lattice::TreeMethod>(), py::arg("steps") = 200,
             py::arg("method") = lattice::TreeMethod::CRR)
        .def_readwrite("steps", &lattice::TreeConfig::steps)
        .def_readwrite("method", &lattice::TreeConfig::method);

    py::class_<lattice::BSResult>(m, "BSResult")
        .def_readonly("price", &lattice::BSResult::price)
        .def_readonly("delta", &lattice::BSResult::delta)
        .def_readonly("gamma", &lattice::BSResult::gamma)
        .def_readonly("vega", &lattice::BSResult::vega)
        .def_readonly("theta", &lattice::BSResult::theta)
        .def_readonly("rho", &lattice::BSResult::rho);

    py::class_<lattice::Greeks>(m, "Greeks")
        .def_readonly("price", &lattice::Greeks::price)
        .def_readonly("delta", &lattice::Greeks::delta)
        .def_readonly("gamma", &lattice::Greeks::gamma)
        .def_readonly("vega", &lattice::Greeks::vega)
        .def_readonly("theta", &lattice::Greeks::theta)
        .def_readonly("rho", &lattice::Greeks::rho)
        .def_readonly("div_sensitivity", &lattice::Greeks::div_sensitivity);

    py::class_<lattice::AdjointResult>(m, "AdjointResult")
        .def_readonly("price", &lattice::AdjointResult::price)
        .def_readonly("delta", &lattice::AdjointResult::delta)
        .def_readonly("vega", &lattice::AdjointResult::vega)
        .def_readonly("rho", &lattice::AdjointResult::rho)
        .def_readonly("div_sensitivity", &lattice::AdjointResult::div_sensitivity);

    py::class_<lattice::ExerciseBoundaryResult>(m, "ExerciseBoundaryResult")
        .def_readonly("price", &lattice::ExerciseBoundaryResult::price)
        .def_readonly("steps", &lattice::ExerciseBoundaryResult::steps)
        .def_readonly("times", &lattice::ExerciseBoundaryResult::times)
        .def_readonly("boundary_spot", &lattice::ExerciseBoundaryResult::boundary_spot)
        .def_readonly("exercise_counts", &lattice::ExerciseBoundaryResult::exercise_counts);

    // Single-option analytical and tree functions.
    m.def("black_scholes_price", &lattice::black_scholes_price, py::arg("option"),
          py::arg("market"));
    m.def("black_scholes_greeks", &lattice::black_scholes_greeks, py::arg("option"),
          py::arg("market"));

    m.def(
        "price_tree",
        [](const lattice::OptionSpec& opt, const lattice::Market& mkt,
           const std::vector<lattice::Dividend>& divs, const lattice::TreeConfig& cfg) {
            return lattice::price_tree(opt, mkt, divs, cfg);
        },
        py::arg("option"), py::arg("market"), py::arg("dividends") = std::vector<lattice::Dividend>{},
        py::arg("config") = lattice::TreeConfig{});

    m.def(
        "price_tree_with_boundary",
        [](const lattice::OptionSpec& opt, const lattice::Market& mkt,
           const std::vector<lattice::Dividend>& divs, const lattice::TreeConfig& cfg) {
            return lattice::price_tree_with_boundary(opt, mkt, divs, cfg);
        },
        py::arg("option"), py::arg("market"), py::arg("dividends") = std::vector<lattice::Dividend>{},
        py::arg("config") = lattice::TreeConfig{});

    // Batch pricing (OpenMP CPU, zero-copy NumPy input -> preallocated NumPy output).
    m.def(
        "price_batch",
        [](const DoubleArray& spots, const DoubleArray& strikes, const DoubleArray& maturities,
           const DoubleArray& rates, const DoubleArray& yields, const DoubleArray& volatilities,
           const UInt8Array& is_call, const UInt8Array& is_american,
           const std::optional<Int32Array>& div_offsets,
           const std::optional<DoubleArray>& div_times,
           const std::optional<DoubleArray>& div_amounts, int steps, lattice::TreeMethod method,
           int num_threads) {
            const auto view = make_batch_view_from_numpy(
                spots, strikes, maturities, rates, yields, volatilities, is_call, is_american,
                div_offsets, div_times, div_amounts);
            DoubleArray out(static_cast<py::ssize_t>(view.size()));
            auto out_buf = out.request();
            auto* out_ptr = static_cast<double*>(out_buf.ptr);
            {
                py::gil_scoped_release release;
                lattice::price_batch_into(view, out_ptr, lattice::TreeConfig{steps, method},
                                          num_threads);
            }
            return out;
        },
        py::arg("spots"), py::arg("strikes"), py::arg("maturities"), py::arg("rates"),
        py::arg("yields"), py::arg("volatilities"), py::arg("is_call"), py::arg("is_american"),
        py::arg("div_offsets") = std::nullopt, py::arg("div_times") = std::nullopt,
        py::arg("div_amounts") = std::nullopt, py::arg("steps") = 200,
        py::arg("method") = lattice::TreeMethod::CRR, py::arg("num_threads") = 0);

    // Finite-difference Greeks (single + batch).
    m.def(
        "greeks_fd_single",
        [](const lattice::OptionSpec& opt, const lattice::Market& mkt,
           const std::vector<lattice::Dividend>& divs, const lattice::TreeConfig& cfg) {
            return lattice::greeks_fd(opt, mkt, divs, cfg);
        },
        py::arg("option"), py::arg("market"), py::arg("dividends") = std::vector<lattice::Dividend>{},
        py::arg("config") = lattice::TreeConfig{});

    m.def(
        "greeks_fd",
        [](const DoubleArray& spots, const DoubleArray& strikes, const DoubleArray& maturities,
           const DoubleArray& rates, const DoubleArray& yields, const DoubleArray& volatilities,
           const UInt8Array& is_call, const UInt8Array& is_american,
           const std::optional<Int32Array>& div_offsets,
           const std::optional<DoubleArray>& div_times,
           const std::optional<DoubleArray>& div_amounts, int steps, lattice::TreeMethod method,
           int num_threads, double spot_rel_bump, double vol_bump, double rate_bump,
           double div_bump) {
            auto batch = build_batch_from_numpy(spots, strikes, maturities, rates, yields,
                                                volatilities, is_call, is_american, div_offsets,
                                                div_times, div_amounts);
            lattice::FiniteDiffConfig fd_cfg{};
            fd_cfg.spot_rel_bump = spot_rel_bump;
            fd_cfg.vol_bump = vol_bump;
            fd_cfg.rate_bump = rate_bump;
            fd_cfg.div_bump = div_bump;
            std::vector<lattice::Greeks> out;
            {
                py::gil_scoped_release release;
                out = lattice::greeks_fd_batch(batch, lattice::TreeConfig{steps, method}, fd_cfg,
                                               num_threads);
            }
            const std::size_t n = out.size();
            std::vector<double> price(n), delta(n), gamma(n), vega(n), theta(n), rho(n), dsens(n);
            for (std::size_t i = 0; i < n; ++i) {
                price[i] = out[i].price;
                delta[i] = out[i].delta;
                gamma[i] = out[i].gamma;
                vega[i] = out[i].vega;
                theta[i] = out[i].theta;
                rho[i] = out[i].rho;
                dsens[i] = out[i].div_sensitivity;
            }
            py::dict result;
            result["price"] = vec_to_numpy(price);
            result["delta"] = vec_to_numpy(delta);
            result["gamma"] = vec_to_numpy(gamma);
            result["vega"] = vec_to_numpy(vega);
            result["theta"] = vec_to_numpy(theta);
            result["rho"] = vec_to_numpy(rho);
            result["div_sensitivity"] = vec_to_numpy(dsens);
            return result;
        },
        py::arg("spots"), py::arg("strikes"), py::arg("maturities"), py::arg("rates"),
        py::arg("yields"), py::arg("volatilities"), py::arg("is_call"), py::arg("is_american"),
        py::arg("div_offsets") = std::nullopt, py::arg("div_times") = std::nullopt,
        py::arg("div_amounts") = std::nullopt, py::arg("steps") = 200,
        py::arg("method") = lattice::TreeMethod::CRR, py::arg("num_threads") = 0,
        py::arg("spot_rel_bump") = 1.0e-4, py::arg("vol_bump") = 1.0e-4,
        py::arg("rate_bump") = 1.0e-4, py::arg("div_bump") = 1.0e-4);

    // Hand-written reverse-mode Adjoint (AAD) pricer (single + batch).
    m.def(
        "price_adjoint_single",
        [](const lattice::OptionSpec& opt, const lattice::Market& mkt,
           const std::vector<lattice::Dividend>& divs, const lattice::TreeConfig& cfg) {
            return lattice::price_adjoint(opt, mkt, divs, cfg);
        },
        py::arg("option"), py::arg("market"), py::arg("dividends") = std::vector<lattice::Dividend>{},
        py::arg("config") = lattice::TreeConfig{});

    m.def(
        "adjoint_gamma",
        [](const lattice::OptionSpec& opt, const lattice::Market& mkt,
           const std::vector<lattice::Dividend>& divs, const lattice::TreeConfig& cfg,
           double spot_rel_bump) {
            return lattice::adjoint_gamma(opt, mkt, divs, cfg, spot_rel_bump);
        },
        py::arg("option"), py::arg("market"), py::arg("dividends") = std::vector<lattice::Dividend>{},
        py::arg("config") = lattice::TreeConfig{}, py::arg("spot_rel_bump") = 1.0e-4,
        "Gamma via central difference of two C++ adjoint delta passes.");

    m.def(
        "price_adjoint",
        [](const DoubleArray& spots, const DoubleArray& strikes, const DoubleArray& maturities,
           const DoubleArray& rates, const DoubleArray& yields, const DoubleArray& volatilities,
           const UInt8Array& is_call, const UInt8Array& is_american,
           const std::optional<Int32Array>& div_offsets,
           const std::optional<DoubleArray>& div_times,
           const std::optional<DoubleArray>& div_amounts, int steps, lattice::TreeMethod method,
           int num_threads) {
            auto batch = build_batch_from_numpy(spots, strikes, maturities, rates, yields,
                                                volatilities, is_call, is_american, div_offsets,
                                                div_times, div_amounts);
            std::vector<lattice::AdjointResult> out;
            {
                py::gil_scoped_release release;
                out = lattice::price_adjoint_batch(batch, lattice::TreeConfig{steps, method},
                                                   num_threads);
            }
            const std::size_t n = out.size();
            std::vector<double> price(n), delta(n), vega(n), rho(n), dsens(n);
            for (std::size_t i = 0; i < n; ++i) {
                price[i] = out[i].price;
                delta[i] = out[i].delta;
                vega[i] = out[i].vega;
                rho[i] = out[i].rho;
                dsens[i] = out[i].div_sensitivity;
            }
            py::dict result;
            result["price"] = vec_to_numpy(price);
            result["delta"] = vec_to_numpy(delta);
            result["vega"] = vec_to_numpy(vega);
            result["rho"] = vec_to_numpy(rho);
            result["div_sensitivity"] = vec_to_numpy(dsens);
            return result;
        },
        py::arg("spots"), py::arg("strikes"), py::arg("maturities"), py::arg("rates"),
        py::arg("yields"), py::arg("volatilities"), py::arg("is_call"), py::arg("is_american"),
        py::arg("div_offsets") = std::nullopt, py::arg("div_times") = std::nullopt,
        py::arg("div_amounts") = std::nullopt, py::arg("steps") = 200,
        py::arg("method") = lattice::TreeMethod::CRR, py::arg("num_threads") = 0);

    // Runtime capability helpers.
    m.def(
        "hello",
        []() -> std::string { return "LNG Option Lattice Engine (_lattice) ready"; },
        "Smoke-test greeting confirming the pybind11 C++ extension loaded.");
    m.def("openmp_max_threads", []() -> int {
#ifdef _OPENMP
        return omp_get_max_threads();
#else
        return 1;
#endif
    });
    m.def("set_num_threads", &lattice::set_num_threads, py::arg("num_threads"),
          "Set the default OpenMP thread count for subsequent batch calls.");

    // Optional CUDA batch pricer.
    m.def("cuda_available", &lattice::cuda_available);
    m.def(
        "price_cuda",
        [](const DoubleArray& spots, const DoubleArray& strikes, const DoubleArray& maturities,
           const DoubleArray& rates, const DoubleArray& yields, const DoubleArray& volatilities,
           const UInt8Array& is_call, const UInt8Array& is_american,
           const std::optional<Int32Array>& div_offsets,
           const std::optional<DoubleArray>& div_times,
           const std::optional<DoubleArray>& div_amounts, int steps, lattice::TreeMethod method) {
            auto batch = build_batch_from_numpy(spots, strikes, maturities, rates, yields,
                                                volatilities, is_call, is_american, div_offsets,
                                                div_times, div_amounts);
            std::vector<double> out;
            {
                py::gil_scoped_release release;
                out = lattice::price_batch_cuda(batch, lattice::TreeConfig{steps, method});
            }
            return vec_to_numpy(out);
        },
        py::arg("spots"), py::arg("strikes"), py::arg("maturities"), py::arg("rates"),
        py::arg("yields"), py::arg("volatilities"), py::arg("is_call"), py::arg("is_american"),
        py::arg("div_offsets") = std::nullopt, py::arg("div_times") = std::nullopt,
        py::arg("div_amounts") = std::nullopt, py::arg("steps") = 200,
        py::arg("method") = lattice::TreeMethod::CRR);
}
