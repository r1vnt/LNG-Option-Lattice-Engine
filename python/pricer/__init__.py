"""LNG Option Lattice Engine — public Python API (PyTorch, C++/OpenMP/CUDA, data, calibration)."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

__version__ = "0.1.0"

if sys.platform == "win32":
    # Ensure compiler runtime DLLs (e.g., MSYS2/MinGW OpenMP) are discoverable by CPython
    # when loading locally built native extensions such as pricer._lattice.
    _gxx = shutil.which("g++")
    if _gxx:
        _mingw_bin = Path(_gxx).resolve().parent
        if _mingw_bin.is_dir():
            os.add_dll_directory(str(_mingw_bin))

from pricer.black_scholes import bs_greeks, bs_implied_vol, bs_price  # noqa: E402
from pricer.calibrate import (  # noqa: E402
    CalibrationResult,
    SVICalibrationResult,
    calibrate_nelder_mead_cpp,
    calibrate_svi_slice_nelder_mead_cpp,
    calibrate_svi_slice_torch,
    calibrate_torch_adam_lbfgs,
)
from pricer.config import (  # noqa: E402
    RuntimeConfig,
    load_model_config,
    resolve_device,
    resolve_dtype,
)
from pricer.data import (  # noqa: E402
    clean_option_chain,
    clean_option_chain_with_log,
    list_snapshot_dates,
    load_all_snapshots,
    load_dividend_schedule,
    load_price_history,
    load_rates,
    load_snapshot,
)
from pricer.dividends import (  # noqa: E402
    chain_dividend_schedules,
    dividends_between,
    dividends_to_csr,
    dividends_to_padded_tensors,
    project_quarterly_dividends,
)
from pricer.exdiv_tracker import analyze_missed_exdiv_exercise  # noqa: E402
from pricer.forward import (  # noqa: E402
    attach_implied_forwards,
    compare_forward_vs_dividends,
    estimate_implied_forwards,
)
from pricer.gas import (  # noqa: E402
    build_gas_spread_table,
    compute_bipower_volatility,
    compute_export_spread,
    compute_multivariate_rolling_betas,
    compute_rogers_satchell_volatility,
    compute_rolling_betas,
    convert_ttf_to_usd_mmbtu,
    detect_futures_roll_days,
    filter_first_of_month_roll_jumps,
    run_spy_controlled_gas_regressions,
)
from pricer.greeks import autodiff_greeks  # noqa: E402
from pricer.hedging import (  # noqa: E402
    run_historical_lng_hedging_backtest,
    run_monte_carlo_exdiv_hedging,
    simulate_exdiv_hedge_path,
)
from pricer.implied_vol import implied_vol_cpp, implied_vol_torch  # noqa: E402
from pricer.plots import PALETTE, apply_plot_style, save_figure  # noqa: E402
from pricer.surface import (  # noqa: E402
    SVIParams,
    butterfly_g,
    fit_svi_slice,
    fit_svi_surface,
    svi_implied_vol,
    svi_total_variance,
)
from pricer.torch_tree import price_tree_torch, smooth_max  # noqa: E402
from pricer.underlying import Underlying, UnderlyingRegistry, load_underlyings  # noqa: E402

__all__ = [
    "CalibrationResult",
    "PALETTE",
    "RuntimeConfig",
    "SVICalibrationResult",
    "SVIParams",
    "Underlying",
    "UnderlyingRegistry",
    "__version__",
    "analyze_missed_exdiv_exercise",
    "apply_plot_style",
    "attach_implied_forwards",
    "autodiff_greeks",
    "bs_greeks",
    "bs_implied_vol",
    "bs_price",
    "build_gas_spread_table",
    "butterfly_g",
    "calibrate_nelder_mead_cpp",
    "calibrate_svi_slice_nelder_mead_cpp",
    "calibrate_svi_slice_torch",
    "calibrate_torch_adam_lbfgs",
    "chain_dividend_schedules",
    "clean_option_chain",
    "clean_option_chain_with_log",
    "compare_forward_vs_dividends",
    "compute_bipower_volatility",
    "compute_export_spread",
    "compute_multivariate_rolling_betas",
    "compute_rogers_satchell_volatility",
    "compute_rolling_betas",
    "convert_ttf_to_usd_mmbtu",
    "detect_futures_roll_days",
    "dividends_between",
    "dividends_to_csr",
    "dividends_to_padded_tensors",
    "estimate_implied_forwards",
    "filter_first_of_month_roll_jumps",
    "fit_svi_slice",
    "fit_svi_surface",
    "implied_vol_cpp",
    "implied_vol_torch",
    "list_snapshot_dates",
    "load_all_snapshots",
    "load_dividend_schedule",
    "load_model_config",
    "load_price_history",
    "load_rates",
    "load_snapshot",
    "load_underlyings",
    "price_tree_torch",
    "project_quarterly_dividends",
    "resolve_device",
    "resolve_dtype",
    "run_historical_lng_hedging_backtest",
    "run_monte_carlo_exdiv_hedging",
    "run_spy_controlled_gas_regressions",
    "save_figure",
    "simulate_exdiv_hedge_path",
    "smooth_max",
    "svi_implied_vol",
    "svi_total_variance",
]
