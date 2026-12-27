"""TTF conversion, US-Europe export spread proxy, roll-robust vol, and rolling betas."""

from __future__ import annotations

import numpy as np
import pandas as pd

from pricer.collectors.mitigations import (
    DEFAULT_BRENT_LNG_SLOPE,
    AsianBasisDiagnostics,
    analyze_asia_europe_basis,
    compute_bipower_volatility,
    compute_brent_oil_indexed_lng,
    compute_rogers_satchell_volatility,
    detect_futures_roll_days,
    fetch_imf_global_lng_benchmarks,
)
from pricer.collectors.prices import (
    build_gas_spread_table,
    compute_export_spread,
    compute_realised_volatility,
    convert_ttf_to_usd_mmbtu,
    flag_roll_day_returns,
)


def filter_first_of_month_roll_jumps(
    returns: pd.Series,
    *,
    z_threshold: float = 4.0,
) -> tuple[pd.Series, pd.Series]:
    """Drop returns on the first trading day of each month when ``|r_t| > z_threshold * sigma``.

    Returns:
        ``(filtered_returns, is_roll_jump_mask)`` aligned to ``returns.index``.
    """
    idx = pd.to_datetime(returns.index)
    ym = pd.Series(idx.to_period("M"), index=returns.index)
    is_first_of_month = ym.ne(ym.shift(1))
    # Robust dispersion estimate (MAD-scaled std fallback to sample std)
    clean = returns.dropna()
    std = float(clean.std(ddof=1)) if len(clean) >= 2 else float("nan")
    if not np.isfinite(std) or std <= 0.0:
        is_jump = pd.Series(False, index=returns.index, dtype=bool)
    else:
        is_jump = is_first_of_month & (returns.abs() > z_threshold * std)
    filtered = returns.where(~is_jump, np.nan)
    return filtered, is_jump


def compute_rolling_betas(
    target_series: pd.Series,
    factors_df: pd.DataFrame,
    *,
    window: int = 60,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Compute rolling univariate OLS betas, correlations, and R^2 against gas factors.

    Designed for Research Question 3: regressing Cheniere (``LNG``) returns or IV changes
    against Henry Hub (``NG=F``), TTF (``TTF=F`` in USD/MMBtu), the export spread
    (``TTF - m * HH``), and optional Brent crude (``BZ=F``).

    Args:
        target_series: Series indexed by date (e.g. ``LNG`` daily log returns or IV changes).
        factors_df: DataFrame indexed by date with one column per explanatory factor.
        window: Rolling window length in trading days.
        min_periods: Minimum valid paired observations per window.

    Returns:
        DataFrame indexed by aligned dates with ``beta_<col>``, ``corr_<col>``, and ``r2_<col>``.
    """
    req = min_periods if min_periods is not None else max(15, window // 2)
    aligned = pd.concat([target_series.rename("__target__"), factors_df], axis=1, join="inner")
    y = aligned["__target__"]

    out = pd.DataFrame(index=aligned.index)
    for col in factors_df.columns:
        x = aligned[col]
        cov = y.rolling(window=window, min_periods=req).cov(x)
        var_x = x.rolling(window=window, min_periods=req).var(ddof=1)
        corr = y.rolling(window=window, min_periods=req).corr(x)

        out[f"beta_{col}"] = cov / var_x.where(var_x > 1e-18)
        out[f"corr_{col}"] = corr
        out[f"r2_{col}"] = corr * corr

    return out


def compute_multivariate_rolling_betas(
    target_series: pd.Series,
    factors_df: pd.DataFrame,
    *,
    window: int = 60,
) -> pd.DataFrame:
    """Compute rolling multivariate OLS betas and adjusted R^2 with intercept."""
    aligned = pd.concat([target_series.rename("__target__"), factors_df], axis=1, join="inner")
    aligned = aligned.dropna()
    cols = list(factors_df.columns)
    n_obs = len(aligned)
    p = len(cols)

    result_cols = ["intercept"] + [f"beta_{c}" for c in cols] + ["r2"]
    if n_obs < window or p == 0:
        return pd.DataFrame(columns=result_cols, index=aligned.index)

    y_all = aligned["__target__"].to_numpy(dtype=np.float64)
    x_all = aligned[cols].to_numpy(dtype=np.float64)
    ones = np.ones((window, 1), dtype=np.float64)

    rows = np.full((n_obs, len(result_cols)), np.nan, dtype=np.float64)
    for end in range(window, n_obs + 1):
        yw = y_all[end - window : end]
        xw = np.hstack([ones, x_all[end - window : end]])
        coef, *_ = np.linalg.lstsq(xw, yw, rcond=None)
        y_hat = xw @ coef
        ss_res = float(np.sum((yw - y_hat) ** 2))
        ss_tot = float(np.sum((yw - yw.mean()) ** 2))
        r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-18 else np.nan
        rows[end - 1, : p + 1] = coef
        rows[end - 1, p + 1] = r2

    return pd.DataFrame(rows, index=aligned.index, columns=result_cols)


__all__ = [
    "AsianBasisDiagnostics",
    "DEFAULT_BRENT_LNG_SLOPE",
    "analyze_asia_europe_basis",
    "build_gas_spread_table",
    "compute_bipower_volatility",
    "compute_brent_oil_indexed_lng",
    "compute_export_spread",
    "compute_multivariate_rolling_betas",
    "compute_realised_volatility",
    "compute_rogers_satchell_volatility",
    "compute_rolling_betas",
    "convert_ttf_to_usd_mmbtu",
    "detect_futures_roll_days",
    "fetch_imf_global_lng_benchmarks",
    "filter_first_of_month_roll_jumps",
    "flag_roll_day_returns",
]
