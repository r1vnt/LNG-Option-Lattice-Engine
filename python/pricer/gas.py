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


def run_spy_controlled_gas_regressions(
    lng_returns: pd.Series,
    spy_returns: pd.Series,
    hh_returns: pd.Series,
    ttf_returns: pd.Series,
    spread_changes: pd.Series,
    *,
    horizons: tuple[int, ...] = (1, 2, 5),
) -> pd.DataFrame:
    """Regress Cheniere (LNG) returns on SPY + gas factors over 1d, 2d, and 5d horizons.

    Multi-day horizons (2d, 5d) resolve the timezone mismatch between European TTF settlement
    (~17:00 CET) and New York equity close (16:00 EST). Including ``SPY`` isolates gas-market
    exposure from broad US equity-market beta, reporting incremental R^2 above SPY alone.
    """
    df = pd.concat(
        [
            lng_returns.rename("lng"),
            spy_returns.rename("spy"),
            hh_returns.rename("hh"),
            ttf_returns.rename("ttf"),
            spread_changes.rename("spread"),
        ],
        axis=1,
        join="inner",
    ).dropna()

    def _ols(y: np.ndarray, cols: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
        x = np.column_stack([np.ones(len(y))] + cols)
        coef, *_ = np.linalg.lstsq(x, y, rcond=None)
        resid = y - x @ coef
        ss_res = float(np.sum(resid * resid))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else float("nan")
        dof = max(len(y) - x.shape[1], 1)
        s2 = ss_res / dof
        cov = s2 * np.linalg.pinv(x.T @ x)
        se = np.sqrt(np.maximum(np.diag(cov), 1e-30))
        t_stats = coef / se
        return coef, t_stats, r2

    rows: list[dict[str, object]] = []
    for h in horizons:
        # Non-overlapping h-day sums eliminate overlapping-window autocorrelation in t-stats.
        agg = df.rolling(h).sum().iloc[h - 1 :: h].dropna()
        y = agg["lng"].to_numpy(dtype=np.float64)
        spy = agg["spy"].to_numpy(dtype=np.float64)
        hh = agg["hh"].to_numpy(dtype=np.float64)
        ttf = agg["ttf"].to_numpy(dtype=np.float64)
        sp = agg["spread"].to_numpy(dtype=np.float64)

        _, _, r2_spy_only = _ols(y, [spy])

        for name, fac in [
            ("SPY only (market baseline)", None),
            ("Henry Hub (NG=F, + SPY control)", hh),
            ("Dutch TTF (TTF=F USD, + SPY control)", ttf),
            ("Export Spread change (+ SPY control)", sp),
        ]:
            if fac is None:
                c, t, r2 = _ols(y, [spy])
                rows.append(
                    {
                        "horizon_days": h,
                        "n_obs": int(len(y)),
                        "model": name,
                        "beta_spy": round(float(c[1]), 4),
                        "beta_factor": float("nan"),
                        "t_stat_factor": float("nan"),
                        "r2_total_pct": round(r2 * 100.0, 2),
                        "incremental_r2_above_spy_pct": 0.0,
                    }
                )
            else:
                c, t, r2 = _ols(y, [spy, fac])
                rows.append(
                    {
                        "horizon_days": h,
                        "n_obs": int(len(y)),
                        "model": name,
                        "beta_spy": round(float(c[1]), 4),
                        "beta_factor": round(float(c[2]), 4),
                        "t_stat_factor": round(float(t[2]), 2),
                        "r2_total_pct": round(r2 * 100.0, 2),
                        "incremental_r2_above_spy_pct": round((r2 - r2_spy_only) * 100.0, 2),
                    }
                )

        # Joint model: SPY + Henry Hub + Dutch TTF
        c_j, t_j, r2_j = _ols(y, [spy, hh, ttf])
        rows.append(
            {
                "horizon_days": h,
                "n_obs": int(len(y)),
                "model": "Joint: SPY + HH + TTF (TTF coef shown)",
                "beta_spy": round(float(c_j[1]), 4),
                "beta_factor": round(float(c_j[3]), 4),
                "t_stat_factor": round(float(t_j[3]), 2),
                "r2_total_pct": round(r2_j * 100.0, 2),
                "incremental_r2_above_spy_pct": round((r2_j - r2_spy_only) * 100.0, 2),
            }
        )

    return pd.DataFrame(rows)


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
    "run_spy_controlled_gas_regressions",
]
