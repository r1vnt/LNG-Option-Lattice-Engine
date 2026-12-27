"""Historical OHLCV price collector, roll-day return filter, and TTF-HH export spread builder."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Set
from datetime import date

import numpy as np
import pandas as pd

from pricer.collectors.mitigations import (
    compute_bipower_volatility,
    compute_rogers_satchell_volatility,
    detect_futures_roll_days,
)
from pricer.collectors.tickers import (
    DEFAULT_HH_MULTIPLIER,
    DUTCH_TTF,
    EURUSD,
    HENRY_HUB,
    MWH_TO_MMBTU,
    PRICE_TICKERS,
    TickerSpec,
    get_ticker_spec,
)
from pricer.collectors.yfinance_client import YFinanceClient

logger = logging.getLogger(__name__)

PRICE_COLUMNS: tuple[str, ...] = (
    "date",
    "symbol",
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "dividends",
    "stock_splits",
    "log_return",
    "adj_log_return",
)

GAS_SPREAD_COLUMNS: tuple[str, ...] = (
    "date",
    "hh_usd_mmbtu",
    "ttf_eur_mwh",
    "eurusd",
    "ttf_usd_mwh",
    "ttf_usd_mmbtu",
    "hh_multiplier",
    "hh_cost_usd_mmbtu",
    "export_spread_usd_mmbtu",
    "raw_spread_usd_mmbtu",
    "ttf_hh_ratio",
    "hh_log_return",
    "hh_is_roll_day",
    "hh_log_return_clean",
    "hh_derolled_return",
    "ttf_usd_log_return",
    "ttf_is_roll_day",
    "ttf_usd_log_return_clean",
    "ttf_derolled_return",
    "spread_change_usd_mmbtu",
    "hh_realised_vol_20d",
    "hh_rs_vol_20d",
    "hh_bipower_vol_20d",
    "ttf_usd_realised_vol_20d",
    "ttf_rs_vol_20d",
    "ttf_bipower_vol_20d",
)


def convert_ttf_to_usd_mmbtu(
    ttf_eur_mwh: float | pd.Series,
    eurusd: float | pd.Series,
) -> float | pd.Series:
    """Convert Dutch TTF (EUR/MWh) into USD/MMBtu using 1 MWh = 3.412 MMBtu."""
    return (ttf_eur_mwh * eurusd) / MWH_TO_MMBTU


def compute_export_spread(
    ttf_usd_mmbtu: float | pd.Series,
    hh_usd_mmbtu: float | pd.Series,
    hh_multiplier: float = DEFAULT_HH_MULTIPLIER,
) -> float | pd.Series:
    """Compute the US-Europe LNG export spread proxy: ``TTF_{$/MMBtu} - m * HH``.

    Uses Cheniere's approximate long-term gas-cost multiplier ``m`` (default ``1.15``)
    and ignores shipping, regasification, and fixed liquefaction fees.
    """
    return ttf_usd_mmbtu - hh_multiplier * hh_usd_mmbtu


def flag_roll_day_returns(
    log_returns: pd.Series,
    *,
    dates: pd.Series | None = None,
    threshold: float = 0.15,
    mad_z_threshold: float | None = 6.0,
    known_roll_dates: Set[date] | None = None,
) -> pd.Series:
    """Flag likely futures contract roll days on continuous front-month series (NG=F, TTF=F).

    Continuous front-month Yahoo series jump when the active contract rolls across months
    (especially shoulder-to-winter rolls). A return is flagged if:
    - its date is in ``known_roll_dates``, OR
    - ``|r_t| > threshold`` (default 15% single-day log-return), OR
    - when ``mad_z_threshold`` is set and ``|r_t| > 0.5 * threshold``, its robust MAD
      z-score exceeds ``mad_z_threshold``.
    """
    abs_ret = log_returns.abs()
    is_roll = abs_ret > threshold

    if mad_z_threshold is not None:
        valid = log_returns.dropna()
        if len(valid) >= 10:
            median = float(valid.median())
            mad = float((valid - median).abs().median())
            robust_sigma = 1.4826 * mad
            if robust_sigma > 0.0:
                z_score = (log_returns - median).abs() / robust_sigma
                is_roll = is_roll | ((z_score > mad_z_threshold) & (abs_ret > 0.5 * threshold))

    if known_roll_dates and dates is not None:
        date_vals = pd.to_datetime(dates).dt.date
        is_roll = is_roll | date_vals.isin(known_roll_dates)

    return is_roll.fillna(False).astype(bool)


def compute_realised_volatility(
    log_returns: pd.Series,
    *,
    is_roll_day: pd.Series | None = None,
    window: int = 20,
    min_periods: int | None = None,
    annualization: int = 252,
) -> pd.Series:
    """Compute annualised rolling realised volatility after filtering out roll-day returns."""
    clean = log_returns.mask(is_roll_day.astype(bool)) if is_roll_day is not None else log_returns
    req_periods = min_periods if min_periods is not None else max(5, window // 2)
    return clean.rolling(window=window, min_periods=req_periods).std(ddof=1) * np.sqrt(
        annualization
    )


def _normalize_date_index(index: pd.Index) -> pd.Series:
    """Convert a yfinance DatetimeIndex into timezone-naive calendar dates (Timestamp midnight)."""
    dt_idx = pd.DatetimeIndex(index)
    if dt_idx.tz is not None:
        dt_idx = dt_idx.tz_localize(None)
    return pd.Series(dt_idx.normalize(), dtype="datetime64[ns]")


def normalize_price_history(raw_df: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Standardize a yfinance OHLCV DataFrame into a clean typed schema."""
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=list(PRICE_COLUMNS))

    df = raw_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    col_map = {str(col).strip().lower(): col for col in df.columns}

    def _get_float(name: str, fallback: pd.Series | float = np.nan) -> pd.Series:
        if name in col_map:
            return pd.to_numeric(df[col_map[name]], errors="coerce").astype("float64")
        if isinstance(fallback, pd.Series):
            return fallback.astype("float64")
        return pd.Series(fallback, index=df.index, dtype="float64")

    close = _get_float("close")
    adj_close = _get_float("adj close", fallback=close)

    out = pd.DataFrame(
        {
            "date": _normalize_date_index(df.index).to_numpy(),
            "symbol": symbol,
            "open": _get_float("open").to_numpy(),
            "high": _get_float("high").to_numpy(),
            "low": _get_float("low").to_numpy(),
            "close": close.to_numpy(),
            "adj_close": adj_close.to_numpy(),
            "volume": _get_float("volume", fallback=0.0).fillna(0.0).to_numpy(),
            "dividends": _get_float("dividends", fallback=0.0).fillna(0.0).to_numpy(),
            "stock_splits": _get_float("stock splits", fallback=0.0).fillna(0.0).to_numpy(),
        }
    )

    out = out.dropna(subset=["date", "close"])
    out = (
        out.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    )

    valid_close = out["close"].where(out["close"] > 0.0)
    valid_adj = out["adj_close"].where(out["adj_close"] > 0.0)
    out["log_return"] = np.log(valid_close / valid_close.shift(1))
    out["adj_log_return"] = np.log(valid_adj / valid_adj.shift(1))

    return out[list(PRICE_COLUMNS)]


def build_gas_spread_table(
    henry_hub_df: pd.DataFrame,
    ttf_df: pd.DataFrame,
    eurusd_df: pd.DataFrame,
    *,
    hh_multiplier: float = DEFAULT_HH_MULTIPLIER,
    roll_return_threshold: float = 0.15,
    fx_ffill_limit: int = 3,
    known_hh_roll_dates: Set[date] | None = None,
    known_ttf_roll_dates: Set[date] | None = None,
) -> pd.DataFrame:
    """Align NG=F, TTF=F, and EURUSD=X and build the US-Europe export spread proxy.

    Formulas:
        ``TTF_USD_MMBtu = (TTF_EUR_MWh * EURUSD) / 3.412``
        ``export_spread_usd_mmbtu = TTF_USD_MMBtu - m * HH`` (default ``m = 1.15``)

    Roll-day jumps on the continuous front-month series (``NG=F``, ``TTF=F``) are flagged
    and masked before computing 20-day annualised realised volatility.
    Note: Asian LNG (JKM) has no reliable free daily series and is intentionally omitted.
    """
    if henry_hub_df.empty or ttf_df.empty or eurusd_df.empty:
        return pd.DataFrame(columns=list(GAS_SPREAD_COLUMNS))

    hh = henry_hub_df[["date", "close"]].rename(columns={"close": "hh_usd_mmbtu"})
    ttf = ttf_df[["date", "close"]].rename(columns={"close": "ttf_eur_mwh"})
    fx = eurusd_df[["date", "close"]].rename(columns={"close": "eurusd"})

    # Merge gas benchmarks on shared trading days, then align FX with short ffill for holidays.
    gas = pd.merge(hh, ttf, on="date", how="inner")
    if gas.empty:
        return pd.DataFrame(columns=list(GAS_SPREAD_COLUMNS))

    fx_indexed = fx.drop_duplicates(subset=["date"], keep="last").set_index("date").sort_index()
    all_dates = pd.Index(sorted(set(gas["date"]).union(set(fx_indexed.index))))
    fx_aligned = fx_indexed.reindex(all_dates).ffill(limit=fx_ffill_limit)

    merged = gas.merge(
        fx_aligned.reset_index().rename(columns={"index": "date"}),
        on="date",
        how="left",
    )
    merged = merged.dropna(subset=["hh_usd_mmbtu", "ttf_eur_mwh", "eurusd"]).sort_values("date")
    merged = merged.reset_index(drop=True)

    merged["ttf_usd_mwh"] = merged["ttf_eur_mwh"] * merged["eurusd"]
    merged["ttf_usd_mmbtu"] = convert_ttf_to_usd_mmbtu(merged["ttf_eur_mwh"], merged["eurusd"])
    merged["hh_multiplier"] = float(hh_multiplier)
    merged["hh_cost_usd_mmbtu"] = float(hh_multiplier) * merged["hh_usd_mmbtu"]
    merged["export_spread_usd_mmbtu"] = compute_export_spread(
        merged["ttf_usd_mmbtu"],
        merged["hh_usd_mmbtu"],
        hh_multiplier=hh_multiplier,
    )
    merged["raw_spread_usd_mmbtu"] = merged["ttf_usd_mmbtu"] - merged["hh_usd_mmbtu"]
    merged["ttf_hh_ratio"] = merged["ttf_usd_mmbtu"] / merged["hh_usd_mmbtu"].where(
        merged["hh_usd_mmbtu"] > 0.0
    )

    hh_pos = merged["hh_usd_mmbtu"].where(merged["hh_usd_mmbtu"] > 0.0)
    ttf_pos = merged["ttf_usd_mmbtu"].where(merged["ttf_usd_mmbtu"] > 0.0)
    merged["hh_log_return"] = np.log(hh_pos / hh_pos.shift(1))
    merged["ttf_usd_log_return"] = np.log(ttf_pos / ttf_pos.shift(1))

    # Prefer calendar + OHLC overnight-gap roll detection when OHLC columns are available;
    # fall back to close-only return threshold when only close prices are supplied.
    ohlc_cols = {"open", "high", "low", "close"}
    if ohlc_cols.issubset(henry_hub_df.columns):
        hh_ohlc = henry_hub_df.sort_values("date").drop_duplicates("date", keep="last")
        hh_roll = detect_futures_roll_days(
            hh_ohlc,
            symbol=HENRY_HUB.symbol,
            known_roll_dates=known_hh_roll_dates,
        )
        hh_roll_map = pd.DataFrame(
            {
                "date": hh_ohlc["date"].to_numpy(),
                "hh_is_roll_day": hh_roll["is_roll_day"].to_numpy(),
                "hh_derolled_return": hh_roll["derolled_log_return"].to_numpy(),
                "hh_rs_vol_20d": compute_rogers_satchell_volatility(
                    hh_ohlc, window=20, is_roll_day=hh_roll["is_roll_day"]
                ).to_numpy(),
            }
        )
        merged = merged.merge(hh_roll_map, on="date", how="left")
        merged["hh_is_roll_day"] = merged["hh_is_roll_day"].fillna(False).astype(bool)
    else:
        merged["hh_is_roll_day"] = flag_roll_day_returns(
            merged["hh_log_return"],
            dates=merged["date"],
            threshold=roll_return_threshold,
            known_roll_dates=known_hh_roll_dates,
        )
        merged["hh_derolled_return"] = merged["hh_log_return"].mask(merged["hh_is_roll_day"])
        merged["hh_rs_vol_20d"] = np.nan

    if ohlc_cols.issubset(ttf_df.columns):
        ttf_ohlc = ttf_df.sort_values("date").drop_duplicates("date", keep="last")
        ttf_roll = detect_futures_roll_days(
            ttf_ohlc,
            symbol=DUTCH_TTF.symbol,
            known_roll_dates=known_ttf_roll_dates,
        )
        ttf_roll_map = pd.DataFrame(
            {
                "date": ttf_ohlc["date"].to_numpy(),
                "ttf_is_roll_day": ttf_roll["is_roll_day"].to_numpy(),
                "ttf_derolled_return": ttf_roll["derolled_log_return"].to_numpy(),
                "ttf_rs_vol_20d": compute_rogers_satchell_volatility(
                    ttf_ohlc, window=20, is_roll_day=ttf_roll["is_roll_day"]
                ).to_numpy(),
            }
        )
        merged = merged.merge(ttf_roll_map, on="date", how="left")
        merged["ttf_is_roll_day"] = merged["ttf_is_roll_day"].fillna(False).astype(bool)
    else:
        merged["ttf_is_roll_day"] = flag_roll_day_returns(
            merged["ttf_usd_log_return"],
            dates=merged["date"],
            threshold=roll_return_threshold,
            known_roll_dates=known_ttf_roll_dates,
        )
        merged["ttf_derolled_return"] = merged["ttf_usd_log_return"].mask(merged["ttf_is_roll_day"])
        merged["ttf_rs_vol_20d"] = np.nan

    merged["hh_log_return_clean"] = merged["hh_log_return"].mask(merged["hh_is_roll_day"])
    merged["ttf_usd_log_return_clean"] = merged["ttf_usd_log_return"].mask(
        merged["ttf_is_roll_day"]
    )
    merged["spread_change_usd_mmbtu"] = merged["export_spread_usd_mmbtu"].diff()

    # De-rolled close-to-close vol + model-free jump-robust Bipower Variation vol.
    merged["hh_realised_vol_20d"] = compute_realised_volatility(
        merged["hh_derolled_return"],
        is_roll_day=None,
        window=20,
    )
    merged["hh_bipower_vol_20d"] = compute_bipower_volatility(
        merged["hh_log_return"],
        window=20,
    )
    merged["ttf_usd_realised_vol_20d"] = compute_realised_volatility(
        merged["ttf_derolled_return"],
        is_roll_day=None,
        window=20,
    )
    merged["ttf_bipower_vol_20d"] = compute_bipower_volatility(
        merged["ttf_usd_log_return"],
        window=20,
    )

    return merged[list(GAS_SPREAD_COLUMNS)]


class PriceCollector:
    """Collects historical OHLCV price series for equities, ETFs, indices, futures, and FX."""

    def __init__(self, client: YFinanceClient | None = None) -> None:
        self.client = client or YFinanceClient()

    def collect_symbol(
        self,
        symbol: str,
        *,
        period: str = "2y",
        start: date | None = None,
        end: date | None = None,
    ) -> pd.DataFrame:
        """Fetch and normalize daily OHLCV history for a single ticker."""
        raw = self.client.get_history(
            symbol,
            period=period,
            start=start,
            end=end,
            interval="1d",
            auto_adjust=False,
            actions=True,
        )
        return normalize_price_history(raw, symbol)

    def collect_all(
        self,
        tickers: Iterable[TickerSpec | str] = PRICE_TICKERS,
        *,
        period: str = "2y",
        start: date | None = None,
        end: date | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Collect normalized OHLCV history for each requested ticker."""
        results: dict[str, pd.DataFrame] = {}
        for item in tickers:
            spec = item if isinstance(item, TickerSpec) else get_ticker_spec(item)
            logger.info("Collecting price history for %s (%s)", spec.symbol, spec.name)
            results[spec.symbol] = self.collect_symbol(
                spec.symbol,
                period=period,
                start=start,
                end=end,
            )
        return results

    @staticmethod
    def build_gas_spread(
        price_frames: dict[str, pd.DataFrame],
        *,
        hh_multiplier: float = DEFAULT_HH_MULTIPLIER,
        roll_return_threshold: float = 0.15,
    ) -> pd.DataFrame:
        """Build the aligned Henry Hub / TTF / EURUSD export spread table."""
        return build_gas_spread_table(
            price_frames.get(HENRY_HUB.symbol, pd.DataFrame()),
            price_frames.get(DUTCH_TTF.symbol, pd.DataFrame()),
            price_frames.get(EURUSD.symbol, pd.DataFrame()),
            hh_multiplier=hh_multiplier,
            roll_return_threshold=roll_return_threshold,
        )
