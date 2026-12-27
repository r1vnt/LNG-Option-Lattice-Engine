"""Risk-free rate collector (^IRX via yfinance with automatic FRED DGS3MO fallback)."""

from __future__ import annotations

import io
import logging
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
import requests

from pricer.collectors.tickers import FRED_DGS3MO_CSV_URL, RATE_TICKER
from pricer.collectors.yfinance_client import YFinanceClient

logger = logging.getLogger(__name__)

RATE_COLUMNS: tuple[str, ...] = (
    "date",
    "symbol",
    "source",
    "rate_pct",
    "rate_decimal",
    "rate_continuous",
)


@dataclass(frozen=True, slots=True)
class RateQuote:
    """Single risk-free rate observation."""

    as_of: date
    symbol: str
    source: str
    rate_pct: float
    rate_decimal: float
    rate_continuous: float


def normalize_rate_series(
    dates: pd.Series | pd.Index,
    rate_pct: pd.Series,
    *,
    symbol: str,
    source: str,
) -> pd.DataFrame:
    """Normalize raw annualized percentage yields into decimal and continuous rates."""
    dt_idx = pd.DatetimeIndex(dates)
    if dt_idx.tz is not None:
        dt_idx = dt_idx.tz_localize(None)

    pct = pd.to_numeric(rate_pct, errors="coerce").astype("float64")
    df = pd.DataFrame(
        {
            "date": dt_idx.normalize().to_numpy(),
            "symbol": symbol,
            "source": source,
            "rate_pct": pct.to_numpy(),
        }
    )
    df = df.dropna(subset=["date", "rate_pct"])
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

    df["rate_decimal"] = df["rate_pct"] / 100.0
    # Convert annualized simple/effective rate y to continuously compounded r = ln(1 + y).
    df["rate_continuous"] = np.log1p(df["rate_decimal"].clip(lower=-0.99))
    return df[list(RATE_COLUMNS)]


def fetch_fred_dgs3mo(
    *,
    start: date | None = None,
    end: date | None = None,
    timeout_seconds: float = 15.0,
    url: str = FRED_DGS3MO_CSV_URL,
) -> pd.DataFrame:
    """Download 3-Month Treasury Constant Maturity Rate (DGS3MO) directly from FRED CSV."""
    resp = requests.get(url, timeout=timeout_seconds)
    resp.raise_for_status()
    raw = pd.read_csv(io.StringIO(resp.text))
    if raw.empty or len(raw.columns) < 2:
        return pd.DataFrame(columns=list(RATE_COLUMNS))

    date_col = raw.columns[0]
    val_col = raw.columns[1]
    raw[date_col] = pd.to_datetime(raw[date_col], errors="coerce")
    raw[val_col] = pd.to_numeric(raw[val_col], errors="coerce")
    raw = raw.dropna(subset=[date_col, val_col])

    if start is not None:
        raw = raw[raw[date_col] >= pd.Timestamp(start)]
    if end is not None:
        raw = raw[raw[date_col] < pd.Timestamp(end)]

    return normalize_rate_series(
        raw[date_col],
        raw[val_col],
        symbol="DGS3MO",
        source="fred:DGS3MO",
    )


def latest_rate(rates_df: pd.DataFrame, as_of: date | None = None) -> RateQuote:
    """Return the most recent valid risk-free rate quote on or before ``as_of``."""
    if rates_df.empty:
        raise ValueError("Risk-free rate DataFrame is empty")

    df = rates_df.dropna(subset=["date", "rate_decimal", "rate_continuous"]).sort_values("date")
    if as_of is not None:
        filtered = df[df["date"] <= pd.Timestamp(as_of)]
        if not filtered.empty:
            df = filtered

    if df.empty:
        raise ValueError(f"No valid risk-free rate available on or before {as_of}")

    row = df.iloc[-1]
    return RateQuote(
        as_of=pd.Timestamp(row["date"]).date(),
        symbol=str(row["symbol"]),
        source=str(row["source"]),
        rate_pct=float(row["rate_pct"]),
        rate_decimal=float(row["rate_decimal"]),
        rate_continuous=float(row["rate_continuous"]),
    )


class RiskFreeRateCollector:
    """Collects 13-week T-bill yield (^IRX) from yfinance with FRED DGS3MO fallback."""

    def __init__(
        self,
        client: YFinanceClient | None = None,
        fred_fetcher=fetch_fred_dgs3mo,
    ) -> None:
        self.client = client or YFinanceClient()
        self._fred_fetcher = fred_fetcher

    def collect(
        self,
        *,
        period: str = "2y",
        start: date | None = None,
        end: date | None = None,
        allow_fred_fallback: bool = True,
    ) -> tuple[pd.DataFrame, bool]:
        """Fetch risk-free rate history.

        Returns:
            ``(rates_df, used_fallback)`` where ``used_fallback`` is True if FRED DGS3MO
            was used because ``^IRX`` was unavailable or empty.
        """
        try:
            raw = self.client.get_history(
                RATE_TICKER.symbol,
                period=period,
                start=start,
                end=end,
                interval="1d",
                auto_adjust=False,
                actions=False,
            )
            if not raw.empty and "Close" in raw.columns:
                df = normalize_rate_series(
                    raw.index,
                    raw["Close"],
                    symbol=RATE_TICKER.symbol,
                    source=f"yfinance:{RATE_TICKER.symbol}",
                )
                if not df.empty:
                    return df, False
            logger.warning("^IRX returned no valid rows from yfinance.")
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to fetch %s from yfinance: %s", RATE_TICKER.symbol, exc)
            if not allow_fred_fallback:
                raise

        if not allow_fred_fallback:
            return pd.DataFrame(columns=list(RATE_COLUMNS)), False

        logger.info("Falling back to FRED DGS3MO for risk-free rate.")
        fred_df = self._fred_fetcher(start=start, end=end)
        return fred_df, True
