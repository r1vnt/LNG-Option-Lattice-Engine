"""Resilient yfinance client wrapper with retries and spot/dividend helpers."""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from datetime import UTC, date, datetime
from typing import Any, TypeVar

import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)

T = TypeVar("T")


def _is_valid_price(value: Any) -> bool:
    """Return True if value can be converted to a finite positive float."""
    if value is None:
        return False
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(numeric) and numeric > 0.0


def _coerce_date(value: Any) -> date | None:
    """Best-effort conversion of Yahoo Finance date/timestamp representations to date."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, (int, float)) and math.isfinite(value) and value > 0:
        return datetime.fromtimestamp(float(value), tz=UTC).date()
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None
        return value.date()
    if isinstance(value, str) and value.strip():
        try:
            return pd.Timestamp(value).date()
        except ValueError:
            return None
    return None


class YFinanceClient:
    """Thin, retry-capable wrapper around ``yfinance.Ticker``."""

    def __init__(
        self,
        max_retries: int = 3,
        retry_backoff_seconds: float = 1.5,
        ticker_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.max_retries = max(1, max_retries)
        self.retry_backoff_seconds = max(0.0, retry_backoff_seconds)
        self._ticker_factory = ticker_factory or yf.Ticker

    def _run_with_retry(self, label: str, fn: Callable[[], T]) -> T:
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return fn()
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt >= self.max_retries:
                    break
                delay = self.retry_backoff_seconds * (2 ** (attempt - 1))
                logger.warning(
                    "%s failed (attempt %d/%d): %s; retrying in %.2fs",
                    label,
                    attempt,
                    self.max_retries,
                    exc,
                    delay,
                )
                if delay > 0:
                    time.sleep(delay)
        assert last_exc is not None
        raise last_exc

    def ticker(self, symbol: str) -> Any:
        """Instantiate a yfinance Ticker object."""
        return self._ticker_factory(symbol)

    def get_history(
        self,
        symbol: str,
        *,
        period: str = "2y",
        start: date | str | None = None,
        end: date | str | None = None,
        interval: str = "1d",
        auto_adjust: bool = False,
        actions: bool = True,
    ) -> pd.DataFrame:
        """Fetch OHLCV history for a symbol."""

        def _fetch() -> pd.DataFrame:
            tkr = self.ticker(symbol)
            kwargs: dict[str, Any] = {
                "interval": interval,
                "auto_adjust": auto_adjust,
                "actions": actions,
            }
            if start is not None or end is not None:
                if start is not None:
                    kwargs["start"] = str(start)
                if end is not None:
                    kwargs["end"] = str(end)
            else:
                kwargs["period"] = period
            df = tkr.history(**kwargs)
            return df.copy() if isinstance(df, pd.DataFrame) else pd.DataFrame()

        return self._run_with_retry(f"history({symbol})", _fetch)

    def get_dividends(self, symbol: str) -> pd.Series:
        """Fetch historical dividend series via ``yf.Ticker(symbol).dividends``."""

        def _fetch() -> pd.Series:
            tkr = self.ticker(symbol)
            divs = tkr.dividends
            if isinstance(divs, pd.Series):
                return divs.copy()
            return pd.Series(dtype="float64", name="Dividends")

        return self._run_with_retry(f"dividends({symbol})", _fetch)

    def get_declared_next_dividend(self, symbol: str) -> tuple[date | None, float | None]:
        """Inspect Yahoo calendar/info for an officially declared upcoming ex-dividend date."""
        ex_date: date | None = None
        amount: float | None = None

        try:
            tkr = self.ticker(symbol)
            calendar = getattr(tkr, "calendar", None)
            if isinstance(calendar, dict):
                ex_date = _coerce_date(calendar.get("Ex-Dividend Date"))
            elif isinstance(calendar, pd.DataFrame) and not calendar.empty:
                if "Ex-Dividend Date" in calendar.index:
                    ex_date = _coerce_date(calendar.loc["Ex-Dividend Date"].iloc[0])
        except Exception as exc:  # noqa: BLE001
            logger.debug("calendar lookup skipped for %s: %s", symbol, exc)

        try:
            tkr = self.ticker(symbol)
            info = getattr(tkr, "info", None)
            if isinstance(info, dict):
                if ex_date is None:
                    ex_date = _coerce_date(info.get("exDividendDate"))
                raw_val = info.get("lastDividendValue")
                if _is_valid_price(raw_val):
                    amount = float(raw_val)
        except Exception as exc:  # noqa: BLE001
            logger.debug("info lookup skipped for %s: %s", symbol, exc)

        return ex_date, amount

    def get_spot_price(self, symbol: str) -> tuple[float, datetime | None]:
        """Return latest spot price and observation timestamp (if available)."""

        def _fetch() -> tuple[float, datetime | None]:
            tkr = self.ticker(symbol)
            try:
                fast_info = getattr(tkr, "fast_info", None)
                if fast_info is not None:
                    for key in ("lastPrice", "regularMarketPrice", "previousClose"):
                        val = (
                            fast_info.get(key)
                            if hasattr(fast_info, "get")
                            else getattr(fast_info, key, None)
                        )
                        if _is_valid_price(val):
                            return float(val), datetime.now(UTC)
            except Exception as exc:  # noqa: BLE001
                logger.debug("fast_info failed for %s: %s", symbol, exc)

            hist = tkr.history(period="5d", interval="1d", auto_adjust=False, actions=False)
            if isinstance(hist, pd.DataFrame) and not hist.empty and "Close" in hist.columns:
                closes = hist["Close"].dropna()
                if not closes.empty and _is_valid_price(closes.iloc[-1]):
                    ts = closes.index[-1]
                    obs_dt: datetime | None = None
                    if isinstance(ts, pd.Timestamp):
                        obs_dt = (
                            ts.tz_convert(UTC).to_pydatetime()
                            if ts.tzinfo is not None
                            else ts.tz_localize(UTC).to_pydatetime()
                        )
                    return float(closes.iloc[-1]), obs_dt

            raise ValueError(f"Could not determine a valid spot price for {symbol}")

        return self._run_with_retry(f"spot({symbol})", _fetch)

    def get_option_expiries(self, symbol: str) -> tuple[str, ...]:
        """Return available option expiration dates (YYYY-MM-DD strings)."""

        def _fetch() -> tuple[str, ...]:
            tkr = self.ticker(symbol)
            expiries = getattr(tkr, "options", ())
            return tuple(str(e) for e in expiries)

        return self._run_with_retry(f"options({symbol})", _fetch)

    def get_option_chain(self, symbol: str, expiry: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fetch raw (calls, puts) DataFrames for a single expiry."""

        def _fetch() -> tuple[pd.DataFrame, pd.DataFrame]:
            tkr = self.ticker(symbol)
            chain = tkr.option_chain(expiry)
            calls = chain.calls.copy() if isinstance(chain.calls, pd.DataFrame) else pd.DataFrame()
            puts = chain.puts.copy() if isinstance(chain.puts, pd.DataFrame) else pd.DataFrame()
            return calls, puts

        return self._run_with_retry(f"option_chain({symbol}, {expiry})", _fetch)
