"""Discrete dividend collector and quarterly ex-dividend schedule projector."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import date, timedelta

import pandas as pd

from pricer.collectors.tickers import DIVIDEND_TICKERS, TickerSpec, get_ticker_spec
from pricer.collectors.yfinance_client import YFinanceClient

logger = logging.getLogger(__name__)

DIVIDEND_COLUMNS: tuple[str, ...] = (
    "ex_date",
    "symbol",
    "amount",
    "status",
)


def _roll_to_weekday(d: date) -> date:
    """Roll Saturday/Sunday projected ex-dates forward to Monday."""
    weekday = d.weekday()
    if weekday == 5:
        return d + timedelta(days=2)
    if weekday == 6:
        return d + timedelta(days=1)
    return d


def normalize_dividend_history(raw_dividends: pd.Series, symbol: str) -> pd.DataFrame:
    """Convert ``yf.Ticker(symbol).dividends`` into a clean historical dividend table."""
    if raw_dividends is None or raw_dividends.empty:
        return pd.DataFrame(columns=list(DIVIDEND_COLUMNS))

    dt_idx = pd.DatetimeIndex(raw_dividends.index)
    if dt_idx.tz is not None:
        dt_idx = dt_idx.tz_localize(None)

    amounts = pd.to_numeric(raw_dividends.to_numpy(), errors="coerce")
    df = pd.DataFrame(
        {
            "ex_date": dt_idx.normalize().to_numpy(),
            "symbol": symbol,
            "amount": amounts.astype("float64"),
            "status": "historical",
        }
    )
    df = df.dropna(subset=["ex_date", "amount"])
    df = df[df["amount"] > 0.0]
    df = (
        df.sort_values("ex_date")
        .drop_duplicates(subset=["ex_date"], keep="last")
        .reset_index(drop=True)
    )
    return df[list(DIVIDEND_COLUMNS)]


def project_quarterly_dividends(
    history_df: pd.DataFrame,
    symbol: str,
    *,
    as_of: date | None = None,
    horizon_years: float = 2.0,
    declared_ex_date: date | None = None,
    declared_amount: float | None = None,
    cadence_months: int = 3,
) -> pd.DataFrame:
    """Combine historical dividends with an optional declared dividend and quarterly projections.

    Per project assumptions, only the next dividend is ever officially declared; all
    subsequent dividends are projected at the latest declared/paid cash amount on a
    quarterly cadence.
    """
    ref_date = as_of or date.today()
    horizon_end = ref_date + timedelta(days=int(round(horizon_years * 365.25)))

    rows: list[dict[str, object]] = []
    if not history_df.empty:
        hist = history_df.sort_values("ex_date").reset_index(drop=True)
        rows.extend(hist[list(DIVIDEND_COLUMNS)].to_dict(orient="records"))
        last_hist_date = pd.Timestamp(hist["ex_date"].iloc[-1]).date()
        last_amount = float(hist["amount"].iloc[-1])
    else:
        last_hist_date = None
        last_amount = None

    anchor_date = last_hist_date
    anchor_amount = declared_amount if (declared_amount and declared_amount > 0.0) else last_amount

    # Include officially declared upcoming ex-date when strictly after historical records.
    if declared_ex_date is not None and anchor_amount is not None:
        if last_hist_date is None or declared_ex_date > last_hist_date:
            rows.append(
                {
                    "ex_date": pd.Timestamp(declared_ex_date),
                    "symbol": symbol,
                    "amount": float(anchor_amount),
                    "status": "declared",
                }
            )
            anchor_date = declared_ex_date

    if anchor_date is not None and anchor_amount is not None and anchor_amount > 0.0:
        step = 1
        while True:
            raw_next = (
                pd.Timestamp(anchor_date) + pd.DateOffset(months=cadence_months * step)
            ).date()
            next_ex_date = _roll_to_weekday(raw_next)
            step += 1
            if next_ex_date <= ref_date and (
                last_hist_date is None or next_ex_date <= last_hist_date
            ):
                continue
            if next_ex_date > horizon_end:
                break
            rows.append(
                {
                    "ex_date": pd.Timestamp(next_ex_date),
                    "symbol": symbol,
                    "amount": float(anchor_amount),
                    "status": "projected",
                }
            )

    if not rows:
        return pd.DataFrame(columns=list(DIVIDEND_COLUMNS))

    schedule = pd.DataFrame(rows)
    schedule["ex_date"] = pd.to_datetime(schedule["ex_date"]).dt.normalize()
    schedule["amount"] = schedule["amount"].astype("float64")
    schedule = (
        schedule.sort_values("ex_date")
        .drop_duplicates(subset=["ex_date"], keep="first")
        .reset_index(drop=True)
    )
    return schedule[list(DIVIDEND_COLUMNS)]


def dividends_between(
    schedule_df: pd.DataFrame,
    valuation_date: date,
    expiry_date: date,
) -> list[tuple[float, float]]:
    """Extract ``(time_to_ex_years, cash_amount)`` pairs strictly after valuation up to expiry.

    Ready to pass directly into a discrete-dividend binomial tree.
    """
    if schedule_df.empty or expiry_date <= valuation_date:
        return []

    start_ts = pd.Timestamp(valuation_date)
    end_ts = pd.Timestamp(expiry_date)
    mask = (schedule_df["ex_date"] > start_ts) & (schedule_df["ex_date"] <= end_ts)
    subset = schedule_df.loc[mask].sort_values("ex_date")

    result: list[tuple[float, float]] = []
    for _, row in subset.iterrows():
        days = (pd.Timestamp(row["ex_date"]).date() - valuation_date).days
        result.append((days / 365.0, float(row["amount"])))
    return result


class DividendCollector:
    """Collects dividend histories via yfinance and projects future quarterly ex-dates."""

    def __init__(self, client: YFinanceClient | None = None) -> None:
        self.client = client or YFinanceClient()

    def collect_symbol(
        self,
        symbol: str,
        *,
        as_of: date | None = None,
        horizon_years: float = 2.0,
        check_declared_calendar: bool | None = None,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fetch dividend history and build projected quarterly schedule for ``symbol``.

        Returns:
            ``(history_df, schedule_df)``
        """
        raw = self.client.get_dividends(symbol)
        history_df = normalize_dividend_history(raw, symbol)

        if check_declared_calendar is None:
            try:
                spec = get_ticker_spec(symbol)
                check_declared_calendar = spec.asset_class.value == "equity"
            except KeyError:
                check_declared_calendar = True

        if check_declared_calendar:
            declared_ex_date, declared_amount = self.client.get_declared_next_dividend(symbol)
        else:
            declared_ex_date, declared_amount = None, None

        schedule_df = project_quarterly_dividends(
            history_df,
            symbol,
            as_of=as_of,
            horizon_years=horizon_years,
            declared_ex_date=declared_ex_date,
            declared_amount=declared_amount,
        )
        return history_df, schedule_df

    def collect_all(
        self,
        tickers: Iterable[TickerSpec | str] = DIVIDEND_TICKERS,
        *,
        as_of: date | None = None,
        horizon_years: float = 2.0,
    ) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
        """Collect dividend history and schedule for all requested dividend-paying tickers."""
        results: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
        for item in tickers:
            spec = item if isinstance(item, TickerSpec) else get_ticker_spec(item)
            logger.info("Collecting dividends for %s (%s)", spec.symbol, spec.name)
            results[spec.symbol] = self.collect_symbol(
                spec.symbol,
                as_of=as_of,
                horizon_years=horizon_years,
            )
        return results
