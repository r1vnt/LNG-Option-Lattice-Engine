"""American and European option chain snapshot collector with same-day trade filtering."""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from pricer.collectors.mitigations import audit_option_chain_hygiene
from pricer.collectors.tickers import OPTION_TICKERS, OptionStyle, TickerSpec, get_ticker_spec
from pricer.collectors.yfinance_client import YFinanceClient

logger = logging.getLogger(__name__)

EASTERN_TZ = ZoneInfo("America/New_York")

OPTION_CHAIN_COLUMNS: tuple[str, ...] = (
    "contract_symbol",
    "expiry",
    "type",
    "strike",
    "bid",
    "ask",
    "last_price",
    "last_trade_time",
    "volume",
    "open_interest",
    "implied_volatility",
    "mid",
    "bid_ask_spread",
    "change",
    "percent_change",
    "in_the_money",
    "moneyness",
    "log_moneyness",
    "traded_today",
    "is_liquid",
    "days_to_expiry",
    "time_to_expiry_years",
    "symbol",
    "option_style",
    "underlying_price",
    "risk_free_rate_decimal",
    "risk_free_rate_continuous",
    "snapshot_date",
    "snapshot_ts_utc",
    "contract_size",
    "currency",
    "rel_spread",
    "bounds_ok",
    "monotonic_ok",
    "parity_ok",
    "parity_implied_forward",
    "bs_iv",
    "yahoo_iv_suspect",
    "quote_tier",
    "calibration_weight",
)


@dataclass(slots=True)
class OptionChainCapture:
    """Result of capturing a single ticker's option chain snapshot."""

    symbol: str
    option_style: OptionStyle
    spot_price: float
    spot_before: float
    spot_after: float
    spot_drift_bps: float
    snapshot_ts_utc: datetime
    snapshot_date: date
    expiries: list[str]
    chain: pd.DataFrame
    total_contracts_raw: int
    stale_contracts_dropped: int
    filter_traded_today: bool
    quote_filter_mode: str
    tier_1_fresh: int = 0
    tier_2_live_nbbo: int = 0
    tier_3_stale_or_invalid: int = 0
    yahoo_iv_suspect_count: int = 0


def filter_same_day_quotes(
    df: pd.DataFrame,
    snapshot_date: date,
) -> tuple[pd.DataFrame, int]:
    """Keep only option contracts whose ``last_trade_time`` occurred on ``snapshot_date`` (US/ET).

    Yahoo option quotes can become stale outside US market hours; filtering to contracts
    traded on the capture date removes unrefreshed quotes.
    """
    if df.empty:
        return df.copy(), 0

    mask = df["traded_today"].fillna(False).astype(bool)
    kept = df.loc[mask].reset_index(drop=True)
    dropped = int(len(df) - len(kept))
    return kept, dropped


def _normalize_side(
    raw_df: pd.DataFrame,
    *,
    symbol: str,
    option_style: OptionStyle,
    option_type: str,
    expiry: str,
    underlying_price: float,
    snapshot_ts_utc: datetime,
    snapshot_date: date,
    risk_free_rate_decimal: float | None,
    risk_free_rate_continuous: float | None,
) -> pd.DataFrame:
    """Normalize a yfinance calls or puts DataFrame into the canonical snapshot schema."""
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=list(OPTION_CHAIN_COLUMNS))

    df = raw_df.copy()
    expiry_date = date.fromisoformat(expiry)
    days_to_expiry = (expiry_date - snapshot_date).days
    tte_years = max(days_to_expiry, 0) / 365.0

    def _num(col: str, default: float = np.nan) -> pd.Series:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce").astype("float64")
        return pd.Series(default, index=df.index, dtype="float64")

    def _str(col: str, default: str = "") -> pd.Series:
        if col in df.columns:
            return df[col].fillna(default).astype(str)
        return pd.Series(default, index=df.index, dtype="str")

    strike = _num("strike")
    last_price = _num("lastPrice")
    bid = _num("bid")
    ask = _num("ask")
    volume = _num("volume", default=0.0).fillna(0.0)
    open_interest = _num("openInterest", default=0.0).fillna(0.0)
    iv = _num("impliedVolatility")

    both_quoted = (bid > 0.0) & (ask > 0.0) & (ask >= bid)
    mid = np.where(
        both_quoted,
        0.5 * (bid + ask),
        np.where(last_price > 0.0, last_price, np.nan),
    )
    spread = np.where(both_quoted, ask - bid, np.nan)

    moneyness = strike / underlying_price if underlying_price > 0.0 else np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        log_moneyness = np.log(moneyness)

    is_liquid = both_quoted & ((open_interest > 0.0) | (volume > 0.0))

    if "inTheMoney" in df.columns:
        itm = df["inTheMoney"].fillna(False).astype(bool)
    else:
        itm = (strike < underlying_price) if option_type == "call" else (strike > underlying_price)

    if "lastTradeDate" in df.columns:
        last_trade = pd.to_datetime(df["lastTradeDate"], utc=True, errors="coerce")
        last_trade_et_date = last_trade.dt.tz_convert(EASTERN_TZ).dt.date
        traded_today = (last_trade_et_date == snapshot_date).fillna(False).astype(bool)
    else:
        last_trade = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns, UTC]")
        traded_today = pd.Series(False, index=df.index, dtype="bool")

    out = pd.DataFrame(
        {
            "contract_symbol": _str("contractSymbol"),
            "expiry": expiry,
            "type": option_type,
            "strike": strike,
            "bid": bid,
            "ask": ask,
            "last_price": last_price,
            "last_trade_time": last_trade,
            "volume": volume,
            "open_interest": open_interest,
            "implied_volatility": iv,
            "mid": pd.Series(mid, index=df.index, dtype="float64"),
            "bid_ask_spread": pd.Series(spread, index=df.index, dtype="float64"),
            "change": _num("change"),
            "percent_change": _num("percentChange"),
            "in_the_money": itm,
            "moneyness": moneyness,
            "log_moneyness": log_moneyness,
            "traded_today": traded_today,
            "is_liquid": is_liquid,
            "days_to_expiry": int(days_to_expiry),
            "time_to_expiry_years": float(tte_years),
            "symbol": symbol,
            "option_style": option_style.value,
            "underlying_price": float(underlying_price),
            "risk_free_rate_decimal": (
                float(risk_free_rate_decimal) if risk_free_rate_decimal is not None else np.nan
            ),
            "risk_free_rate_continuous": (
                float(risk_free_rate_continuous)
                if risk_free_rate_continuous is not None
                else np.nan
            ),
            "snapshot_date": snapshot_date.isoformat(),
            "snapshot_ts_utc": pd.Timestamp(snapshot_ts_utc),
            "contract_size": _str("contractSize", default="REGULAR"),
            "currency": _str("currency", default="USD"),
        }
    )
    out = out.dropna(subset=["strike"]).reset_index(drop=True)
    return out


class OptionChainCollector:
    """Captures full option chain snapshots across all listed expiries for optionable tickers."""

    def __init__(
        self,
        client: YFinanceClient | None = None,
        request_pause_seconds: float = 0.15,
    ) -> None:
        self.client = client or YFinanceClient()
        self.request_pause_seconds = max(0.0, request_pause_seconds)

    def capture_symbol(
        self,
        ticker: TickerSpec | str,
        *,
        max_expiries: int | None = None,
        snapshot_ts_utc: datetime | None = None,
        risk_free_rate_decimal: float | None = None,
        risk_free_rate_continuous: float | None = None,
        filter_traded_today: bool = True,
        quote_filter_mode: str | None = None,
        dividends: Sequence[tuple[float, float]] | None = None,
    ) -> OptionChainCapture:
        """Capture calls and puts across expiries with spot-drift bracketing and arbitrage audit."""
        spec = ticker if isinstance(ticker, TickerSpec) else get_ticker_spec(ticker)
        if not spec.has_options:
            raise ValueError(
                f"Ticker {spec.symbol} has option_style={spec.option_style.value}; "
                "no yfinance option chain is expected."
            )

        effective_mode = quote_filter_mode or ("traded_today" if filter_traded_today else "none")
        ts_utc = snapshot_ts_utc or datetime.now(UTC)
        snap_date = ts_utc.astimezone(EASTERN_TZ).date()

        spot_before, _ = self.client.get_spot_price(spec.symbol)
        expiries = self.client.get_option_expiries(spec.symbol)
        if max_expiries is not None:
            expiries = expiries[:max_expiries]

        if not expiries:
            logger.warning("No option expiries returned for %s", spec.symbol)
            return OptionChainCapture(
                symbol=spec.symbol,
                option_style=spec.option_style,
                spot_price=spot_before,
                spot_before=spot_before,
                spot_after=spot_before,
                spot_drift_bps=0.0,
                snapshot_ts_utc=ts_utc,
                snapshot_date=snap_date,
                expiries=[],
                chain=pd.DataFrame(columns=list(OPTION_CHAIN_COLUMNS)),
                total_contracts_raw=0,
                stale_contracts_dropped=0,
                filter_traded_today=(effective_mode == "traded_today"),
                quote_filter_mode=effective_mode,
            )

        frames: list[pd.DataFrame] = []
        captured_expiries: list[str] = []
        for idx, expiry in enumerate(expiries):
            try:
                calls_raw, puts_raw = self.client.get_option_chain(spec.symbol, expiry)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Skipping expiry %s for %s due to fetch error: %s",
                    expiry,
                    spec.symbol,
                    exc,
                )
                continue

            captured_expiries.append(expiry)
            calls_df = _normalize_side(
                calls_raw,
                symbol=spec.symbol,
                option_style=spec.option_style,
                option_type="call",
                expiry=expiry,
                underlying_price=spot_before,
                snapshot_ts_utc=ts_utc,
                snapshot_date=snap_date,
                risk_free_rate_decimal=risk_free_rate_decimal,
                risk_free_rate_continuous=risk_free_rate_continuous,
            )
            puts_df = _normalize_side(
                puts_raw,
                symbol=spec.symbol,
                option_style=spec.option_style,
                option_type="put",
                expiry=expiry,
                underlying_price=spot_before,
                snapshot_ts_utc=ts_utc,
                snapshot_date=snap_date,
                risk_free_rate_decimal=risk_free_rate_decimal,
                risk_free_rate_continuous=risk_free_rate_continuous,
            )
            if not calls_df.empty:
                frames.append(calls_df)
            if not puts_df.empty:
                frames.append(puts_df)

            if self.request_pause_seconds > 0 and idx + 1 < len(expiries):
                time.sleep(self.request_pause_seconds)

        # Bracket spot price after chain capture to detect underlying drift during scrape.
        try:
            spot_after, _ = self.client.get_spot_price(spec.symbol)
        except Exception:  # noqa: BLE001
            spot_after = spot_before

        spot_mid = 0.5 * (spot_before + spot_after)
        spot_drift_bps = (
            1e4 * abs(spot_after - spot_before) / spot_before if spot_before > 0.0 else 0.0
        )

        if not frames:
            return OptionChainCapture(
                symbol=spec.symbol,
                option_style=spec.option_style,
                spot_price=spot_mid,
                spot_before=spot_before,
                spot_after=spot_after,
                spot_drift_bps=spot_drift_bps,
                snapshot_ts_utc=ts_utc,
                snapshot_date=snap_date,
                expiries=captured_expiries,
                chain=pd.DataFrame(columns=list(OPTION_CHAIN_COLUMNS)),
                total_contracts_raw=0,
                stale_contracts_dropped=0,
                filter_traded_today=(effective_mode == "traded_today"),
                quote_filter_mode=effective_mode,
            )

        combined = pd.concat(frames, ignore_index=True)
        combined["underlying_price"] = float(spot_mid)
        combined["moneyness"] = combined["strike"] / float(spot_mid)
        with np.errstate(divide="ignore", invalid="ignore"):
            combined["log_moneyness"] = np.log(combined["moneyness"])

        combined = combined.sort_values(["expiry", "type", "strike"]).reset_index(drop=True)
        combined = audit_option_chain_hygiene(combined, dividends=dividends)
        total_raw = len(combined)

        tier_1_count = int((combined["quote_tier"] == "tier_1_fresh").sum())
        tier_2_count = int((combined["quote_tier"] == "tier_2_live_nbbo").sum())
        tier_3_count = int((combined["quote_tier"] == "tier_3_stale_or_invalid").sum())
        iv_suspect_count = int(combined["yahoo_iv_suspect"].sum())

        if effective_mode == "traded_today":
            combined, stale_dropped = filter_same_day_quotes(combined, snap_date)
        elif effective_mode == "arbitrage_clean":
            keep_mask = combined["quote_tier"].isin(["tier_1_fresh", "tier_2_live_nbbo"])
            stale_dropped = int((~keep_mask).sum())
            combined = combined.loc[keep_mask].reset_index(drop=True)
        else:
            stale_dropped = 0

        return OptionChainCapture(
            symbol=spec.symbol,
            option_style=spec.option_style,
            spot_price=spot_mid,
            spot_before=spot_before,
            spot_after=spot_after,
            spot_drift_bps=spot_drift_bps,
            snapshot_ts_utc=ts_utc,
            snapshot_date=snap_date,
            expiries=captured_expiries,
            chain=combined[list(OPTION_CHAIN_COLUMNS)],
            total_contracts_raw=total_raw,
            stale_contracts_dropped=stale_dropped,
            filter_traded_today=(effective_mode == "traded_today"),
            quote_filter_mode=effective_mode,
            tier_1_fresh=tier_1_count,
            tier_2_live_nbbo=tier_2_count,
            tier_3_stale_or_invalid=tier_3_count,
            yahoo_iv_suspect_count=iv_suspect_count,
        )

    def collect_symbol(
        self,
        ticker: TickerSpec | str,
        *,
        max_expiries: int | None = None,
        snapshot_ts_utc: datetime | None = None,
        risk_free_rate_decimal: float | None = None,
        risk_free_rate_continuous: float | None = None,
        filter_traded_today: bool = True,
    ) -> pd.DataFrame:
        """Capture all calls and puts across expiries for a single optionable ticker."""
        capture = self.capture_symbol(
            ticker,
            max_expiries=max_expiries,
            snapshot_ts_utc=snapshot_ts_utc,
            risk_free_rate_decimal=risk_free_rate_decimal,
            risk_free_rate_continuous=risk_free_rate_continuous,
            filter_traded_today=filter_traded_today,
        )
        return capture.chain

    def collect_all(
        self,
        tickers: Iterable[TickerSpec | str] = OPTION_TICKERS,
        *,
        max_expiries: int | None = None,
        snapshot_ts_utc: datetime | None = None,
        risk_free_rate_decimal: float | None = None,
        risk_free_rate_continuous: float | None = None,
        filter_traded_today: bool = True,
    ) -> dict[str, OptionChainCapture]:
        """Capture option chain snapshots for all requested optionable tickers."""
        ts_utc = snapshot_ts_utc or datetime.now(UTC)
        results: dict[str, OptionChainCapture] = {}
        for item in tickers:
            spec = item if isinstance(item, TickerSpec) else get_ticker_spec(item)
            logger.info("Capturing option chains for %s (%s)", spec.symbol, spec.option_style.value)
            results[spec.symbol] = self.capture_symbol(
                spec,
                max_expiries=max_expiries,
                snapshot_ts_utc=ts_utc,
                risk_free_rate_decimal=risk_free_rate_decimal,
                risk_free_rate_continuous=risk_free_rate_continuous,
                filter_traded_today=filter_traded_today,
            )
        return results
