"""Snapshot and market-history loader plus configurable option-chain cleaner."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from pricer.collectors.mitigations import audit_option_chain_hygiene
from pricer.collectors.schemas import ChainFilterConfig, TickerSnapshotMeta
from pricer.collectors.storage import MarketDataStore

logger = logging.getLogger(__name__)


def list_snapshot_dates(data_dir: Path | str = "data") -> list[str]:
    """Return sorted snapshot dates available under ``data/snapshots/``."""
    return MarketDataStore(data_dir).list_option_snapshot_dates()


def load_snapshot(
    ticker: str,
    snapshot_date: str | None = None,
    *,
    data_dir: Path | str = "data",
) -> tuple[pd.DataFrame, TickerSnapshotMeta]:
    """Load ``<ticker>_chain.parquet`` and ``<ticker>_meta.json`` for a date (default: latest)."""
    store = MarketDataStore(data_dir)
    target_date = snapshot_date
    if target_date is None:
        dates = store.list_option_snapshot_dates()
        if not dates:
            raise FileNotFoundError(f"No snapshots found under {store.snapshots_dir}")
        target_date = dates[-1]
    chain = store.load_option_chain(ticker, target_date)
    meta = store.load_snapshot_meta(ticker, target_date)
    return chain, meta


def load_all_snapshots(
    ticker: str,
    *,
    data_dir: Path | str = "data",
) -> dict[str, tuple[pd.DataFrame, TickerSnapshotMeta]]:
    """Load all daily snapshots available for ``ticker`` keyed by ISO date string."""
    store = MarketDataStore(data_dir)
    result: dict[str, tuple[pd.DataFrame, TickerSnapshotMeta]] = {}
    for dt in store.list_option_snapshot_dates():
        if store.snapshot_chain_path(ticker, dt).exists():
            result[dt] = (store.load_option_chain(ticker, dt), store.load_snapshot_meta(ticker, dt))
    return result


def load_price_history(ticker: str, *, data_dir: Path | str = "data") -> pd.DataFrame:
    """Load historical daily OHLCV Parquet for ``ticker``."""
    return MarketDataStore(data_dir).load_price_history(ticker)


def load_rates(*, data_dir: Path | str = "data") -> pd.DataFrame:
    """Load risk-free rate history (^IRX / FRED DGS3MO)."""
    return MarketDataStore(data_dir).load_rates()


def load_dividend_schedule(ticker: str, *, data_dir: Path | str = "data") -> pd.DataFrame | None:
    """Load projected dividend schedule for ``ticker`` if present, else ``None``."""
    store = MarketDataStore(data_dir)
    path = store.dividend_schedule_path(ticker)
    if not path.exists():
        return None
    return pd.read_parquet(path)


def clean_option_chain(
    chain_df: pd.DataFrame,
    *,
    filters: ChainFilterConfig | None = None,
    dividends: Sequence[tuple[float, float]] | None = None,
) -> pd.DataFrame:
    """Apply DTE, moneyness, liquidity, and no-arbitrage hygiene filters to an option chain."""
    if chain_df.empty:
        return chain_df.copy()

    cfg = filters or ChainFilterConfig()
    df = chain_df.copy()

    # Re-run hygiene audit if hygiene columns are missing or dividends were provided.
    if "quote_tier" not in df.columns or dividends is not None:
        df = audit_option_chain_hygiene(
            df,
            dividends=dividends,
            max_rel_spread_fresh=cfg.max_rel_spread_fresh,
            max_rel_spread_nbbo=cfg.max_rel_spread_nbbo,
            min_tick_tolerance=cfg.min_tick_tolerance,
        )

    mask = (
        (df["days_to_expiry"] >= cfg.min_dte_days)
        & (df["days_to_expiry"] <= cfg.max_dte_days)
        & (df["moneyness"] >= cfg.min_moneyness)
        & (df["moneyness"] <= cfg.max_moneyness)
        & (df["bid"] >= cfg.min_bid)
        & (df["ask"] > df["bid"])
        & (df["mid"] > 0.0)
    )

    if cfg.min_open_interest > 0:
        mask = mask & ((df["open_interest"] >= cfg.min_open_interest) | (df["volume"] > 0))

    if cfg.quote_filter_mode == "traded_today":
        mask = mask & (df["quote_tier"] == "tier_1_fresh")
    elif cfg.quote_filter_mode == "arbitrage_clean":
        mask = mask & df["quote_tier"].isin(["tier_1_fresh", "tier_2_live_nbbo"])

    return df.loc[mask].sort_values(["expiry", "type", "strike"]).reset_index(drop=True)


def _select_monthly_expiries(expiries: Sequence[str], max_expiries: int = 5) -> set[str]:
    """Pick 3-5 standard monthly expiries (3rd Friday, else closest mid-month) for ^SPX."""
    parsed = sorted({pd.Timestamp(e) for e in expiries})
    monthly = [d for d in parsed if d.weekday() == 4 and 15 <= d.day <= 21]
    if len(monthly) >= 3:
        return {d.strftime("%Y-%m-%d") for d in monthly[:max_expiries]}
    # Fallback: take first expiry in each distinct calendar month
    chosen: list[pd.Timestamp] = []
    seen_ym: set[tuple[int, int]] = set()
    for d in parsed:
        ym = (d.year, d.month)
        if ym not in seen_ym:
            seen_ym.add(ym)
            chosen.append(d)
        if len(chosen) >= max_expiries:
            break
    return {d.strftime("%Y-%m-%d") for d in chosen}


def clean_option_chain_with_log(
    chain_df: pd.DataFrame,
    *,
    ticker: str = "",
    snapshot_date: str = "",
    min_dte_days: int = 7,
    max_rel_spread: float = 0.50,
    far_strike_rel_spread: float = 0.80,
    far_strike_band: float = 0.15,
    require_traded_today: bool = True,
    keep_otm_band: bool = True,
    otm_forward_band: float = 0.05,
    spx_max_monthly_expiries: int = 5,
    spx_moneyness_bounds: tuple[float, float] = (0.70, 1.30),
    dividends: Sequence[tuple[float, float]] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Day 5 chain cleaner that logs exact quote counts removed by every filter stage.

    Stages applied sequentially:
      1. Zero/inverted bid-ask (bid <= 0, ask <= bid, mid <= 0)
      2. Wide relative spread (> 50% of mid; loosened to 80% for UNG/LNG far strikes)
      3. Stale quotes not traded on the snapshot day (when ``require_traded_today=True``)
      4. Short expiries (< 7 DTE)
      5. ^SPX scope (3-5 monthly expiries & strikes in 0.7-1.3 x spot)
      6. OTM + +-5% forward band (calls K >= (1-band)*F, puts K <= (1+band)*F)
      7. No-arbitrage Merton bounds check (prevents uninvertible quotes)
    """
    log: dict[str, int] = {"raw_count": int(len(chain_df))}
    if chain_df.empty:
        log["final_count"] = 0
        return chain_df.copy(), log

    df = chain_df.copy()
    df["mid"] = 0.5 * (df["bid"] + df["ask"])
    sym = ticker.upper().lstrip("^")

    def _apply(stage: str, keep_mask: pd.Series) -> None:
        nonlocal df
        before = len(df)
        df = df.loc[keep_mask].copy()
        removed = before - len(df)
        log[f"removed_{stage}"] = int(removed)

    # 1. Zero bid / inverted ask / invalid mid
    _apply(
        "zero_or_inverted_quote",
        (df["bid"] > 0.0) & (df["ask"] > df["bid"]) & (df["mid"] > 0.0),
    )

    # 2. Relative bid-ask spread filter (loosen to 80% on LNG/UNG far strikes)
    rel_spread = (df["ask"] - df["bid"]) / df["mid"]
    if sym in {"LNG", "UNG"} and "moneyness" in df.columns:
        is_far = (df["moneyness"] - 1.0).abs() > far_strike_band
        spread_cap = np.where(is_far, far_strike_rel_spread, max_rel_spread)
    else:
        spread_cap = max_rel_spread
    _apply("wide_spread", rel_spread <= spread_cap)

    # 3. Traded on snapshot day (fallback to latest available trade day if market was closed)
    if require_traded_today and "traded_today" in df.columns:
        if bool(df["traded_today"].any()):
            _apply("not_traded_today", df["traded_today"].astype(bool))
        else:
            # Snapshot captured on a weekend/holiday: keep the latest trading session's quotes
            ts = pd.to_datetime(df["last_trade_time"], utc=True, errors="coerce")
            latest_day = ts.dt.date.max()
            _apply("not_traded_today", ts.dt.date == latest_day)
    else:
        log["removed_not_traded_today"] = 0

    # 4. Expiries under min_dte_days (default 7 days)
    if "days_to_expiry" in df.columns:
        _apply("short_dte", df["days_to_expiry"] >= min_dte_days)
    else:
        log["removed_short_dte"] = 0

    # 5. ^SPX monthly subset + 0.7-1.3x spot moneyness window
    if sym == "SPX" and not df.empty:
        keep_exps = _select_monthly_expiries(
            df["expiry"].astype(str).unique().tolist(), max_expiries=spx_max_monthly_expiries
        )
        m_lo, m_hi = spx_moneyness_bounds
        _apply(
            "spx_scope",
            df["expiry"].astype(str).isin(keep_exps)
            & (df["moneyness"] >= m_lo)
            & (df["moneyness"] <= m_hi),
        )
    else:
        log["removed_spx_scope"] = 0

    # 6. Keep OTM options plus +-5% band around the forward
    if keep_otm_band and not df.empty:
        if "implied_forward" in df.columns:
            fwd = df["implied_forward"]
        else:
            r = df["risk_free_rate_continuous"].fillna(0.0)
            fwd = df["underlying_price"] * np.exp(r * df["time_to_expiry_years"])
        is_call = df["type"].astype(str).str.lower() == "call"
        keep_otm = (is_call & (df["strike"] >= (1.0 - otm_forward_band) * fwd)) | (
            (~is_call) & (df["strike"] <= (1.0 + otm_forward_band) * fwd)
        )
        _apply("itm_outside_forward_band", keep_otm)
    else:
        log["removed_itm_outside_forward_band"] = 0

    # 7. Merton no-arbitrage lower/upper bounds
    if not df.empty:
        df = audit_option_chain_hygiene(
            df,
            dividends=dividends,
            max_rel_spread_fresh=max(max_rel_spread, far_strike_rel_spread),
            max_rel_spread_nbbo=max(max_rel_spread, far_strike_rel_spread),
        )
        _apply("merton_bounds", df["bounds_ok"].astype(bool))
    else:
        log["removed_merton_bounds"] = 0

    log["final_count"] = int(len(df))
    logger.info(
        "Chain cleaning [%s %s]: raw=%d -> final=%d (%s)",
        ticker or "UNKNOWN",
        snapshot_date or "latest",
        log["raw_count"],
        log["final_count"],
        ", ".join(f"{k}={v}" for k, v in log.items() if k.startswith("removed_")),
    )
    return df.sort_values(["expiry", "type", "strike"]).reset_index(drop=True), log
