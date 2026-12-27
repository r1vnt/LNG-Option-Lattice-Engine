"""Snapshot and market-history loader plus configurable option-chain cleaner."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from pricer.collectors.mitigations import audit_option_chain_hygiene
from pricer.collectors.schemas import ChainFilterConfig, TickerSnapshotMeta
from pricer.collectors.storage import MarketDataStore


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
