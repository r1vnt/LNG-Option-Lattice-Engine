"""Typed schemas, model config loader (config/model.yaml), and snapshot manifests."""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from pricer.collectors.tickers import DEFAULT_HH_MULTIPLIER, MWH_TO_MMBTU


class TreeConfig(BaseModel):
    """Binomial lattice engine settings from ``config/model.yaml``."""

    method: Literal["crr", "jr", "lr"] = Field(default="crr")
    steps: int = Field(default=200, ge=1)
    dtype: Literal["float64", "float32"] = Field(default="float64")
    device: Literal["auto", "cuda", "cpu"] = Field(default="auto")
    smooth_max_temperature: float = Field(default=1.0e-3, gt=0.0)


class ChainFilterConfig(BaseModel):
    """Option chain quote hygiene and liquidity filters from ``config/model.yaml``."""

    quote_filter_mode: Literal["traded_today", "arbitrage_clean", "none"] = Field(
        default="traded_today"
    )
    filter_traded_today: bool = Field(default=True)
    min_bid: float = Field(default=0.05, ge=0.0)
    max_rel_spread_fresh: float = Field(default=0.25, gt=0.0)
    max_rel_spread_nbbo: float = Field(default=0.20, gt=0.0)
    min_open_interest: int = Field(default=1, ge=0)
    min_dte_days: int = Field(default=3, ge=0)
    max_dte_days: int = Field(default=730, ge=1)
    min_moneyness: float = Field(default=0.50, gt=0.0)
    max_moneyness: float = Field(default=1.50, gt=0.0)
    min_tick_tolerance: float = Field(default=0.05, ge=0.0)


class SpreadConfig(BaseModel):
    """TTF-Henry Hub export spread and realised volatility settings."""

    mwh_to_mmbtu: float = Field(default=MWH_TO_MMBTU, gt=0.0)
    hh_multiplier: float = Field(default=DEFAULT_HH_MULTIPLIER, gt=0.0)
    brent_lng_slope: float = Field(default=0.125, gt=0.0)
    roll_return_threshold: float = Field(default=0.15, gt=0.0)
    realised_vol_window: int = Field(default=20, ge=2)


class CollectionConfig(BaseModel):
    """Configuration for a market data collection run."""

    data_dir: Path = Field(default=Path("data"), description="Root data directory.")
    history_period: str = Field(
        default="2y",
        description="yfinance history period when start/end dates are not supplied.",
    )
    start_date: date | None = Field(
        default=None, description="Optional inclusive start date for historical series."
    )
    end_date: date | None = Field(
        default=None, description="Optional exclusive end date for historical series."
    )
    hh_multiplier: float = Field(
        default=DEFAULT_HH_MULTIPLIER,
        gt=0.0,
        description=(
            "Henry Hub multiplier m in export spread proxy: "
            "Spread_t = TTF_USD_MMBtu - m * HH_t (default 1.15)."
        ),
    )
    roll_return_threshold: float = Field(
        default=0.15,
        gt=0.0,
        description=(
            "Absolute daily log-return threshold used to flag continuous futures roll jumps "
            "on NG=F and TTF=F before computing realised volatility."
        ),
    )
    filter_traded_today: bool = Field(
        default=True,
        description=(
            "Keep only option quotes with lastTradeDate on the snapshot US trading date "
            "to remove stale off-hours quotes."
        ),
    )
    quote_filter_mode: Literal["traded_today", "arbitrage_clean", "none"] | None = Field(
        default=None,
        description=(
            "Optional override for quote filtering: 'traded_today' keeps same-day trades, "
            "'arbitrage_clean' keeps tier_1_fresh + tier_2_live_nbbo passing no-arbitrage & "
            "parity checks, 'none' retains all raw quotes."
        ),
    )
    dividend_horizon_years: float = Field(
        default=2.0,
        gt=0.0,
        description="Years ahead to project quarterly discrete dividends.",
    )
    max_expiries: int | None = Field(
        default=None,
        ge=1,
        description="Optional cap on number of nearest expiries per ticker (None = all).",
    )
    request_pause_seconds: float = Field(
        default=0.15,
        ge=0.0,
        description="Polite pause between sequential Yahoo Finance option-chain calls.",
    )
    max_retries: int = Field(default=3, ge=1, description="Retry attempts per network request.")
    retry_backoff_seconds: float = Field(
        default=1.5, ge=0.0, description="Base exponential backoff delay between retries."
    )

    @classmethod
    def from_yaml(cls, path: Path | str) -> CollectionConfig:
        """Load collection settings from either flat YAML or structured ``config/model.yaml``."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        if any(k in raw for k in ("tree", "chain_filters", "spread", "collection")):
            model_cfg = ModelConfig.model_validate(raw)
            return model_cfg.to_collection_config()
        return cls.model_validate(raw)


class ModelConfig(BaseModel):
    """Top-level typed representation of ``config/model.yaml``."""

    tree: TreeConfig = Field(default_factory=TreeConfig)
    chain_filters: ChainFilterConfig = Field(default_factory=ChainFilterConfig)
    spread: SpreadConfig = Field(default_factory=SpreadConfig)
    collection: CollectionConfig = Field(default_factory=CollectionConfig)

    @classmethod
    def from_yaml(cls, path: Path | str) -> ModelConfig:
        """Load the full model configuration from ``config/model.yaml``."""
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.model_validate(raw)

    def to_collection_config(self) -> CollectionConfig:
        """Merge collection, spread, and chain filter sections into a ``CollectionConfig``."""
        return self.collection.model_copy(
            update={
                "hh_multiplier": self.spread.hh_multiplier,
                "roll_return_threshold": self.spread.roll_return_threshold,
                "filter_traded_today": self.chain_filters.filter_traded_today,
                "quote_filter_mode": self.chain_filters.quote_filter_mode,
            }
        )


class TickerSnapshotMeta(BaseModel):
    """Sidecar metadata written to ``data/snapshots/YYYY-MM-DD/<ticker>_meta.json``."""

    ticker: str
    file_stem: str
    option_style: str
    spot: float
    spot_before: float | None = None
    spot_after: float | None = None
    spot_drift_bps: float | None = None
    timestamp: datetime
    snapshot_date: str
    irx: dict[str, object] = Field(
        default_factory=dict,
        description="^IRX (or FRED DGS3MO fallback) quote at capture time.",
    )
    ng_f: float | None = Field(
        default=None, description="Henry Hub front-month futures (NG=F, USD/MMBtu)."
    )
    ttf_f: float | None = Field(
        default=None, description="Dutch TTF front-month futures (TTF=F, EUR/MWh)."
    )
    eurusd_x: float | None = Field(
        default=None, description="EUR/USD exchange rate (EURUSD=X, USD/EUR)."
    )
    ttf_usd_mmbtu: float | None = Field(
        default=None, description="TTF converted to USD/MMBtu via (TTF * EURUSD) / 3.412."
    )
    hh_multiplier: float = Field(default=DEFAULT_HH_MULTIPLIER)
    export_spread_usd_mmbtu: float | None = Field(
        default=None, description="TTF_USD_MMBtu - m * NG=F at capture time."
    )
    expiries: list[str] = Field(default_factory=list)
    filter_traded_today: bool = True
    quote_filter_mode: str = "traded_today"
    total_contracts_raw: int = 0
    contracts_kept: int = 0
    stale_contracts_dropped: int = 0
    tier_1_fresh: int = 0
    tier_2_live_nbbo: int = 0
    tier_3_stale_or_invalid: int = 0
    yahoo_iv_suspect_count: int = 0


class SeriesStatus(BaseModel):
    """Per-series summary recorded in a collection manifest."""

    symbol: str
    category: Literal["price", "rate", "dividend", "option_chain", "gas_spread"]
    status: Literal["ok", "fallback", "empty", "error"]
    rows: int = 0
    source: str = "yfinance"
    output_path: str | None = None
    details: dict[str, object] = Field(default_factory=dict)
    error: str | None = None


class SnapshotManifest(BaseModel):
    """Structured metadata manifest written after every collection run."""

    run_id: str
    snapshot_date: str
    captured_at_utc: datetime
    risk_free_rate_decimal: float | None = None
    risk_free_rate_continuous: float | None = None
    risk_free_source: str | None = None
    series: list[SeriesStatus] = Field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        return any(item.status == "error" for item in self.series)
