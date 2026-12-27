"""Ticker registry and domain metadata for the US LNG option lattice universe."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class AssetClass(StrEnum):
    """Broad asset classification for market series."""

    EQUITY = "equity"
    ETF = "etf"
    INDEX = "index"
    FUTURES = "futures"
    FX = "fx"
    RATE = "rate"


class OptionStyle(StrEnum):
    """Exercise style of listed options for a ticker."""

    AMERICAN = "american"
    EUROPEAN = "european"
    NONE = "none"


class SettlementType(StrEnum):
    """Option settlement convention."""

    PHYSICAL = "physical"
    CASH = "cash"
    NONE = "none"


# Conversion factor: 1 MWh = 3.412 MMBtu.
# TTF (USD/MMBtu) = TTF (EUR/MWh) * EURUSD (USD/EUR) / 3.412.
MWH_TO_MMBTU: float = 3.412

# Default Henry Hub multiplier m in Cheniere's long-term SPA gas-cost term (m * HH).
DEFAULT_HH_MULTIPLIER: float = 1.15

# Keyless FRED CSV endpoint for 3-Month Treasury Constant Maturity Rate fallback.
FRED_DGS3MO_CSV_URL: str = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS3MO"


@dataclass(frozen=True, slots=True)
class TickerSpec:
    """Metadata specification for a market data series."""

    symbol: str
    file_stem: str
    name: str
    asset_class: AssetClass
    units: str
    option_style: OptionStyle
    collect_dividends: bool
    used_for: str
    settlement: SettlementType = SettlementType.NONE
    dividend_source: str = "none"
    snapshot: bool = False
    fallback_source: str | None = None

    @property
    def has_options(self) -> bool:
        """Return True when listed options should be collected from yfinance."""
        return self.option_style != OptionStyle.NONE

    @property
    def exercise_style(self) -> OptionStyle:
        """Alias matching config/tickers.yaml ``exercise_style``."""
        return self.option_style


CHENIERE = TickerSpec(
    symbol="LNG",
    file_stem="LNG",
    name="Cheniere Energy",
    asset_class=AssetClass.EQUITY,
    units="USD per share",
    option_style=OptionStyle.AMERICAN,
    collect_dividends=True,
    used_for="Headline underlying: discrete dividends, early exercise, gas exposure",
    settlement=SettlementType.PHYSICAL,
    dividend_source="yfinance",
    snapshot=True,
)

UNG = TickerSpec(
    symbol="UNG",
    file_stem="UNG",
    name="US natural gas ETF",
    asset_class=AssetClass.ETF,
    units="USD per share",
    option_style=OptionStyle.AMERICAN,
    collect_dividends=False,
    used_for="Feedgas volatility, implied carry, winter term structure",
    settlement=SettlementType.PHYSICAL,
    dividend_source="none",
    snapshot=True,
)

SPY = TickerSpec(
    symbol="SPY",
    file_stem="SPY",
    name="S&P 500 ETF",
    asset_class=AssetClass.ETF,
    units="USD per share",
    option_style=OptionStyle.AMERICAN,
    collect_dividends=True,
    used_for="Validation pair (American side)",
    settlement=SettlementType.PHYSICAL,
    dividend_source="yfinance",
    snapshot=True,
)

SPX = TickerSpec(
    symbol="^SPX",
    file_stem="SPX",
    name="S&P 500 index",
    asset_class=AssetClass.INDEX,
    units="Index points",
    option_style=OptionStyle.EUROPEAN,
    collect_dividends=False,
    used_for="Exact Black-Scholes check on real data",
    settlement=SettlementType.CASH,
    dividend_source="none",
    snapshot=True,
)

HENRY_HUB = TickerSpec(
    symbol="NG=F",
    file_stem="NG_F",
    name="Henry Hub front-month futures",
    asset_class=AssetClass.FUTURES,
    units="USD per MMBtu",
    option_style=OptionStyle.NONE,
    collect_dividends=False,
    used_for="US gas price and realised volatility",
)

DUTCH_TTF = TickerSpec(
    symbol="TTF=F",
    file_stem="TTF_F",
    name="Dutch TTF front-month futures",
    asset_class=AssetClass.FUTURES,
    units="EUR per MWh",
    option_style=OptionStyle.NONE,
    collect_dividends=False,
    used_for="European gas price and realised volatility",
)

EURUSD = TickerSpec(
    symbol="EURUSD=X",
    file_stem="EURUSD_X",
    name="Euro-dollar rate",
    asset_class=AssetClass.FX,
    units="USD per EUR",
    option_style=OptionStyle.NONE,
    collect_dividends=False,
    used_for="Converts TTF to USD",
)

TBILL_13W = TickerSpec(
    symbol="^IRX",
    file_stem="IRX",
    name="13-week T-bill yield",
    asset_class=AssetClass.RATE,
    units="Percent per year",
    option_style=OptionStyle.NONE,
    collect_dividends=False,
    used_for="Risk-free rate r (fallback: FRED DGS3MO)",
    fallback_source="FRED:DGS3MO",
)

# Optional auxiliary control series (oil-indexed Asian LNG proxy: ~12.5% of Brent crude).
BRENT_CRUDE = TickerSpec(
    symbol="BZ=F",
    file_stem="BZ_F",
    name="Brent crude front-month futures",
    asset_class=AssetClass.FUTURES,
    units="USD per bbl",
    option_style=OptionStyle.NONE,
    collect_dividends=False,
    used_for="Optional oil-indexed Asian LNG control factor (mitigates missing daily JKM)",
)

# Ordered canonical registry of all core market series.
ALL_TICKERS: tuple[TickerSpec, ...] = (
    CHENIERE,
    UNG,
    SPY,
    SPX,
    HENRY_HUB,
    DUTCH_TTF,
    EURUSD,
    TBILL_13W,
)

AUXILIARY_TICKERS: tuple[TickerSpec, ...] = (BRENT_CRUDE,)

TICKER_BY_SYMBOL: dict[str, TickerSpec] = {
    spec.symbol: spec for spec in (*ALL_TICKERS, *AUXILIARY_TICKERS)
}

# Convenient domain groupings.
OPTION_TICKERS: tuple[TickerSpec, ...] = tuple(spec for spec in ALL_TICKERS if spec.has_options)
DIVIDEND_TICKERS: tuple[TickerSpec, ...] = tuple(
    spec for spec in ALL_TICKERS if spec.collect_dividends
)
PRICE_TICKERS: tuple[TickerSpec, ...] = tuple(
    spec for spec in ALL_TICKERS if spec.asset_class != AssetClass.RATE
)
GAS_SPREAD_TICKERS: tuple[TickerSpec, ...] = (HENRY_HUB, DUTCH_TTF, EURUSD)
RATE_TICKER: TickerSpec = TBILL_13W


def get_ticker_spec(symbol: str) -> TickerSpec:
    """Look up a TickerSpec by its Yahoo Finance symbol (case-insensitive)."""
    normalized = symbol.strip().upper()
    if normalized in TICKER_BY_SYMBOL:
        return TICKER_BY_SYMBOL[normalized]
    raise KeyError(
        f"Unknown ticker symbol {symbol!r}. Valid symbols: {list(TICKER_BY_SYMBOL.keys())}"
    )


def ticker_to_file_stem(symbol: str) -> str:
    """Return a clean, filesystem-safe filename stem for a Yahoo Finance symbol."""
    normalized = symbol.strip().upper()
    if normalized in TICKER_BY_SYMBOL:
        return TICKER_BY_SYMBOL[normalized].file_stem
    return normalized.lstrip("^").replace("=", "_").replace("/", "_")
