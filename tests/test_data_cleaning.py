"""Tests for option chain cleaning, quote hygiene, config/ticker loading, rates, and snapshots."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from pricer.collectors.pipeline import DataCollectionPipeline
from pricer.collectors.rates import RiskFreeRateCollector, latest_rate, normalize_rate_series
from pricer.collectors.schemas import ChainFilterConfig, CollectionConfig, ModelConfig
from pricer.collectors.storage import MarketDataStore
from pricer.collectors.yfinance_client import YFinanceClient
from pricer.data import clean_option_chain, load_snapshot
from pricer.underlying import load_underlyings


def test_clean_option_chain_drops_bad_quotes_and_keeps_valid(
    fixture_option_chain: pd.DataFrame,
) -> None:
    # Mode 1: traded_today -> keeps only the 10 clean same-day quotes (drops NBBO-only + 5 bad).
    strict_cfg = ChainFilterConfig(quote_filter_mode="traded_today")
    strict = clean_option_chain(fixture_option_chain, filters=strict_cfg)
    kept_strict = set(strict["contract_symbol"])
    assert len(strict) == 10
    assert "LNG270326C215_LIVE_NBBO" not in kept_strict
    assert "LNG270326C260_ZEROBID" not in kept_strict
    assert "LNG270326C250_WIDE" not in kept_strict
    assert "LNG261225C220_SHORTDTE" not in kept_strict
    assert "LNG270326C418_FAROTM" not in kept_strict
    assert "LNG270326C190_ARBBAD" not in kept_strict

    # Mode 2: arbitrage_clean -> recovers Tier 2 live NBBO while dropping all 5 bad quotes!
    arb_cfg = ChainFilterConfig(quote_filter_mode="arbitrage_clean")
    arb = clean_option_chain(fixture_option_chain, filters=arb_cfg)
    kept_arb = set(arb["contract_symbol"])
    assert len(arb) == 11
    assert "LNG270326C215_LIVE_NBBO" in kept_arb
    assert "LNG270326C190_ARBBAD" not in kept_arb
    assert "LNG270326C250_WIDE" not in kept_arb

    # Broken Yahoo IV (2.95) on the Tier 2 quote must be flagged while bs_iv recovers ~0.28.
    nbbo_row = arb[arb["contract_symbol"] == "LNG270326C215_LIVE_NBBO"].iloc[0]
    assert bool(nbbo_row["yahoo_iv_suspect"]) is True
    assert math.isclose(float(nbbo_row["bs_iv"]), 0.28, abs_tol=2e-3)


def test_config_and_underlying_registry_consistency() -> None:
    root = Path(__file__).resolve().parents[1]
    model_cfg = ModelConfig.from_yaml(root / "config" / "model.yaml")
    assert model_cfg.tree.method == "crr"
    assert model_cfg.tree.steps == 200
    assert model_cfg.spread.hh_multiplier == 1.15

    reg = load_underlyings(root / "config" / "tickers.yaml")
    assert {u.symbol for u in reg.snapshot_underlyings()} == {"LNG", "UNG", "SPY", "^SPX"}
    assert reg.get("LNG").is_american and reg.get("LNG").has_dividends
    assert reg.get("^SPX").is_european and reg.get("SPX").settlement.value == "cash"


def test_risk_free_rate_irx_and_fred_fallback() -> None:
    class _FailTicker:
        def history(self, **kwargs):
            raise RuntimeError("Yahoo rate unavailable")

    def _fake_fred(*, start=None, end=None):
        return normalize_rate_series(
            pd.to_datetime(["2026-12-23", "2026-12-24"]),
            pd.Series([4.30, 4.35]),
            symbol="DGS3MO",
            source="fred:DGS3MO",
        )

    client = YFinanceClient(max_retries=1, ticker_factory=lambda sym: _FailTicker())
    collector = RiskFreeRateCollector(client=client, fred_fetcher=_fake_fred)
    df, used_fallback = collector.collect()
    assert used_fallback
    quote = latest_rate(df)
    assert quote.symbol == "DGS3MO"
    assert quote.as_of == date(2026, 12, 24)
    assert math.isclose(quote.rate_continuous, math.log1p(0.0435), rel_tol=1e-9)


def test_snapshot_pipeline_and_loader_roundtrip(tmp_path: Path) -> None:
    class _MockTicker:
        def __init__(self, symbol: str) -> None:
            self.symbol = symbol
            self._spot = {
                "LNG": 215.0,
                "UNG": 14.5,
                "SPY": 600.0,
                "^SPX": 6010.0,
                "NG=F": 3.6,
                "TTF=F": 41.0,
                "EURUSD=X": 1.09,
                "^IRX": 4.25,
            }[symbol]
            self.fast_info = {"lastPrice": self._spot}
            self.options = ("2027-01-15",) if symbol in {"LNG", "UNG", "SPY", "^SPX"} else ()
            self.calendar = {}
            self.info = {}

        def history(self, **kwargs) -> pd.DataFrame:
            idx = pd.date_range("2026-12-22", periods=3, freq="D")
            c = [self._spot * 0.99, self._spot, self._spot * 1.01]
            return pd.DataFrame(
                {"Open": c, "High": c, "Low": c, "Close": c, "Adj Close": c, "Volume": [1e5] * 3},
                index=idx,
            )

        @property
        def dividends(self) -> pd.Series:
            if self.symbol == "LNG":
                return pd.Series([0.625], index=pd.to_datetime(["2026-11-09"]), name="Dividends")
            return pd.Series(dtype="float64", name="Dividends")

        def option_chain(self, expiry: str):
            calls = pd.DataFrame(
                {
                    "contractSymbol": [f"{self.symbol}_C_TODAY", f"{self.symbol}_C_STALE"],
                    "strike": [self._spot, self._spot * 1.1],
                    "lastPrice": [5.0, 2.0],
                    "bid": [4.9, 1.9],
                    "ask": [5.1, 2.1],
                    "volume": [100, 0],
                    "openInterest": [500, 10],
                    "impliedVolatility": [0.30, 0.35],
                    "inTheMoney": [True, False],
                    "lastTradeDate": [
                        pd.Timestamp("2026-12-24 20:40:00Z"),
                        pd.Timestamp("2026-12-21 18:00:00Z"),
                    ],
                }
            )
            puts = pd.DataFrame(
                {
                    "contractSymbol": [f"{self.symbol}_P_TODAY"],
                    "strike": [self._spot],
                    "lastPrice": [4.8],
                    "bid": [4.7],
                    "ask": [4.9],
                    "volume": [80],
                    "openInterest": [400],
                    "impliedVolatility": [0.31],
                    "inTheMoney": [False],
                    "lastTradeDate": [pd.Timestamp("2026-12-24 20:42:00Z")],
                }
            )
            return SimpleNamespace(calls=calls, puts=puts)

    cfg = CollectionConfig(
        data_dir=tmp_path / "data",
        max_retries=1,
        request_pause_seconds=0.0,
        filter_traded_today=True,
    )
    client = YFinanceClient(max_retries=1, ticker_factory=_MockTicker)
    store = MarketDataStore(cfg.data_dir)
    pipeline = DataCollectionPipeline(cfg, client=client, store=store)

    manifest = pipeline.run(snapshot_ts_utc=datetime(2026, 12, 24, 20, 45, tzinfo=UTC))
    assert not manifest.has_errors

    chain, meta = load_snapshot("LNG", "2026-12-24", data_dir=cfg.data_dir)
    assert len(chain) == 2
    assert meta.stale_contracts_dropped == 1
    assert meta.ng_f == 3.6 and meta.ttf_f == 41.0 and meta.eurusd_x == 1.09

    # US holiday guard: on 2026-12-25 (all lastTradeDate are Dec 24), no empty file is written.
    holiday_manifest = pipeline.run(
        include_prices=False,
        include_rates=False,
        include_dividends=False,
        include_options=True,
        option_tickers=["LNG"],
        snapshot_ts_utc=datetime(2026, 12, 25, 20, 45, tzinfo=UTC),
    )
    assert holiday_manifest.series[0].status == "empty"
    assert holiday_manifest.series[0].details.get("skipped_reason") == "no_same_day_trades_holiday"
    assert not store.snapshot_chain_path("LNG", "2026-12-25").exists()
