"""End-to-end daily snapshot and historical backfill orchestration pipeline."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from datetime import UTC, datetime

import pandas as pd

from pricer.collectors.dividends import DividendCollector, dividends_between
from pricer.collectors.options import EASTERN_TZ, OptionChainCollector
from pricer.collectors.prices import (
    PriceCollector,
    compute_export_spread,
    convert_ttf_to_usd_mmbtu,
)
from pricer.collectors.rates import RateQuote, RiskFreeRateCollector, latest_rate
from pricer.collectors.schemas import (
    CollectionConfig,
    SeriesStatus,
    SnapshotManifest,
    TickerSnapshotMeta,
)
from pricer.collectors.storage import MarketDataStore
from pricer.collectors.tickers import (
    DIVIDEND_TICKERS,
    DUTCH_TTF,
    EURUSD,
    HENRY_HUB,
    OPTION_TICKERS,
    PRICE_TICKERS,
    RATE_TICKER,
    TickerSpec,
    get_ticker_spec,
)
from pricer.collectors.yfinance_client import YFinanceClient

logger = logging.getLogger(__name__)


def _resolve_specs(symbols: Iterable[TickerSpec | str]) -> list[TickerSpec]:
    return [item if isinstance(item, TickerSpec) else get_ticker_spec(item) for item in symbols]


class DataCollectionPipeline:
    """Coordinates market data collectors and persists outputs + run manifests."""

    def __init__(
        self,
        config: CollectionConfig | None = None,
        *,
        client: YFinanceClient | None = None,
        store: MarketDataStore | None = None,
        rate_collector: RiskFreeRateCollector | None = None,
    ) -> None:
        self.config = config or CollectionConfig()
        self.client = client or YFinanceClient(
            max_retries=self.config.max_retries,
            retry_backoff_seconds=self.config.retry_backoff_seconds,
        )
        self.store = store or MarketDataStore(self.config.data_dir)
        self.price_collector = PriceCollector(self.client)
        self.rate_collector = rate_collector or RiskFreeRateCollector(self.client)
        self.dividend_collector = DividendCollector(self.client)
        self.option_collector = OptionChainCollector(
            self.client,
            request_pause_seconds=self.config.request_pause_seconds,
        )

    def _capture_macro_context(self) -> dict[str, float | None]:
        """Capture latest NG=F, TTF=F, and EURUSD=X levels for option snapshot metadata."""
        context: dict[str, float | None] = {}
        for spec in (HENRY_HUB, DUTCH_TTF, EURUSD):
            try:
                spot, _ = self.client.get_spot_price(spec.symbol)
                context[spec.symbol] = float(spot)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not fetch %s spot for snapshot meta: %s", spec.symbol, exc)
                context[spec.symbol] = None
        return context

    def run(
        self,
        *,
        include_prices: bool = True,
        include_rates: bool = True,
        include_dividends: bool = True,
        include_options: bool = True,
        price_tickers: Iterable[TickerSpec | str] = PRICE_TICKERS,
        dividend_tickers: Iterable[TickerSpec | str] = DIVIDEND_TICKERS,
        option_tickers: Iterable[TickerSpec | str] = OPTION_TICKERS,
        snapshot_ts_utc: datetime | None = None,
    ) -> SnapshotManifest:
        """Execute selected collectors, save Parquet/JSON files, and write a run manifest."""
        ts_utc = snapshot_ts_utc or datetime.now(UTC)
        snap_date = ts_utc.astimezone(EASTERN_TZ).date()
        run_id = f"{snap_date.isoformat()}_{ts_utc.strftime('%H%M%SZ')}"

        manifest = SnapshotManifest(
            run_id=run_id,
            snapshot_date=snap_date.isoformat(),
            captured_at_utc=ts_utc,
        )

        # 1. Risk-free rate (^IRX with FRED DGS3MO fallback)
        quote: RateQuote | None = None
        if include_rates or include_options:
            quote = self._collect_rates(manifest, record_in_manifest=include_rates)

        # 2. Historical OHLCV prices + derived Henry Hub / TTF export spread
        if include_prices:
            self._collect_prices(manifest, _resolve_specs(price_tickers))

        # 3. Dividend histories + quarterly projected ex-date schedules
        dividend_schedules: dict[str, pd.DataFrame] = {}
        if include_dividends:
            dividend_schedules = self._collect_dividends(
                manifest, _resolve_specs(dividend_tickers), as_of=snap_date
            )

        # 4. Daily option snapshots (data/snapshots/YYYY-MM-DD/<ticker>_chain.parquet + _meta.json)
        if include_options:
            macro_context = self._capture_macro_context()
            self._collect_options(
                manifest,
                _resolve_specs(option_tickers),
                snapshot_ts_utc=ts_utc,
                snapshot_date=snap_date,
                rate_quote=quote,
                macro_context=macro_context,
                dividend_schedules=dividend_schedules,
            )

        self.store.save_manifest(manifest)
        return manifest

    def _collect_rates(
        self,
        manifest: SnapshotManifest,
        *,
        record_in_manifest: bool,
    ) -> RateQuote | None:
        try:
            rates_df, used_fallback = self.rate_collector.collect(
                period=self.config.history_period,
                start=self.config.start_date,
                end=self.config.end_date,
            )
            if rates_df.empty:
                if record_in_manifest:
                    manifest.series.append(
                        SeriesStatus(
                            symbol=RATE_TICKER.symbol,
                            category="rate",
                            status="empty",
                            rows=0,
                            source=(
                                "fred:DGS3MO" if used_fallback else f"yfinance:{RATE_TICKER.symbol}"
                            ),
                        )
                    )
                return None

            out_path = self.store.save_rates(rates_df)
            quote = latest_rate(rates_df)
            manifest.risk_free_rate_decimal = quote.rate_decimal
            manifest.risk_free_rate_continuous = quote.rate_continuous
            manifest.risk_free_source = quote.source

            if record_in_manifest:
                manifest.series.append(
                    SeriesStatus(
                        symbol=RATE_TICKER.symbol,
                        category="rate",
                        status="fallback" if used_fallback else "ok",
                        rows=len(rates_df),
                        source=quote.source,
                        output_path=str(out_path),
                        details={
                            "latest_date": quote.as_of.isoformat(),
                            "latest_rate_pct": quote.rate_pct,
                            "latest_rate_continuous": round(quote.rate_continuous, 6),
                        },
                    )
                )
            return quote
        except Exception as exc:  # noqa: BLE001
            logger.exception("Rate collection failed: %s", exc)
            if record_in_manifest:
                manifest.series.append(
                    SeriesStatus(
                        symbol=RATE_TICKER.symbol,
                        category="rate",
                        status="error",
                        error=str(exc),
                    )
                )
            return None

    def _collect_prices(
        self,
        manifest: SnapshotManifest,
        specs: list[TickerSpec],
    ) -> None:
        collected: dict[str, pd.DataFrame] = {}
        for spec in specs:
            try:
                df = self.price_collector.collect_symbol(
                    spec.symbol,
                    period=self.config.history_period,
                    start=self.config.start_date,
                    end=self.config.end_date,
                )
                collected[spec.symbol] = df
                if df.empty:
                    manifest.series.append(
                        SeriesStatus(
                            symbol=spec.symbol,
                            category="price",
                            status="empty",
                            rows=0,
                        )
                    )
                    continue
                out_path = self.store.save_price_history(spec.symbol, df)
                manifest.series.append(
                    SeriesStatus(
                        symbol=spec.symbol,
                        category="price",
                        status="ok",
                        rows=len(df),
                        output_path=str(out_path),
                        details={
                            "first_date": pd.Timestamp(df["date"].iloc[0]).date().isoformat(),
                            "last_date": pd.Timestamp(df["date"].iloc[-1]).date().isoformat(),
                            "last_close": float(df["close"].iloc[-1]),
                            "units": spec.units,
                        },
                    )
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("Price collection failed for %s: %s", spec.symbol, exc)
                manifest.series.append(
                    SeriesStatus(
                        symbol=spec.symbol,
                        category="price",
                        status="error",
                        error=str(exc),
                    )
                )

        # Build derived TTF - m*HH export spread if all 3 legs are present.
        spread_df = self.price_collector.build_gas_spread(
            collected,
            hh_multiplier=self.config.hh_multiplier,
            roll_return_threshold=self.config.roll_return_threshold,
        )
        if not spread_df.empty:
            spread_path = self.store.save_gas_spread(spread_df)
            manifest.series.append(
                SeriesStatus(
                    symbol="TTF-HH",
                    category="gas_spread",
                    status="ok",
                    rows=len(spread_df),
                    source="derived(NG=F,TTF=F,EURUSD=X)",
                    output_path=str(spread_path),
                    details={
                        "last_date": pd.Timestamp(spread_df["date"].iloc[-1]).date().isoformat(),
                        "m": self.config.hh_multiplier,
                        "last_hh_usd_mmbtu": float(spread_df["hh_usd_mmbtu"].iloc[-1]),
                        "last_ttf_usd_mmbtu": float(spread_df["ttf_usd_mmbtu"].iloc[-1]),
                        "last_export_spread": float(spread_df["export_spread_usd_mmbtu"].iloc[-1]),
                        "hh_roll_days": int(spread_df["hh_is_roll_day"].sum()),
                        "ttf_roll_days": int(spread_df["ttf_is_roll_day"].sum()),
                    },
                )
            )

    def _collect_dividends(
        self,
        manifest: SnapshotManifest,
        specs: list[TickerSpec],
        *,
        as_of,
    ) -> dict[str, pd.DataFrame]:
        schedules: dict[str, pd.DataFrame] = {}
        for spec in specs:
            try:
                hist_df, sched_df = self.dividend_collector.collect_symbol(
                    spec.symbol,
                    as_of=as_of,
                    horizon_years=self.config.dividend_horizon_years,
                )
                schedules[spec.symbol] = sched_df
                hist_path, sched_path = self.store.save_dividends(spec.symbol, hist_df, sched_df)
                projected_count = (
                    int((sched_df["status"] == "projected").sum()) if not sched_df.empty else 0
                )
                declared_count = (
                    int((sched_df["status"] == "declared").sum()) if not sched_df.empty else 0
                )
                latest_amt = float(hist_df["amount"].iloc[-1]) if not hist_df.empty else None
                manifest.series.append(
                    SeriesStatus(
                        symbol=spec.symbol,
                        category="dividend",
                        status="ok" if not hist_df.empty else "empty",
                        rows=len(sched_df),
                        output_path=str(sched_path),
                        details={
                            "history_path": str(hist_path),
                            "historical_rows": len(hist_df),
                            "declared_rows": declared_count,
                            "projected_rows": projected_count,
                            "latest_dividend_usd": latest_amt,
                        },
                    )
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("Dividend collection failed for %s: %s", spec.symbol, exc)
                manifest.series.append(
                    SeriesStatus(
                        symbol=spec.symbol,
                        category="dividend",
                        status="error",
                        error=str(exc),
                    )
                )
        return schedules

    def _collect_options(
        self,
        manifest: SnapshotManifest,
        specs: list[TickerSpec],
        *,
        snapshot_ts_utc: datetime,
        snapshot_date,
        rate_quote: RateQuote | None,
        macro_context: dict[str, float | None],
        dividend_schedules: dict[str, pd.DataFrame] | None = None,
    ) -> None:
        snapshot_date_str = snapshot_date.isoformat()
        ng_f = macro_context.get(HENRY_HUB.symbol)
        ttf_f = macro_context.get(DUTCH_TTF.symbol)
        eurusd_x = macro_context.get(EURUSD.symbol)
        ttf_usd_mmbtu = (
            float(convert_ttf_to_usd_mmbtu(ttf_f, eurusd_x))
            if (ttf_f is not None and eurusd_x is not None)
            else None
        )
        export_spread = (
            float(compute_export_spread(ttf_usd_mmbtu, ng_f, self.config.hh_multiplier))
            if (ttf_usd_mmbtu is not None and ng_f is not None)
            else None
        )
        irx_payload: dict[str, object] = (
            {
                "symbol": rate_quote.symbol,
                "source": rate_quote.source,
                "as_of": rate_quote.as_of.isoformat(),
                "rate_pct": rate_quote.rate_pct,
                "rate_decimal": rate_quote.rate_decimal,
                "rate_continuous": rate_quote.rate_continuous,
            }
            if rate_quote is not None
            else {}
        )

        for spec in specs:
            try:
                ticker_divs: list[tuple[float, float]] | None = None
                sched_df = (dividend_schedules or {}).get(spec.symbol)
                if sched_df is not None and not sched_df.empty:
                    horizon_end = snapshot_date.replace(year=snapshot_date.year + 3)
                    ticker_divs = dividends_between(sched_df, snapshot_date, horizon_end)

                capture = self.option_collector.capture_symbol(
                    spec,
                    max_expiries=self.config.max_expiries,
                    snapshot_ts_utc=snapshot_ts_utc,
                    risk_free_rate_decimal=(
                        rate_quote.rate_decimal if rate_quote is not None else None
                    ),
                    risk_free_rate_continuous=(
                        rate_quote.rate_continuous if rate_quote is not None else None
                    ),
                    filter_traded_today=self.config.filter_traded_today,
                    quote_filter_mode=self.config.quote_filter_mode,
                    dividends=ticker_divs,
                )
                meta = TickerSnapshotMeta(
                    ticker=spec.symbol,
                    file_stem=spec.file_stem,
                    option_style=spec.option_style.value,
                    spot=capture.spot_price,
                    spot_before=capture.spot_before,
                    spot_after=capture.spot_after,
                    spot_drift_bps=capture.spot_drift_bps,
                    timestamp=snapshot_ts_utc,
                    snapshot_date=snapshot_date_str,
                    irx=irx_payload,
                    ng_f=ng_f,
                    ttf_f=ttf_f,
                    eurusd_x=eurusd_x,
                    ttf_usd_mmbtu=ttf_usd_mmbtu,
                    hh_multiplier=self.config.hh_multiplier,
                    export_spread_usd_mmbtu=export_spread,
                    expiries=capture.expiries,
                    filter_traded_today=capture.filter_traded_today,
                    quote_filter_mode=capture.quote_filter_mode,
                    total_contracts_raw=capture.total_contracts_raw,
                    contracts_kept=len(capture.chain),
                    stale_contracts_dropped=capture.stale_contracts_dropped,
                    tier_1_fresh=capture.tier_1_fresh,
                    tier_2_live_nbbo=capture.tier_2_live_nbbo,
                    tier_3_stale_or_invalid=capture.tier_3_stale_or_invalid,
                    yahoo_iv_suspect_count=capture.yahoo_iv_suspect_count,
                )
                # Holiday / non-trading day guard: when filtering for same-day trades, if Yahoo
                # returned quotes exclusively from prior trading days, skip writing empty files.
                if (
                    capture.quote_filter_mode == "traded_today"
                    and capture.total_contracts_raw > 0
                    and capture.chain.empty
                ):
                    logger.warning(
                        "US holiday / non-trading day detected for %s on %s "
                        "(0/%d contracts traded today); skipping snapshot write.",
                        spec.symbol,
                        snapshot_date_str,
                        capture.total_contracts_raw,
                    )
                    manifest.series.append(
                        SeriesStatus(
                            symbol=spec.symbol,
                            category="option_chain",
                            status="empty",
                            rows=0,
                            details={
                                "skipped_reason": "no_same_day_trades_holiday",
                                "raw": capture.total_contracts_raw,
                            },
                        )
                    )
                    continue

                chain_path, meta_path = self.store.save_ticker_snapshot(
                    spec.symbol,
                    snapshot_date_str,
                    capture.chain,
                    meta,
                )
                manifest.series.append(
                    SeriesStatus(
                        symbol=spec.symbol,
                        category="option_chain",
                        status="ok" if not capture.chain.empty else "empty",
                        rows=len(capture.chain),
                        output_path=str(chain_path),
                        details={
                            "meta_path": str(meta_path),
                            "option_style": spec.option_style.value,
                            "spot": capture.spot_price,
                            "drift_bps": capture.spot_drift_bps,
                            "expiries": len(capture.expiries),
                            "raw": capture.total_contracts_raw,
                            "tier1": capture.tier_1_fresh,
                            "tier2_nbbo": capture.tier_2_live_nbbo,
                            "bad_yf_iv": capture.yahoo_iv_suspect_count,
                        },
                    )
                )
            except Exception as exc:  # noqa: BLE001
                logger.exception("Option chain collection failed for %s: %s", spec.symbol, exc)
                manifest.series.append(
                    SeriesStatus(
                        symbol=spec.symbol,
                        category="option_chain",
                        status="error",
                        error=str(exc),
                    )
                )
