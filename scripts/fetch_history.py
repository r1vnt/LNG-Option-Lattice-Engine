#!/usr/bin/env python
"""Download 10 years of daily prices, rates, dividends, and gas spread to data/history/."""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from pricer.collectors.dividends import DividendCollector  # noqa: E402
from pricer.collectors.mitigations import fetch_imf_global_lng_benchmarks  # noqa: E402
from pricer.collectors.prices import PriceCollector  # noqa: E402
from pricer.collectors.rates import RiskFreeRateCollector, latest_rate  # noqa: E402
from pricer.collectors.schemas import ModelConfig  # noqa: E402
from pricer.collectors.tickers import (  # noqa: E402
    AUXILIARY_TICKERS,
    DIVIDEND_TICKERS,
    PRICE_TICKERS,
    ticker_to_file_stem,
)
from pricer.collectors.yfinance_client import YFinanceClient  # noqa: E402

console = Console()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download 10 years of daily prices, dividends, rates, and gas spread."
    )
    parser.add_argument("--period", default="10y", help="yfinance history period (default: 10y).")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data" / "history",
        help="Destination directory (default: data/history).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "config" / "model.yaml",
        help="Model config YAML (default: config/model.yaml).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing Parquet files instead of skipping them.",
    )
    parser.add_argument("--verbose", "-v", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    cfg = ModelConfig.from_yaml(args.config) if args.config.exists() else ModelConfig()
    out_dir = args.out_dir
    prices_dir = out_dir / "prices"
    divs_dir = out_dir / "dividends"
    rates_dir = out_dir / "rates"
    for d in (prices_dir, divs_dir, rates_dir):
        d.mkdir(parents=True, exist_ok=True)

    client = YFinanceClient(
        max_retries=cfg.collection.max_retries,
        retry_backoff_seconds=cfg.collection.retry_backoff_seconds,
    )
    price_collector = PriceCollector(client)
    div_collector = DividendCollector(client)
    rate_collector = RiskFreeRateCollector(client)

    table = Table(title=f"Historical Download ({args.period}) -> {out_dir}")
    table.add_column("Category", style="cyan")
    table.add_column("Series", style="bold")
    table.add_column("Status")
    table.add_column("Rows", justify="right")
    table.add_column("Date Span")

    # 1. Prices (core + auxiliary BZ=F)
    price_frames: dict[str, pd.DataFrame] = {}
    for spec in (*PRICE_TICKERS, *AUXILIARY_TICKERS):
        path = prices_dir / f"{spec.file_stem}.parquet"
        if path.exists() and not args.force:
            df = pd.read_parquet(path)
            price_frames[spec.symbol] = df
            span = (
                f"{pd.Timestamp(df['date'].iloc[0]).date()} -> "
                f"{pd.Timestamp(df['date'].iloc[-1]).date()}"
                if not df.empty
                else "—"
            )
            table.add_row("price", spec.symbol, "[yellow]skipped[/yellow]", str(len(df)), span)
            continue

        df = price_collector.collect_symbol(spec.symbol, period=args.period)
        df.to_parquet(path, index=False)
        price_frames[spec.symbol] = df
        span = (
            f"{pd.Timestamp(df['date'].iloc[0]).date()} -> "
            f"{pd.Timestamp(df['date'].iloc[-1]).date()}"
            if not df.empty
            else "—"
        )
        table.add_row("price", spec.symbol, "[green]ok[/green]", str(len(df)), span)

    # 2. Derived US-Europe gas spread (with roll filtering & Rogers-Satchell / Bipower vol)
    spread_path = out_dir / "gas_spread.parquet"
    spread_df = price_collector.build_gas_spread(
        price_frames,
        hh_multiplier=cfg.spread.hh_multiplier,
        roll_return_threshold=cfg.spread.roll_return_threshold,
    )
    if not spread_df.empty:
        spread_df.to_parquet(spread_path, index=False)
        span = (
            f"{pd.Timestamp(spread_df['date'].iloc[0]).date()} -> "
            f"{pd.Timestamp(spread_df['date'].iloc[-1]).date()}"
        )
        table.add_row("gas_spread", "TTF-HH", "[green]ok[/green]", str(len(spread_df)), span)

    # 3. Risk-free rates (^IRX with FRED DGS3MO fallback)
    rates_path = rates_dir / "risk_free_rates.parquet"
    if rates_path.exists() and not args.force:
        rates_df = pd.read_parquet(rates_path)
        status = "[yellow]skipped[/yellow]"
    else:
        rates_df, used_fb = rate_collector.collect(period=args.period)
        rates_df.to_parquet(rates_path, index=False)
        status = "[yellow]fallback[/yellow]" if used_fb else "[green]ok[/green]"
    if not rates_df.empty:
        q = latest_rate(rates_df)
        span = f"{pd.Timestamp(rates_df['date'].iloc[0]).date()} -> {q.as_of}"
        table.add_row("rate", q.symbol, status, str(len(rates_df)), span)

    # 4. Full dividend histories & projected quarterly schedules (LNG, SPY)
    for spec in DIVIDEND_TICKERS:
        hist_path = divs_dir / f"{ticker_to_file_stem(spec.symbol)}_history.parquet"
        sched_path = divs_dir / f"{ticker_to_file_stem(spec.symbol)}_schedule.parquet"
        if hist_path.exists() and sched_path.exists() and not args.force:
            hist_df = pd.read_parquet(hist_path)
            status = "[yellow]skipped[/yellow]"
        else:
            hist_df, sched_df = div_collector.collect_symbol(
                spec.symbol,
                as_of=date.today(),
                horizon_years=cfg.collection.dividend_horizon_years,
            )
            hist_df.to_parquet(hist_path, index=False)
            sched_df.to_parquet(sched_path, index=False)
            status = "[green]ok[/green]"
        span = (
            f"{pd.Timestamp(hist_df['ex_date'].iloc[0]).date()} -> "
            f"{pd.Timestamp(hist_df['ex_date'].iloc[-1]).date()}"
            if not hist_df.empty
            else "—"
        )
        table.add_row("dividend", spec.symbol, status, str(len(hist_df)), span)

    # 5. Free keyless FRED IMF monthly global LNG benchmarks (Asia JKM vs Europe TTF bound)
    imf_path = out_dir / "imf_global_lng.parquet"
    if imf_path.exists() and not args.force:
        imf_df = pd.read_parquet(imf_path)
        status = "[yellow]skipped[/yellow]"
    else:
        try:
            imf_df = fetch_imf_global_lng_benchmarks(start=date(2016, 1, 1))
            imf_df.to_parquet(imf_path, index=False)
            status = "[green]ok[/green]"
        except Exception as exc:  # noqa: BLE001
            imf_df = pd.DataFrame()
            status = f"[yellow]skipped ({exc})[/yellow]"
    if not imf_df.empty:
        span = (
            f"{pd.Timestamp(imf_df['date'].iloc[0]).date()} -> "
            f"{pd.Timestamp(imf_df['date'].iloc[-1]).date()}"
        )
        table.add_row("imf_lng", "PNGAS*USDM", status, str(len(imf_df)), span)

    console.print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
