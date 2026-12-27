"""Command-line interface for collecting US LNG option chain and market data."""

from __future__ import annotations

import logging
from datetime import date
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from pricer.collectors.pipeline import DataCollectionPipeline
from pricer.collectors.schemas import CollectionConfig, SnapshotManifest
from pricer.collectors.tickers import (
    ALL_TICKERS,
    DEFAULT_HH_MULTIPLIER,
    DIVIDEND_TICKERS,
    OPTION_TICKERS,
    PRICE_TICKERS,
)

console = Console()


def _parse_date(value: str | None) -> date | None:
    return date.fromisoformat(value) if value else None


def _configure_logging(verbose: bool) -> None:
    level = logging.INFO if verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )


def _render_manifest(manifest: SnapshotManifest) -> None:
    table = Table(title=f"Collection Summary ({manifest.run_id})")
    table.add_column("Category", style="cyan")
    table.add_column("Symbol", style="bold")
    table.add_column("Status")
    table.add_column("Rows", justify="right")
    table.add_column("Details")

    status_style = {
        "ok": "green",
        "fallback": "yellow",
        "empty": "yellow",
        "error": "red",
    }

    for item in manifest.series:
        style = status_style.get(item.status, "white")
        detail_text = (
            item.error
            if item.error
            else ", ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in item.details.items()
            )
        )
        table.add_row(
            item.category,
            item.symbol,
            f"[{style}]{item.status}[/{style}]",
            str(item.rows),
            detail_text,
        )

    console.print(table)
    if manifest.risk_free_rate_decimal is not None:
        console.print(
            f"Risk-free rate: [bold]{manifest.risk_free_rate_decimal * 100:.3f}%[/bold] "
            f"(continuous r={manifest.risk_free_rate_continuous:.5f}, "
            f"source={manifest.risk_free_source})"
        )


@click.group(help="LNG Option Lattice Engine market data collector (yfinance + FRED fallback).")
@click.option("--verbose", "-v", is_flag=True, help="Enable informational logging.")
def main(verbose: bool) -> None:
    _configure_logging(verbose)


@main.command("tickers")
def list_tickers() -> None:
    """Display all configured tickers, units, option styles, and research roles."""
    table = Table(title="Configured Market Data Universe")
    table.add_column("Series", style="bold")
    table.add_column("Ticker", style="cyan")
    table.add_column("Units")
    table.add_column("Options")
    table.add_column("Dividends")
    table.add_column("Used For")

    for spec in ALL_TICKERS:
        table.add_row(
            spec.name,
            spec.symbol,
            spec.units,
            spec.option_style.value.capitalize(),
            "Yes" if spec.collect_dividends else "—",
            spec.used_for,
        )
    console.print(table)


@main.command("collect-all")
@click.option(
    "--data-dir", type=click.Path(path_type=Path), default=Path("data"), show_default=True
)
@click.option("--period", default="2y", show_default=True, help="History period for OHLCV & rates.")
@click.option("--start", default=None, help="Optional inclusive start date (YYYY-MM-DD).")
@click.option("--end", default=None, help="Optional exclusive end date (YYYY-MM-DD).")
@click.option(
    "--hh-multiplier",
    type=float,
    default=DEFAULT_HH_MULTIPLIER,
    show_default=True,
    help="Henry Hub multiplier m in Spread = TTF - m * HH.",
)
@click.option(
    "--roll-threshold",
    type=float,
    default=0.15,
    show_default=True,
    help="Absolute daily log-return threshold for NG=F / TTF=F roll-day filtering.",
)
@click.option(
    "--filter-traded-today/--keep-stale",
    default=True,
    show_default=True,
    help="Keep only option quotes traded on the snapshot US date.",
)
@click.option(
    "--horizon-years",
    type=float,
    default=2.0,
    show_default=True,
    help="Years ahead to project quarterly discrete dividends.",
)
@click.option(
    "--max-expiries",
    type=int,
    default=None,
    help="Optional cap on nearest option expiries per ticker (default: all).",
)
@click.option(
    "--pause", type=float, default=0.15, show_default=True, help="Pause between chain calls (s)."
)
def collect_all(
    data_dir: Path,
    period: str,
    start: str | None,
    end: str | None,
    hh_multiplier: float,
    roll_threshold: float,
    filter_traded_today: bool,
    horizon_years: float,
    max_expiries: int | None,
    pause: float,
) -> None:
    """Run a full daily evening snapshot (rates, prices, gas spread, dividends, options)."""
    cfg = CollectionConfig(
        data_dir=data_dir,
        history_period=period,
        start_date=_parse_date(start),
        end_date=_parse_date(end),
        hh_multiplier=hh_multiplier,
        roll_return_threshold=roll_threshold,
        filter_traded_today=filter_traded_today,
        dividend_horizon_years=horizon_years,
        max_expiries=max_expiries,
        request_pause_seconds=pause,
    )
    pipeline = DataCollectionPipeline(cfg)
    manifest = pipeline.run()
    _render_manifest(manifest)
    if manifest.has_errors:
        raise click.ClickException("One or more series failed to collect; inspect table above.")


@main.command("prices")
@click.option(
    "--data-dir", type=click.Path(path_type=Path), default=Path("data"), show_default=True
)
@click.option("--period", default="2y", show_default=True)
@click.option("--start", default=None)
@click.option("--end", default=None)
@click.option("--hh-multiplier", type=float, default=DEFAULT_HH_MULTIPLIER, show_default=True)
@click.option("--roll-threshold", type=float, default=0.15, show_default=True)
@click.option(
    "--symbols",
    multiple=True,
    help="Specific ticker symbols to fetch (repeatable; defaults to all price tickers).",
)
def collect_prices(
    data_dir: Path,
    period: str,
    start: str | None,
    end: str | None,
    hh_multiplier: float,
    roll_threshold: float,
    symbols: tuple[str, ...],
) -> None:
    """Collect historical OHLCV series and build the TTF - m*HH export spread table."""
    cfg = CollectionConfig(
        data_dir=data_dir,
        history_period=period,
        start_date=_parse_date(start),
        end_date=_parse_date(end),
        hh_multiplier=hh_multiplier,
        roll_return_threshold=roll_threshold,
    )
    pipeline = DataCollectionPipeline(cfg)
    manifest = pipeline.run(
        include_prices=True,
        include_rates=False,
        include_dividends=False,
        include_options=False,
        price_tickers=symbols if symbols else PRICE_TICKERS,
    )
    _render_manifest(manifest)


@main.command("rates")
@click.option(
    "--data-dir", type=click.Path(path_type=Path), default=Path("data"), show_default=True
)
@click.option("--period", default="2y", show_default=True)
@click.option("--start", default=None)
@click.option("--end", default=None)
def collect_rates(
    data_dir: Path,
    period: str,
    start: str | None,
    end: str | None,
) -> None:
    """Collect 13-week T-bill yield (^IRX) with automatic FRED DGS3MO fallback."""
    cfg = CollectionConfig(
        data_dir=data_dir,
        history_period=period,
        start_date=_parse_date(start),
        end_date=_parse_date(end),
    )
    pipeline = DataCollectionPipeline(cfg)
    manifest = pipeline.run(
        include_prices=False,
        include_rates=True,
        include_dividends=False,
        include_options=False,
    )
    _render_manifest(manifest)


@main.command("dividends")
@click.option(
    "--data-dir", type=click.Path(path_type=Path), default=Path("data"), show_default=True
)
@click.option("--horizon-years", type=float, default=2.0, show_default=True)
@click.option("--symbols", multiple=True, help="Ticker symbols (default: LNG, SPY).")
def collect_dividends(
    data_dir: Path,
    horizon_years: float,
    symbols: tuple[str, ...],
) -> None:
    """Collect dividend histories and project quarterly ex-dividend schedules."""
    cfg = CollectionConfig(data_dir=data_dir, dividend_horizon_years=horizon_years)
    pipeline = DataCollectionPipeline(cfg)
    manifest = pipeline.run(
        include_prices=False,
        include_rates=False,
        include_dividends=True,
        include_options=False,
        dividend_tickers=symbols if symbols else DIVIDEND_TICKERS,
    )
    _render_manifest(manifest)


@main.command("options")
@click.option(
    "--data-dir", type=click.Path(path_type=Path), default=Path("data"), show_default=True
)
@click.option("--max-expiries", type=int, default=None)
@click.option("--pause", type=float, default=0.15, show_default=True)
@click.option("--hh-multiplier", type=float, default=DEFAULT_HH_MULTIPLIER, show_default=True)
@click.option(
    "--filter-traded-today/--keep-stale",
    default=True,
    show_default=True,
    help="Keep only option quotes traded on the snapshot US date.",
)
@click.option("--symbols", multiple=True, help="Ticker symbols (default: LNG, UNG, SPY, ^SPX).")
def collect_options(
    data_dir: Path,
    max_expiries: int | None,
    pause: float,
    hh_multiplier: float,
    filter_traded_today: bool,
    symbols: tuple[str, ...],
) -> None:
    """Capture option chain snapshots and sidecar metadata (LNG, UNG, SPY, ^SPX)."""
    cfg = CollectionConfig(
        data_dir=data_dir,
        max_expiries=max_expiries,
        request_pause_seconds=pause,
        hh_multiplier=hh_multiplier,
        filter_traded_today=filter_traded_today,
    )
    pipeline = DataCollectionPipeline(cfg)
    manifest = pipeline.run(
        include_prices=False,
        include_rates=False,
        include_dividends=False,
        include_options=True,
        option_tickers=symbols if symbols else OPTION_TICKERS,
    )
    _render_manifest(manifest)


if __name__ == "__main__":
    main()
