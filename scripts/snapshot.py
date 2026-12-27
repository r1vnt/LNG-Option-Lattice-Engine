#!/usr/bin/env python
"""Evening market-close option snapshot runner (target: ~20:45 UK / 15:45 US Eastern).

For each optionable ticker (LNG, UNG, SPY, ^SPX), writes:
  - data/snapshots/YYYY-MM-DD/<ticker>_chain.parquet
  - data/snapshots/YYYY-MM-DD/<ticker>_meta.json

Skips tickers whose snapshot files are already saved for today unless ``--force`` is passed.
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

from rich.console import Console

# Allow running directly via `python scripts/snapshot.py` even without editable install.
REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from pricer.collectors.cli import _render_manifest  # noqa: E402
from pricer.collectors.options import EASTERN_TZ  # noqa: E402
from pricer.collectors.pipeline import DataCollectionPipeline  # noqa: E402
from pricer.collectors.schemas import CollectionConfig  # noqa: E402
from pricer.collectors.storage import MarketDataStore  # noqa: E402
from pricer.collectors.tickers import (  # noqa: E402
    DEFAULT_HH_MULTIPLIER,
    OPTION_TICKERS,
    get_ticker_spec,
)

console = Console()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Capture evening US option chain snapshots (data/snapshots/YYYY-MM-DD/"
            "<ticker>_chain.parquet + <ticker>_meta.json); skips files already saved."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "config" / "model.yaml",
        help="Path to YAML model config (default: config/model.yaml).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Root data directory (overrides config/model.yaml).",
    )
    parser.add_argument(
        "--period",
        default="2y",
        help="Historical period for OHLCV prices and ^IRX rates (default: 2y).",
    )
    parser.add_argument(
        "--hh-multiplier",
        type=float,
        default=DEFAULT_HH_MULTIPLIER,
        help=f"Henry Hub multiplier m in Spread = TTF - m * HH (default: {DEFAULT_HH_MULTIPLIER}).",
    )
    parser.add_argument(
        "--roll-threshold",
        type=float,
        default=0.15,
        help=(
            "Absolute daily log-return threshold for NG=F / TTF=F roll-day filtering "
            "(default: 0.15)."
        ),
    )
    parser.add_argument(
        "--keep-stale",
        action="store_true",
        help=(
            "Keep quotes whose last_trade_time is not from today "
            "(useful for weekend/off-hours tests)."
        ),
    )
    parser.add_argument(
        "--quote-filter",
        choices=["traded_today", "arbitrage_clean", "none"],
        default=None,
        help=(
            "Quote hygiene filter: 'traded_today' (default), 'arbitrage_clean' "
            "(keeps fresh + live arbitrage-passing NBBO quotes), or 'none'."
        ),
    )
    parser.add_argument(
        "--options-only",
        action="store_true",
        help=(
            "Capture only option chains + sidecar meta (plus ^IRX/gas context), "
            "skipping OHLCV/dividends."
        ),
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=None,
        help="Subset of optionable tickers to snapshot (default: LNG UNG SPY ^SPX).",
    )
    parser.add_argument(
        "--max-expiries",
        type=int,
        default=None,
        help="Optional cap on nearest expiries per ticker (default: all).",
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=0.15,
        help="Pause in seconds between sequential Yahoo option chain requests (default: 0.15).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-capture and overwrite snapshot files already saved for today.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable informational logging.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    base = (
        CollectionConfig.from_yaml(args.config)
        if args.config and args.config.exists()
        else CollectionConfig()
    )
    data_dir = args.data_dir if args.data_dir is not None else (REPO_ROOT / base.data_dir)

    # Log warnings and failures to data/snapshots/log.txt alongside console output.
    log_path = data_dir / "snapshots" / "log.txt"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    )
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO if args.verbose else logging.WARNING)
    stream_handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    )
    logging.basicConfig(level=logging.INFO, handlers=[stream_handler, file_handler], force=True)

    quote_filter_mode = args.quote_filter
    if quote_filter_mode is None:
        quote_filter_mode = "none" if args.keep_stale else base.quote_filter_mode

    config = base.model_copy(
        update={
            "data_dir": data_dir,
            "history_period": args.period,
            "hh_multiplier": args.hh_multiplier,
            "roll_return_threshold": args.roll_threshold,
            "filter_traded_today": not args.keep_stale,
            "quote_filter_mode": quote_filter_mode,
            "max_expiries": args.max_expiries,
            "request_pause_seconds": args.pause,
        }
    )

    ts_utc = datetime.now(UTC)
    snap_date_str = ts_utc.astimezone(EASTERN_TZ).date().isoformat()
    store = MarketDataStore(config.data_dir)

    requested_specs = (
        [get_ticker_spec(s) for s in args.symbols] if args.symbols else list(OPTION_TICKERS)
    )
    pending_specs = []
    skipped_symbols: list[str] = []
    for spec in requested_specs:
        chain_exists = store.snapshot_chain_path(spec.symbol, snap_date_str).exists()
        meta_exists = store.snapshot_meta_path(spec.symbol, snap_date_str).exists()
        if chain_exists and meta_exists and not args.force:
            skipped_symbols.append(spec.symbol)
        else:
            pending_specs.append(spec)

    if skipped_symbols:
        console.print(
            f"[yellow]Skipping already-saved snapshots for {snap_date_str}: "
            f"{', '.join(skipped_symbols)} (pass --force to overwrite)[/yellow]"
        )

    if not pending_specs and args.options_only:
        console.print("[green]All requested snapshots already exist; nothing to do.[/green]")
        return 0

    pipeline = DataCollectionPipeline(config, store=store)
    manifest = pipeline.run(
        include_prices=not args.options_only,
        include_rates=True,
        include_dividends=not args.options_only,
        include_options=bool(pending_specs),
        option_tickers=pending_specs,
        snapshot_ts_utc=ts_utc,
    )

    _render_manifest(manifest)
    snapshot_folder = config.data_dir / "snapshots" / manifest.snapshot_date
    console.print(f"Snapshot directory: [bold]{snapshot_folder}[/bold]")
    if manifest.has_errors:
        console.print("[red]One or more series failed to collect.[/red]")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
