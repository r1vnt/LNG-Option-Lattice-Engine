"""Parquet and JSON persistence layer for collected market data and daily option snapshots."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from pricer.collectors.schemas import SnapshotManifest, TickerSnapshotMeta
from pricer.collectors.tickers import ticker_to_file_stem


class MarketDataStore:
    """Reads and writes normalized market data series, snapshots, and manifests on disk."""

    def __init__(self, root_dir: Path | str = Path("data")) -> None:
        self.root_dir = Path(root_dir)
        self.raw_dir = self.root_dir / "raw"
        self.processed_dir = self.root_dir / "processed"
        self.snapshots_dir = self.root_dir / "snapshots"

    # ------------------------------------------------------------------ paths
    def price_path(self, symbol: str) -> Path:
        return self.raw_dir / "prices" / f"{ticker_to_file_stem(symbol)}.parquet"

    def rates_path(self) -> Path:
        return self.raw_dir / "rates" / "risk_free_rates.parquet"

    def dividend_history_path(self, symbol: str) -> Path:
        return self.raw_dir / "dividends" / f"{ticker_to_file_stem(symbol)}_history.parquet"

    def dividend_schedule_path(self, symbol: str) -> Path:
        return self.raw_dir / "dividends" / f"{ticker_to_file_stem(symbol)}_schedule.parquet"

    def snapshot_chain_path(self, symbol: str, snapshot_date: date | str) -> Path:
        date_str = (
            snapshot_date.isoformat() if isinstance(snapshot_date, date) else str(snapshot_date)
        )
        return self.snapshots_dir / date_str / f"{ticker_to_file_stem(symbol)}_chain.parquet"

    def snapshot_meta_path(self, symbol: str, snapshot_date: date | str) -> Path:
        date_str = (
            snapshot_date.isoformat() if isinstance(snapshot_date, date) else str(snapshot_date)
        )
        return self.snapshots_dir / date_str / f"{ticker_to_file_stem(symbol)}_meta.json"

    # Backwards-compatible alias for option chain path.
    def option_chain_path(self, symbol: str, snapshot_date: date | str) -> Path:
        return self.snapshot_chain_path(symbol, snapshot_date)

    def gas_spread_path(self) -> Path:
        return self.processed_dir / "gas_spread.parquet"

    def manifest_path(self, run_id: str) -> Path:
        return self.raw_dir / "manifests" / f"{run_id}.json"

    # ------------------------------------------------------------------ writes
    @staticmethod
    def _write_parquet(df: pd.DataFrame, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path, index=False)
        return path

    def save_price_history(self, symbol: str, df: pd.DataFrame) -> Path:
        return self._write_parquet(df, self.price_path(symbol))

    def save_rates(self, df: pd.DataFrame) -> Path:
        return self._write_parquet(df, self.rates_path())

    def save_dividends(
        self,
        symbol: str,
        history_df: pd.DataFrame,
        schedule_df: pd.DataFrame,
    ) -> tuple[Path, Path]:
        hist_path = self._write_parquet(history_df, self.dividend_history_path(symbol))
        sched_path = self._write_parquet(schedule_df, self.dividend_schedule_path(symbol))
        return hist_path, sched_path

    def save_option_chain(
        self,
        symbol: str,
        snapshot_date: date | str,
        df: pd.DataFrame,
    ) -> Path:
        return self._write_parquet(df, self.snapshot_chain_path(symbol, snapshot_date))

    def save_snapshot_meta(
        self,
        symbol: str,
        snapshot_date: date | str,
        meta: TickerSnapshotMeta,
    ) -> Path:
        path = self.snapshot_meta_path(symbol, snapshot_date)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(meta.model_dump_json(indent=2), encoding="utf-8")
        return path

    def save_ticker_snapshot(
        self,
        symbol: str,
        snapshot_date: date | str,
        chain_df: pd.DataFrame,
        meta: TickerSnapshotMeta,
    ) -> tuple[Path, Path]:
        chain_path = self.save_option_chain(symbol, snapshot_date, chain_df)
        meta_path = self.save_snapshot_meta(symbol, snapshot_date, meta)
        return chain_path, meta_path

    def save_gas_spread(self, df: pd.DataFrame) -> Path:
        return self._write_parquet(df, self.gas_spread_path())

    def save_manifest(self, manifest: SnapshotManifest) -> Path:
        path = self.manifest_path(manifest.run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        return path

    # ------------------------------------------------------------------ reads
    def load_price_history(self, symbol: str) -> pd.DataFrame:
        return pd.read_parquet(self.price_path(symbol))

    def load_rates(self) -> pd.DataFrame:
        return pd.read_parquet(self.rates_path())

    def load_dividend_history(self, symbol: str) -> pd.DataFrame:
        return pd.read_parquet(self.dividend_history_path(symbol))

    def load_dividend_schedule(self, symbol: str) -> pd.DataFrame:
        return pd.read_parquet(self.dividend_schedule_path(symbol))

    def load_option_chain(self, symbol: str, snapshot_date: date | str) -> pd.DataFrame:
        return pd.read_parquet(self.snapshot_chain_path(symbol, snapshot_date))

    def load_snapshot_meta(self, symbol: str, snapshot_date: date | str) -> TickerSnapshotMeta:
        path = self.snapshot_meta_path(symbol, snapshot_date)
        return TickerSnapshotMeta.model_validate_json(path.read_text(encoding="utf-8"))

    def load_gas_spread(self) -> pd.DataFrame:
        return pd.read_parquet(self.gas_spread_path())

    def load_manifest(self, run_id: str) -> SnapshotManifest:
        path = self.manifest_path(run_id)
        return SnapshotManifest.model_validate_json(path.read_text(encoding="utf-8"))

    def list_option_snapshot_dates(self) -> list[str]:
        if not self.snapshots_dir.exists():
            return []
        return sorted(p.name for p in self.snapshots_dir.iterdir() if p.is_dir())
