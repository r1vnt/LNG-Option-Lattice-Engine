#!/usr/bin/env python
"""Environment diagnostic: prints GPU/CUDA/PyTorch/OpenMP specs and probes every ticker."""

from __future__ import annotations

import argparse
import os
import platform
import sys
from pathlib import Path

import psutil
import torch
from rich.console import Console
from rich.table import Table

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from pricer.collectors.rates import RiskFreeRateCollector, latest_rate  # noqa: E402
from pricer.collectors.tickers import ALL_TICKERS, AUXILIARY_TICKERS  # noqa: E402
from pricer.collectors.yfinance_client import YFinanceClient  # noqa: E402

console = Console()


def check_runtime() -> None:
    """Print CPU, RAM, GPU, CUDA, PyTorch, C++ _lattice, and OpenMP diagnostics."""
    table = Table(title="Runtime & Hardware Environment")
    table.add_column("Component", style="cyan")
    table.add_column("Value", style="bold")

    table.add_row("OS", f"{platform.system()} {platform.release()} ({platform.version()})")
    table.add_row("Python", platform.python_version())
    table.add_row(
        "CPU Cores",
        f"{psutil.cpu_count(logical=False)} physical / {psutil.cpu_count(logical=True)} logical",
    )
    table.add_row("System RAM", f"{psutil.virtual_memory().total / (1024**3):.2f} GiB")
    table.add_row("PyTorch", torch.__version__)
    table.add_row("PyTorch CUDA Build", str(torch.version.cuda))
    table.add_row("CUDA Available", str(torch.cuda.is_available()))

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = props.total_memory / (1024**3)
        table.add_row(
            "GPU",
            f"{props.name} ({vram_gb:.2f} GB, CC {props.major}.{props.minor}, "
            f"{props.multi_processor_count} SMs)",
        )
    else:
        table.add_row("GPU", "None detected (CPU fallback)")

    omp_env = os.environ.get("OMP_NUM_THREADS", "default (all logical cores)")
    table.add_row("OMP_NUM_THREADS", omp_env)
    table.add_row("Torch CPU Threads", str(torch.get_num_threads()))

    try:
        from pricer import _lattice

        omp_threads = (
            _lattice.openmp_max_threads()
            if hasattr(_lattice, "openmp_max_threads")
            else psutil.cpu_count(logical=True)
        )
        table.add_row("C++ OpenMP Threads", str(omp_threads))
        table.add_row("C++ _lattice Module", f"Loaded (CUDA kernel={_lattice.cuda_available()})")
    except Exception as exc:  # noqa: BLE001
        table.add_row("C++ _lattice Module", f"[yellow]Not built ({exc})[/yellow]")

    console.print(table)


def probe_tickers(*, include_auxiliary: bool = True) -> bool:
    """Verify every configured ticker returns recent data via yfinance (and FRED fallback)."""
    client = YFinanceClient(max_retries=2, retry_backoff_seconds=1.0)
    specs = (*ALL_TICKERS, *AUXILIARY_TICKERS) if include_auxiliary else ALL_TICKERS

    table = Table(title="Ticker Connectivity Probe (yfinance)")
    table.add_column("Ticker", style="cyan")
    table.add_column("Name")
    table.add_column("Status")
    table.add_column("Last Close", justify="right")
    table.add_column("Options / Dividends")

    all_ok = True
    for spec in specs:
        try:
            if spec.symbol == "^IRX":
                rates_df, used_fb = RiskFreeRateCollector(client).collect(period="1mo")
                q = latest_rate(rates_df)
                status = "[yellow]fallback[/yellow]" if used_fb else "[green]ok[/green]"
                table.add_row(
                    spec.symbol,
                    spec.name,
                    status,
                    f"{q.rate_pct:.3f}%",
                    f"source={q.source}",
                )
                continue

            hist = client.get_history(spec.symbol, period="5d")
            if hist.empty or "Close" not in hist.columns:
                all_ok = False
                table.add_row(spec.symbol, spec.name, "[red]empty[/red]", "—", "—")
                continue

            last_close = float(hist["Close"].dropna().iloc[-1])
            notes: list[str] = []
            if spec.has_options:
                exps = client.get_option_expiries(spec.symbol)
                notes.append(f"{len(exps)} expiries")
                if not exps:
                    all_ok = False
            if spec.collect_dividends:
                divs = client.get_dividends(spec.symbol)
                notes.append(f"{len(divs)} divs")

            table.add_row(
                spec.symbol,
                spec.name,
                "[green]ok[/green]",
                f"{last_close:.4f}",
                ", ".join(notes) if notes else "—",
            )
        except Exception as exc:  # noqa: BLE001
            all_ok = False
            table.add_row(spec.symbol, spec.name, "[red]error[/red]", "—", str(exc)[:60])

    console.print(table)
    return all_ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check GPU/CUDA/OpenMP runtime and ticker feeds.")
    parser.add_argument(
        "--skip-network",
        action="store_true",
        help="Only check local hardware/PyTorch/C++ runtime without querying Yahoo Finance.",
    )
    args = parser.parse_args(argv)

    check_runtime()
    if args.skip_network:
        return 0
    ok = probe_tickers(include_auxiliary=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
