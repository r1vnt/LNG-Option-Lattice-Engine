#!/usr/bin/env python
"""Track 'missed early exercise' open interest across an ex-dividend date (e.g. Cheniere Feb 9).

Usage:
    python scripts/track_exdiv_oi.py --ticker LNG --ex-date 2027-02-09 --dividend 0.625 \\
        --before 2027-02-08 --after 2027-02-09
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

from rich.console import Console
from rich.table import Table

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from pricer.data import load_snapshot  # noqa: E402
from pricer.exdiv_tracker import analyze_missed_exdiv_exercise  # noqa: E402

console = Console()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Track missed call early exercise across ex-date.")
    parser.add_argument("--ticker", default="LNG")
    parser.add_argument("--ex-date", required=True, help="Ex-dividend date YYYY-MM-DD.")
    parser.add_argument("--dividend", type=float, required=True, help="Cash dividend per share.")
    parser.add_argument("--before", required=True, help="Snapshot date before ex-date YYYY-MM-DD.")
    parser.add_argument("--after", required=True, help="Snapshot date on/after ex-date YYYY-MM-DD.")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--output-csv", type=Path, default=None)
    args = parser.parse_args(argv)

    chain_b, meta_b = load_snapshot(args.ticker, args.before, data_dir=args.data_dir)
    chain_a, _ = load_snapshot(args.ticker, args.after, data_dir=args.data_dir)

    rate = (
        float(chain_b["risk_free_rate_continuous"].dropna().iloc[0]) if not chain_b.empty else 0.043
    )
    df = analyze_missed_exdiv_exercise(
        chain_b,
        chain_a,
        ex_date=date.fromisoformat(args.ex_date),
        dividend_amount=args.dividend,
        spot_before=float(meta_b.spot),
        rate=rate,
    )
    if df.empty:
        console.print("[yellow]No overlapping calls found across the two snapshots.[/yellow]")
        return 1

    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output_csv, index=False)

    opt_rows = df[df["should_exercise"]]
    total_left = float(opt_rows["dollars_left_on_table"].sum())
    table = Table(
        title=f"{args.ticker} Ex-Div Missed Early Exercise ({args.ex_date}, D=${args.dividend:.3f})"
    )
    for col in (
        "expiry",
        "strike",
        "exercise_edge_usd_per_contract",
        "oi_before",
        "oi_after",
        "missed_exercise_pct",
        "dollars_left_on_table",
    ):
        table.add_column(col, justify="right")
    for _, row in opt_rows.head(15).iterrows():
        table.add_row(
            str(row["expiry"]),
            f"{row['strike']:.1f}",
            f"${row['exercise_edge_usd_per_contract']:.2f}",
            str(int(row["oi_before"])),
            str(int(row["oi_after"])),
            f"{row['missed_exercise_pct']:.1f}%",
            f"${row['dollars_left_on_table']:,.2f}",
        )
    console.print(table)
    console.print(
        f"[bold]Total ITM contracts flagged optimal to exercise: {len(opt_rows)} | "
        f"Estimated dollars left on the table: ${total_left:,.2f}[/bold]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
