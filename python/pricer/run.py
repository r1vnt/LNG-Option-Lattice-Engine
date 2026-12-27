"""CLI entry point: ``python -m pricer.run --ticker LNG --device cuda``."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from rich.console import Console
from rich.table import Table

from pricer.calibrate import calibrate_nelder_mead_cpp, calibrate_torch_adam_lbfgs
from pricer.config import RuntimeConfig
from pricer.data import (
    clean_option_chain,
    list_snapshot_dates,
    load_dividend_schedule,
    load_snapshot,
)
from pricer.dividends import chain_dividend_schedules, dividends_between
from pricer.forward import attach_implied_forwards, estimate_implied_forwards
from pricer.implied_vol import implied_vol_cpp, implied_vol_torch
from pricer.plots import PALETTE, apply_plot_style, save_figure
from pricer.surface import fit_svi_surface, svi_implied_vol
from pricer.underlying import load_underlyings

console = Console()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m pricer.run",
        description="Price, invert implied vols, fit SVI, and calibrate an option chain snapshot.",
    )
    parser.add_argument(
        "--ticker", required=True, help="Ticker symbol or stem (e.g. LNG, UNG, SPY, ^SPX)."
    )
    parser.add_argument(
        "--date",
        "--snapshot-date",
        dest="snapshot_date",
        default=None,
        help="Snapshot date YYYY-MM-DD (default: latest).",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("figures"),
        help="Directory for saved smile chart and fit summary CSV.",
    )
    parser.add_argument(
        "--device", default="auto", choices=["auto", "cuda", "cpu"], help="Torch compute device."
    )
    parser.add_argument(
        "--dtype", default=None, choices=["float64", "float32"], help="Override config dtype."
    )
    parser.add_argument("--steps", type=int, default=None, help="Override binomial tree steps N.")
    parser.add_argument(
        "--method", default=None, choices=["crr", "lr"], help="Override binomial scheme."
    )
    parser.add_argument(
        "--quote-filter",
        default="arbitrage_clean",
        choices=["traded_today", "arbitrage_clean", "none"],
        help="Chain cleaning mode (default: arbitrage_clean).",
    )
    parser.add_argument(
        "--engine", default="torch", choices=["torch", "cpp"], help="IV inversion backend."
    )
    parser.add_argument(
        "--calibrate", action="store_true", help="Run Adam->L-BFGS vs C++ Nelder-Mead calibration."
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to config/model.yaml.")
    parser.add_argument("--data-dir", type=Path, default=None, help="Override data directory.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rt = RuntimeConfig.load(args.config, device=args.device, dtype=args.dtype)
    registry = load_underlyings()
    underlying = registry.get(args.ticker)

    data_dir = Path(args.data_dir) if args.data_dir is not None else Path(rt.collection.data_dir)
    if args.data_dir is None and not list_snapshot_dates(data_dir):
        sample_dir = Path("data/sample")
        if list_snapshot_dates(sample_dir):
            console.print(
                "[dim]No local snapshots in data/snapshots/; falling back to committed "
                "data/sample/[/dim]"
            )
            data_dir = sample_dir
    steps = args.steps or rt.tree.steps
    method = args.method or rt.tree.method

    raw_chain, meta = load_snapshot(underlying.symbol, args.snapshot_date, data_dir=data_dir)
    div_sched_df = load_dividend_schedule(underlying.symbol, data_dir=data_dir)
    if div_sched_df is None and underlying.has_dividends:
        alt_div = data_dir / "history" / "dividends" / f"{underlying.file_stem}_schedule.parquet"
        if alt_div.exists():
            div_sched_df = pd.read_parquet(alt_div)
    val_date = date.fromisoformat(meta.snapshot_date)

    # Extract full-horizon dividends for hygiene parity check
    all_divs = (
        dividends_between(div_sched_df, val_date, val_date.replace(year=val_date.year + 3))
        if div_sched_df is not None
        else None
    )

    filters = rt.chain_filters.model_copy(update={"quote_filter_mode": args.quote_filter})
    clean = clean_option_chain(raw_chain, filters=filters, dividends=all_divs)
    if clean.empty:
        console.print(
            f"[yellow]No contracts survived filter={args.quote_filter!r} for {underlying.symbol} "
            f"on {meta.snapshot_date} (raw={len(raw_chain)}). "
            "Try --quote-filter arbitrage_clean or none.[/yellow]"
        )
        return 1

    forwards = estimate_implied_forwards(clean)
    clean = attach_implied_forwards(clean, forwards)

    per_opt_divs = chain_dividend_schedules(div_sched_df, val_date, clean["expiry"].tolist())
    mid_np = clean["mid"].to_numpy(dtype=np.float64, copy=True)
    spot_np = clean["underlying_price"].to_numpy(dtype=np.float64, copy=True)
    strike_np = clean["strike"].to_numpy(dtype=np.float64, copy=True)
    tte_np = clean["time_to_expiry_years"].to_numpy(dtype=np.float64, copy=True)
    r_arr = clean["risk_free_rate_continuous"].fillna(0.0).to_numpy(dtype=np.float64, copy=True)
    q_arr = (
        np.zeros(len(clean), dtype=np.float64)
        if underlying.has_dividends
        else clean["implied_yield_q"].to_numpy(dtype=np.float64, copy=True)
    )
    is_call_arr = (clean["type"] == "call").to_numpy(dtype=np.uint8, copy=True)
    is_amer_arr = np.full(len(clean), 1 if underlying.is_american else 0, dtype=np.uint8)

    if args.engine == "cpp":
        ivs = implied_vol_cpp(
            mid_np,
            spot_np,
            strike_np,
            tte_np,
            r_arr,
            yields=q_arr,
            is_call=is_call_arr,
            is_american=is_amer_arr,
            per_option_dividends=per_opt_divs,
            steps=steps,
            method=method,
        )
    else:
        ivs = (
            implied_vol_torch(
                torch.as_tensor(mid_np, device=rt.device, dtype=rt.dtype),
                torch.as_tensor(spot_np, device=rt.device, dtype=rt.dtype),
                torch.as_tensor(strike_np, device=rt.device, dtype=rt.dtype),
                torch.as_tensor(tte_np, device=rt.device, dtype=rt.dtype),
                torch.as_tensor(r_arr, device=rt.device, dtype=rt.dtype),
                yields=torch.as_tensor(q_arr, device=rt.device, dtype=rt.dtype),
                is_call=torch.as_tensor(is_call_arr.astype(bool), device=rt.device),
                is_american=torch.as_tensor(is_amer_arr.astype(bool), device=rt.device),
                per_option_dividends=per_opt_divs,
                steps=steps,
                method=method,
            )
            .cpu()
            .numpy()
        )

    clean["iv_model"] = ivs
    svi_slices = fit_svi_surface(clean, iv_col="iv_model")

    console.print(
        f"[bold cyan]{underlying.symbol}[/bold cyan] ({underlying.name}) | "
        f"date={meta.snapshot_date} | spot={meta.spot:.2f} | "
        f"style={underlying.exercise_style.value} | "
        f"device={rt.device} | dtype={rt.dtype} | engine={args.engine} | steps={steps}"
    )

    summary = Table(title="Per-Expiry Implied Forward, Carry & SVI Fit")
    summary.add_column("Expiry", style="cyan")
    summary.add_column("T (yr)", justify="right")
    summary.add_column("Contracts", justify="right")
    summary.add_column("ATM IV", justify="right")
    summary.add_column("Forward", justify="right")
    summary.add_column("Implied q", justify="right")
    summary.add_column("SVI RMSE", justify="right")

    fwd_map = {row["expiry"]: row for _, row in forwards.iterrows()}
    svi_map = {s.expiry: s for s in svi_slices}

    for exp, grp in clean.groupby("expiry"):
        tte = float(grp["time_to_expiry_years"].iloc[0])
        atm_idx = (grp["strike"] - meta.spot).abs().idxmin()
        atm_iv = grp.loc[atm_idx, "iv_model"]
        f_row = fwd_map.get(str(exp))
        s_fit = svi_map.get(str(exp))
        summary.add_row(
            str(exp),
            f"{tte:.3f}",
            str(len(grp)),
            f"{atm_iv * 100:.2f}%" if np.isfinite(atm_iv) else "—",
            f"{f_row['forward']:.2f}" if f_row is not None else "—",
            f"{f_row['implied_yield_q'] * 100:+.2f}%" if f_row is not None else "—",
            f"{s_fit.rmse_vol * 100:.2f}%" if s_fit is not None else "—",
        )
    console.print(summary)

    if args.calibrate:
        fit_q = not underlying.has_dividends
        w_np = clean["calibration_weight"].fillna(1.0).to_numpy(dtype=np.float64, copy=True)
        torch_res = calibrate_torch_adam_lbfgs(
            torch.as_tensor(mid_np, device=rt.device, dtype=rt.dtype),
            torch.as_tensor(spot_np, device=rt.device, dtype=rt.dtype),
            torch.as_tensor(strike_np, device=rt.device, dtype=rt.dtype),
            torch.as_tensor(tte_np, device=rt.device, dtype=rt.dtype),
            torch.as_tensor(r_arr, device=rt.device, dtype=rt.dtype),
            is_call=torch.as_tensor(is_call_arr.astype(bool), device=rt.device),
            is_american=torch.as_tensor(is_amer_arr.astype(bool), device=rt.device),
            per_option_dividends=per_opt_divs,
            weights=torch.as_tensor(w_np, device=rt.device, dtype=rt.dtype),
            steps=steps,
            tree_method=method,
            smooth_max_temp=rt.tree.smooth_max_temperature,
            fit_yield_q=fit_q,
        )
        cpp_res = calibrate_nelder_mead_cpp(
            mid_np,
            spot_np,
            strike_np,
            tte_np,
            r_arr,
            is_call=is_call_arr,
            is_american=is_amer_arr,
            per_option_dividends=per_opt_divs,
            weights=w_np,
            steps=steps,
            tree_method=method,
            fit_yield_q=fit_q,
        )
        cal_table = Table(title="Calibration Benchmark: Torch (Adam->L-BFGS) vs C++ (Nelder-Mead)")
        cal_table.add_column("Method", style="bold")
        cal_table.add_column("Sigma", justify="right")
        cal_table.add_column("Yield q", justify="right")
        cal_table.add_column("Price RMSE", justify="right")
        cal_table.add_column("Time (ms)", justify="right")
        cal_table.add_column("Iters", justify="right")
        for res in (torch_res, cpp_res):
            cal_table.add_row(
                res.method,
                f"{res.volatility * 100:.2f}%",
                f"{res.yield_q * 100:+.2f}%",
                f"{res.rmse_price:.4f}",
                f"{res.elapsed_ms:.1f}",
                str(res.iterations),
            )
        console.print(cal_table)

    # Save fit summary CSV and smile chart to figures_dir
    if svi_slices:
        args.figures_dir.mkdir(parents=True, exist_ok=True)
        stem = f"{underlying.file_stem}_{meta.snapshot_date}"
        pd.DataFrame([asdict(s) for s in svi_slices]).to_csv(
            args.figures_dir / f"{stem}_svi_fit.csv", index=False
        )
        apply_plot_style()
        fig, ax = plt.subplots(figsize=(8.0, 4.5))
        colors = [PALETTE["lng"], PALETTE["ttf"], PALETTE["ung"], PALETTE["spread"], PALETTE["spy"]]
        for idx, sl in enumerate(svi_slices[:5]):
            col = colors[idx % len(colors)]
            sub = clean[clean["expiry"] == sl.expiry].dropna(subset=["iv_model"])
            ax.scatter(
                sub["log_forward_moneyness"],
                sub["iv_model"] * 100.0,
                color=col,
                s=22,
                alpha=0.75,
            )
            k_line = np.linspace(
                float(sub["log_forward_moneyness"].min()),
                float(sub["log_forward_moneyness"].max()),
                80,
            )
            ax.plot(
                k_line,
                svi_implied_vol(k_line, sl) * 100.0,
                color=col,
                linewidth=1.8,
                label=f"{sl.expiry} (T={sl.maturity:.2f}y, RMSE={sl.rmse_vol * 100:.2f}%)",
            )
        ax.set_title(f"{underlying.symbol} Calibrated SVI Smiles ({meta.snapshot_date})")
        ax.set_xlabel("Log-Forward Moneyness ln(K / F)")
        ax.set_ylabel("Implied Volatility (%)")
        ax.legend(loc="best", fontsize=8.0)
        save_figure(
            fig, f"{stem}_smile", figures_dir=args.figures_dir, formats=("png",), close=True
        )
        console.print(
            f"[green]Saved {args.figures_dir / (stem + '_smile.png')} and "
            f"{args.figures_dir / (stem + '_svi_fit.csv')}[/green]"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
