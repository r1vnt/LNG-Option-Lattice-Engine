#!/usr/bin/env python
"""Regenerate every publication chart in figures/ from saved benchmark and market results."""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from rich.console import Console

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from pricer import _lattice  # noqa: E402
from pricer.collectors.schemas import ChainFilterConfig  # noqa: E402
from pricer.data import clean_option_chain, load_dividend_schedule, load_snapshot  # noqa: E402
from pricer.dividends import chain_dividend_schedules, dividends_between  # noqa: E402
from pricer.forward import attach_implied_forwards, estimate_implied_forwards  # noqa: E402
from pricer.gas import compute_rolling_betas  # noqa: E402
from pricer.implied_vol import implied_vol_cpp  # noqa: E402
from pricer.plots import PALETTE, apply_plot_style, save_figure  # noqa: E402
from pricer.surface import fit_svi_surface, svi_implied_vol  # noqa: E402

console = Console()


def plot_convergence(results_dir: Path, figures_dir: Path) -> list[Path]:
    """Chart 1: CRR vs Leisen-Reimer log-log convergence error across 3 volatility levels."""
    csv_path = results_dir / "convergence.csv"
    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path)
    vols = sorted(df["volatility"].unique())

    fig, axes = plt.subplots(1, len(vols), figsize=(12.5, 4.0), sharey=True)
    if len(vols) == 1:
        axes = [axes]

    for ax, sig in zip(axes, vols, strict=True):
        sub = df[df["volatility"] == sig]
        for method, label, color, marker in (
            ("crr", "CRR (O(1/N))", PALETTE["ung"], "o"),
            ("leisen_reimer", "Leisen–Reimer (O(1/N²))", PALETTE["lng"], "s"),
        ):
            m = sub[sub["method"] == method].sort_values("steps")
            ax.loglog(m["steps"], m["abs_error"], marker=marker, color=color, label=label)
        ax.set_title(f"σ = {sig:.0%}")
        ax.set_xlabel("Lattice Steps (N)")
        ax.grid(True, which="both", alpha=0.25)

    axes[0].set_ylabel("Absolute Error vs Black–Scholes ($)")
    axes[0].legend(loc="lower left")
    fig.suptitle("Binomial Tree Convergence Across Volatility Regimes", y=1.02)
    return save_figure(fig, "convergence_crr_vs_lr", figures_dir=figures_dir)


def plot_backend_scaling(results_dir: Path, figures_dir: Path) -> list[Path]:
    """Chart 2: Pricing throughput across 5 backends + C++ AAD vs FD vs Torch Autodiff Greeks."""
    t_path = results_dir / "timing.csv"
    g_path = results_dir / "greeks_timing.csv"
    if not t_path.exists():
        return []

    t_df = pd.read_csv(t_path)
    has_g = g_path.exists()
    fig, axes = plt.subplots(1, 2 if has_g else 1, figsize=(12.5 if has_g else 7.5, 4.6))
    ax1 = axes[0] if has_g else axes

    styles = [
        ("python_loop", "Python loop", PALETTE["muted"], "x", "--"),
        ("numpy_cpu", "NumPy CPU", PALETTE["accent"], "^", "-."),
        ("torch_cpu", "PyTorch CPU (fp64)", PALETTE["spy"], "v", "-"),
        ("torch_cuda_float64", "PyTorch CUDA (fp64)", PALETTE["spread"], "D", "-"),
        ("torch_cuda_float32", "PyTorch CUDA (fp32)", PALETTE["ttf"], "s", "-"),
        ("cpp_1thread", "C++ 1-thread", PALETTE["ung"], "o", "--"),
        ("cpp_openmp", "C++ OpenMP (12T)", PALETTE["lng"], "o", "-"),
    ]
    for key, label, color, marker, ls in styles:
        sub = t_df[t_df["backend"] == key].sort_values("batch_size")
        if sub.empty:
            continue
        ax1.loglog(
            sub["batch_size"],
            sub["us_per_option"],
            marker=marker,
            linestyle=ls,
            color=color,
            label=label,
        )
    ax1.set_title("Pricing Latency per Option (N=200 CRR Discrete-Div)")
    ax1.set_xlabel("Batch Size (Options)")
    ax1.set_ylabel("Latency (µs / option, lower is better)")
    ax1.legend(fontsize=8.5, loc="lower left")

    if has_g:
        g_df = pd.read_csv(g_path)
        ax2 = axes[1]
        g_styles = [
            ("cpp_fd_openmp", "C++ Central FD (OpenMP)", PALETTE["ung"], "^"),
            ("cpp_aad_openmp", "C++ Hand-Written AAD (OpenMP)", PALETTE["lng"], "o"),
            ("torch_autodiff_cpu_fp64", "PyTorch Autodiff CPU", PALETTE["spy"], "v"),
            ("torch_autodiff_cuda_fp32", "PyTorch Autodiff CUDA (fp32)", PALETTE["ttf"], "s"),
        ]
        for key, label, color, marker in g_styles:
            sub = g_df[g_df["method"] == key].sort_values("batch_size")
            if sub.empty:
                continue
            ax2.loglog(
                sub["batch_size"],
                sub["median_ms"],
                marker=marker,
                color=color,
                label=label,
            )
        ax2.set_title("Greeks Wall Time: AAD vs FD vs Autodiff (N=200)")
        ax2.set_xlabel("Batch Size (Options)")
        ax2.set_ylabel("Median Wall Time (ms)")
        ax2.legend(fontsize=8.5, loc="upper left")

    fig.tight_layout()
    return save_figure(fig, "backend_throughput_scaling", figures_dir=figures_dir)


def plot_gpu_memory(results_dir: Path, figures_dir: Path) -> list[Path]:
    """Chart 3: Peak GPU VRAM with and without sqrt(N) activation checkpointing."""
    m_path = results_dir / "memory.csv"
    if not m_path.exists():
        return []
    df = pd.read_csv(m_path)
    max_batch = int(df["batch_size"].max())
    sub = df[df["batch_size"] == max_batch].sort_values("steps")

    fig, ax = plt.subplots(figsize=(8.0, 4.5))
    x = np.arange(len(sub))
    width = 0.36
    ax.bar(
        x - width / 2,
        sub["peak_mb_no_ckpt"],
        width=width,
        color=PALETTE["ung"],
        label="Standard Autodiff (O(BN²))",
    )
    ax.bar(
        x + width / 2,
        sub["peak_mb_ckpt"],
        width=width,
        color=PALETTE["lng"],
        label="√N Checkpointed (O(BN√N))",
    )

    for idx, (_, row) in enumerate(sub.iterrows()):
        ax.text(
            idx + width / 2,
            float(row["peak_mb_ckpt"]) + 0.03 * float(sub["peak_mb_no_ckpt"].max()),
            f"{row['memory_reduction_x']:.1f}× less",
            ha="center",
            fontsize=9,
            fontweight="bold",
            color=PALETTE["lng"],
        )

    ax.set_xticks(x)
    ax.set_xticklabels([f"N = {int(n)}" for n in sub["steps"]])
    ax.set_ylabel("Peak GPU VRAM Allocated (MB)")
    ax.set_title(
        f"Autodiff Peak GPU Memory (Batch = {max_batch:,}, {sub['device'].iloc[0].upper()} "
        f"{sub['dtype'].iloc[0]})"
    )
    ax.legend()
    return save_figure(fig, "gpu_memory_checkpointing", figures_dir=figures_dir)


def plot_cheniere_early_exercise(results_dir: Path, figures_dir: Path) -> list[Path]:
    """Chart 4: Cheniere American call early-exercise premium & continuous-yield error."""
    div_path = results_dir / "dividend_approx_error.csv"
    if not div_path.exists():
        return []
    df = pd.read_csv(div_path)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))

    # Left panel: Early-exercise premium right before ex-date vs cash dividend size (strike=185)
    div_sizes = np.linspace(0.40, 4.00, 19)
    prems = []
    spot, strike, tte, r, vol = 220.0, 185.0, 0.20, 0.043, 0.28
    t_ex = 10.0 / 365.0
    cfg = _lattice.TreeConfig(400, _lattice.TreeMethod.CRR)
    opt_a = _lattice.OptionSpec(
        strike, tte, _lattice.OptionType.Call, _lattice.OptionStyle.American
    )
    opt_e = _lattice.OptionSpec(
        strike, tte, _lattice.OptionType.Call, _lattice.OptionStyle.European
    )
    mkt = _lattice.Market(spot, r, 0.0, vol)
    for d_amt in div_sizes:
        divs = [_lattice.Dividend(t_ex, float(d_amt))]
        prems.append(
            _lattice.price_tree(opt_a, mkt, divs, cfg) - _lattice.price_tree(opt_e, mkt, divs, cfg)
        )

    merton_thresh = strike * (1.0 - np.exp(-r * (tte - t_ex)))
    ax1.plot(
        div_sizes, prems, color=PALETTE["lng"], marker="o", markersize=4, label="Early-ex premium"
    )
    ax1.axvline(
        merton_thresh,
        color=PALETTE["accent"],
        linestyle="--",
        label=f"Merton threshold (${merton_thresh:.2f})",
    )
    ax1.axvline(0.625, color=PALETTE["ung"], linestyle=":", label="Cheniere Q4'26 div ($0.625)")
    ax1.set_xlabel("Quarterly Cash Dividend ($ / share)")
    ax1.set_ylabel("American − European Call Value ($)")
    ax1.set_title("Call Early-Exercise Premium (K=$185, 10d to Ex-Date)")
    ax1.legend(fontsize=8.5)

    # Right panel: Continuous-yield approximation error across maturities & moneyness
    for tte_val, color in (
        (0.10, PALETTE["ung"]),
        (0.25, PALETTE["accent"]),
        (0.50, PALETTE["ttf"]),
        (1.00, PALETTE["lng"]),
    ):
        sub = df[df["maturity"] == tte_val].sort_values("moneyness")
        ax2.plot(
            sub["moneyness"],
            sub["cont_approx_error_bps_spot"],
            marker="o",
            color=color,
            label=f"T = {tte_val:.2f} yr",
        )
    ax2.axhline(0.0, color=PALETTE["muted"], linewidth=1.0)
    ax2.set_xlabel("Moneyness (K / S)")
    ax2.set_ylabel("Continuous-Yield Error (bps of Spot)")
    ax2.set_title("Discrete Dividend vs Continuous-Yield Error (Cheniere)")
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    return save_figure(fig, "cheniere_early_exercise_boundary", figures_dir=figures_dir)


def plot_gas_spread_and_vol(data_dir: Path, figures_dir: Path) -> list[Path]:
    """Chart 5: Henry Hub, European TTF (USD/MMBtu), Export Spread, and Cheniere rolling betas."""
    hist_spread = data_dir / "history" / "gas_spread.parquet"
    fallback_spread = data_dir / "processed" / "gas_spread.parquet"
    spread_path = hist_spread if hist_spread.exists() else fallback_spread
    if not spread_path.exists():
        return []

    sp = pd.read_parquet(spread_path).sort_values("date")
    sp["date"] = pd.to_datetime(sp["date"])
    # Focus visual clarity on recent 2 years if 10y is loaded
    cutoff = sp["date"].max() - pd.Timedelta(days=730)
    recent = sp[sp["date"] >= cutoff].copy()

    lng_hist = data_dir / "history" / "prices" / "LNG.parquet"
    lng_raw = data_dir / "raw" / "prices" / "LNG.parquet"
    lng_path = lng_hist if lng_hist.exists() else lng_raw
    has_lng = lng_path.exists()

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.2), sharex=False)
    ax1, ax2 = axes

    ax1.plot(
        recent["date"], recent["ttf_usd_mmbtu"], color=PALETTE["ttf"], label="Dutch TTF ($/MMBtu)"
    )
    ax1.plot(
        recent["date"], recent["hh_usd_mmbtu"], color=PALETTE["ung"], label="Henry Hub ($/MMBtu)"
    )
    ax1.fill_between(
        recent["date"],
        recent["hh_cost_usd_mmbtu"],
        recent["ttf_usd_mmbtu"],
        alpha=0.14,
        color=PALETTE["spread"],
        label="Export Spread (TTF − 1.15×HH)",
    )
    ax1.set_ylabel("USD / MMBtu")
    ax1.set_title("US Henry Hub, European TTF (Converted), and Cheniere Export Spread Proxy")
    ax1.legend(loc="upper left", ncol=3, fontsize=9)

    if has_lng and len(recent) >= 80:
        lng_df = pd.read_parquet(lng_path).sort_values("date")
        lng_df["date"] = pd.to_datetime(lng_df["date"])
        lng_ret = lng_df.set_index("date")["log_return"]
        factors = recent.set_index("date")[["hh_derolled_return", "ttf_derolled_return"]].rename(
            columns={"hh_derolled_return": "HH", "ttf_derolled_return": "TTF"}
        )
        betas = compute_rolling_betas(lng_ret, factors, window=60).dropna()
        ax2.plot(
            betas.index,
            betas["beta_HH"],
            color=PALETTE["ung"],
            label="60d Beta to Henry Hub (de-rolled)",
        )
        ax2.plot(
            betas.index,
            betas["beta_TTF"],
            color=PALETTE["ttf"],
            label="60d Beta to Dutch TTF (de-rolled)",
        )
        ax2.axhline(0.0, color=PALETTE["muted"], linewidth=0.9)
        ax2.set_ylabel("60-Day Rolling Return Beta")
        ax2.set_title("Cheniere (LNG) Rolling Equity Exposure: Henry Hub vs European TTF")
        ax2.legend(loc="upper left")
    else:
        ax2.plot(
            recent["date"],
            recent["hh_realised_vol_20d"] * 100,
            color=PALETTE["ung"],
            label="Henry Hub 20d De-rolled RV (%)",
        )
        ax2.plot(
            recent["date"],
            recent["ttf_usd_realised_vol_20d"] * 100,
            color=PALETTE["ttf"],
            label="TTF 20d De-rolled RV (%)",
        )
        ax2.set_ylabel("Annualised Volatility (%)")
        ax2.set_title("Roll-Filtered 20-Day Realised Gas Volatility")
        ax2.legend(loc="upper left")

    fig.tight_layout()
    return save_figure(fig, "gas_spread_and_volatility", figures_dir=figures_dir)


def plot_option_smiles(data_dir: Path, figures_dir: Path) -> list[Path]:
    """Chart 6: Live snapshot implied-volatility smiles and SVI fits for LNG, UNG, SPY, ^SPX."""
    snap_root = data_dir / "snapshots"
    if not snap_root.exists() or not any(snap_root.iterdir()):
        return []

    tickers = [
        ("LNG", PALETTE["lng"], True),
        ("UNG", PALETTE["ung"], True),
        ("SPY", PALETTE["spy"], True),
        ("^SPX", PALETTE["spx"], False),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.5))
    plotted = 0

    for ax, (sym, color, is_amer) in zip(axes.ravel(), tickers, strict=True):
        try:
            raw, meta = load_snapshot(sym, data_dir=data_dir)
        except FileNotFoundError:
            ax.set_visible(False)
            continue

        val_date = date.fromisoformat(meta.snapshot_date)
        div_df = load_dividend_schedule(sym, data_dir=data_dir)
        all_divs = (
            dividends_between(div_df, val_date, val_date.replace(year=val_date.year + 3))
            if div_df is not None
            else None
        )
        clean = clean_option_chain(
            raw,
            filters=ChainFilterConfig(quote_filter_mode="arbitrage_clean", min_dte_days=1),
            dividends=all_divs,
        )
        if clean.empty:
            ax.set_title(f"{sym} (no clean quotes)")
            continue

        fwds = estimate_implied_forwards(clean)
        clean = attach_implied_forwards(clean, fwds)
        per_divs = chain_dividend_schedules(div_df, val_date, clean["expiry"].tolist())
        r_arr = clean["risk_free_rate_continuous"].fillna(0.0).to_numpy(dtype=np.float64)
        q_arr = np.zeros(len(clean)) if div_df is not None else clean["implied_yield_q"].to_numpy()
        ivs = implied_vol_cpp(
            clean["mid"].to_numpy(dtype=np.float64),
            clean["underlying_price"].to_numpy(dtype=np.float64),
            clean["strike"].to_numpy(dtype=np.float64),
            clean["time_to_expiry_years"].to_numpy(dtype=np.float64),
            r_arr,
            yields=q_arr,
            is_call=(clean["type"] == "call").to_numpy(dtype=np.uint8),
            is_american=np.full(len(clean), 1 if is_amer else 0, dtype=np.uint8),
            per_option_dividends=per_divs,
            steps=150,
        )
        clean["iv_model"] = ivs
        svi_slices = fit_svi_surface(clean, iv_col="iv_model", min_points_per_expiry=4)

        # Plot farthest available expiry for clearest smile
        exp = sorted(clean["expiry"].unique())[-1]
        sub = clean[(clean["expiry"] == exp) & clean["iv_model"].notna()]
        ax.scatter(
            sub["log_forward_moneyness"],
            sub["iv_model"] * 100,
            s=24,
            alpha=0.75,
            color=color,
            label=f"Market IV ({exp})",
        )
        matching_svi = [s for s in svi_slices if s.expiry == exp]
        if matching_svi:
            k_line = np.linspace(
                float(sub["log_forward_moneyness"].min()),
                float(sub["log_forward_moneyness"].max()),
                80,
            )
            ax.plot(
                k_line,
                svi_implied_vol(k_line, matching_svi[0]) * 100,
                color=PALETTE["accent"],
                linewidth=2.0,
                label=f"SVI fit (RMSE {matching_svi[0].rmse_vol * 100:.1f}%)",
            )
        ax.set_title(f"{sym} ({meta.snapshot_date}, spot={meta.spot:.2f})")
        ax.set_xlabel("Log-Forward Moneyness ln(K/F)")
        ax.set_ylabel("Implied Volatility (%)")
        ax.legend(fontsize=8.5)
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        return []
    fig.suptitle("Captured Option Implied Volatility Smiles & No-Arbitrage SVI Fits", y=1.01)
    fig.tight_layout()
    return save_figure(fig, "option_smiles_and_carry", figures_dir=figures_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Regenerate every chart in figures/.")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "benchmarks" / "results")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--figures-dir", type=Path, default=REPO_ROOT / "figures")
    args = parser.parse_args(argv)

    apply_plot_style()
    generated: list[Path] = []
    for builder in (
        lambda: plot_convergence(args.results_dir, args.figures_dir),
        lambda: plot_backend_scaling(args.results_dir, args.figures_dir),
        lambda: plot_gpu_memory(args.results_dir, args.figures_dir),
        lambda: plot_cheniere_early_exercise(args.results_dir, args.figures_dir),
        lambda: plot_gas_spread_and_vol(args.data_dir, args.figures_dir),
        lambda: plot_option_smiles(args.data_dir, args.figures_dir),
    ):
        generated.extend(builder())

    console.print(f"[green]Generated {len(generated)} figure files in {args.figures_dir}:[/green]")
    for p in generated:
        console.print(f"  - {p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
