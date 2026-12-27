#!/usr/bin/env python
"""Regenerate every canonical chart in figures/ from benchmarks/results/ and saved snapshots.

Automatically falls back to committed ``data/sample/`` on a fresh clone so ``make figures``
reproduces all charts offline in seconds.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from datetime import date
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from rich.console import Console

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from pricer import (  # noqa: E402
    PALETTE,
    _lattice,
    apply_plot_style,
    attach_implied_forwards,
    autodiff_greeks,
    clean_option_chain_with_log,
    compute_rolling_betas,
    dividends_between,
    estimate_implied_forwards,
    filter_first_of_month_roll_jumps,
    fit_svi_surface,
    implied_vol_cpp,
    list_snapshot_dates,
    load_dividend_schedule,
    load_snapshot,
    price_tree_torch,
    save_figure,
    svi_implied_vol,
)

console = Console()


def _hardware_footer() -> str:
    hw_path = REPO_ROOT / "HARDWARE.md"
    if not hw_path.exists():
        return "Hardware: see HARDWARE.md"
    txt = hw_path.read_text(encoding="utf-8")
    g_m = re.search(r"\*\*GPU\*\*\s*\|\s*([^|\n]+)", txt)
    c_m = re.search(r"\*\*CPU\*\*\s*\|\s*([^|\n]+)", txt)
    gpu = (g_m.group(1).strip() if g_m else "NVIDIA GPU").replace("`", "")
    cpu = (c_m.group(1).strip() if c_m else "CPU").replace("`", "")
    return f"Hardware (HARDWARE.md): GPU = {gpu} | CPU = {cpu} (6C/12T)"


def _resolve_dirs(data_dir: Path) -> tuple[Path, Path]:
    snap_root = data_dir if list_snapshot_dates(data_dir) else REPO_ROOT / "data" / "sample"
    hist_root = (
        data_dir / "history"
        if (data_dir / "history" / "gas_spread.parquet").exists()
        else REPO_ROOT / "data" / "sample" / "history"
    )
    return snap_root, hist_root


def plot_convergence_bs(figures_dir: Path) -> list[Path]:
    """Day 1: CRR vs Leisen-Reimer convergence to exact Black-Scholes."""
    steps = [25, 51, 101, 201, 401, 801, 1601]
    opt = _lattice.OptionSpec(105.0, 1.0, _lattice.OptionType.Call, _lattice.OptionStyle.European)
    mkt = _lattice.Market(100.0, 0.05, 0.01, 0.25)
    bs = _lattice.black_scholes_price(opt, mkt)
    err_crr = [
        abs(_lattice.price_tree(opt, mkt, [], _lattice.TreeConfig(n, _lattice.TreeMethod.CRR)) - bs)
        for n in steps
    ]
    err_lr = [
        abs(
            _lattice.price_tree(
                opt, mkt, [], _lattice.TreeConfig(n, _lattice.TreeMethod.LeisenReimer)
            )
            - bs
        )
        for n in steps
    ]
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    ax.loglog(steps, err_crr, marker="o", color=PALETTE["ung"], label="CRR ($O(1/N)$)")
    ax.loglog(steps, err_lr, marker="s", color=PALETTE["lng"], label="Leisen–Reimer ($O(1/N^2)$)")
    ax.axhline(0.01, color=PALETTE["muted"], linestyle=":", label="1 cent ($0.01)")
    ax.set_title("European Call Convergence to Exact Black–Scholes ($S=100, K=105, \\sigma=25\\%$)")
    ax.set_xlabel("Lattice Steps N")
    ax.set_ylabel("Absolute Pricing Error ($)")
    ax.legend(loc="lower left")
    return save_figure(fig, "convergence_bs", figures_dir=figures_dir)


def plot_gamma_smooth_max(figures_dir: Path) -> list[Path]:
    """Day 3: Second-order autograd gamma near boundary (hard vs smooth max) + price bias."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spot_grid = np.linspace(72.0, 120.0, 65, dtype=np.float64)
    spot_t = torch.as_tensor(spot_grid, device=device, dtype=torch.float64)
    hard_p = (
        price_tree_torch(
            spot_t, 108.0, 0.75, 0.055, 0.28, is_call=False, is_american=True, steps=120
        )
        .cpu()
        .numpy()
    )
    cpp_g = np.array(
        [
            _lattice.adjoint_gamma(
                _lattice.OptionSpec(
                    108.0, 0.75, _lattice.OptionType.Put, _lattice.OptionStyle.American
                ),
                _lattice.Market(float(s), 0.055, 0.0, 0.28),
                [],
                _lattice.TreeConfig(120, _lattice.TreeMethod.CRR),
                0.015,
            )
            for s in spot_grid
        ]
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6))
    cols = {
        0.0: PALETTE["spx"],
        0.01: PALETTE["lng"],
        0.05: PALETTE["ttf"],
        0.1: PALETTE["accent"],
    }
    for tau in (0.0, 0.01, 0.05, 0.1):
        res = autodiff_greeks(
            spot_t,
            108.0,
            0.75,
            0.055,
            0.28,
            is_call=False,
            is_american=True,
            steps=120,
            smooth_max_temp=tau,
            compute_gamma=True,
            gamma_mode="autograd",
        )
        lbl = "Hard max ($\\tau=0$)" if tau == 0.0 else f"Smooth max ($\\tau={tau}$)"
        ls = "--" if tau == 0.0 else "-"
        ax1.plot(spot_grid, res["gamma"].cpu().numpy(), label=lbl, color=cols[tau], linestyle=ls)
        ax2.plot(
            spot_grid,
            res["price"].cpu().numpy() - hard_p,
            label=lbl,
            color=cols[tau],
            linestyle=ls,
        )
    ax1.plot(
        spot_grid,
        cpp_g,
        label="C++ adjoint_gamma (FD of $\\Delta$)",
        color=PALETTE["ung"],
        linestyle=":",
        linewidth=2.2,
    )
    ax1.axvline(
        84.0, color=PALETTE["muted"], linestyle="-.", alpha=0.7, label="Boundary $S^*\\approx 84$"
    )
    ax1.set_title("Second-Order Autograd Gamma Near Exercise Boundary")
    ax1.set_xlabel("Spot Price ($)")
    ax1.set_ylabel("Gamma ($\\partial^2 V / \\partial S^2$)")
    ax1.legend(loc="upper right", fontsize=8.0)
    ax2.set_title("Smooth-Max Price Bias vs Hard Max ($V_\\tau - V_0$)")
    ax2.set_xlabel("Spot Price ($)")
    ax2.set_ylabel("Price Bias ($)")
    ax2.legend(loc="upper right", fontsize=8.0)
    fig.suptitle("American Put ($K=108, T=0.75, \\sigma=28\\%$): Smooth-Max Trade-off", y=1.02)
    fig.tight_layout()
    return save_figure(fig, "gamma_smooth_max", figures_dir=figures_dir)


def plot_dividend_sensitivity(figures_dir: Path) -> list[Path]:
    """Day 3: Cheniere call dividend sensitivity dV/dD vs days to next ex-date."""
    days = np.arange(1, 91, 1)
    mkt = _lattice.Market(220.0, 0.043, 0.0, 0.28)
    cfg = _lattice.TreeConfig(300, _lattice.TreeMethod.CRR)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), sharey=True)
    specs = [
        (240.0, "OTM ($K=240$)", PALETTE["spx"]),
        (220.0, "ATM ($K=220$)", PALETTE["lng"]),
        (195.0, "ITM ($K=195$)", PALETTE["ttf"]),
        (175.0, "Deep ITM ($K=175$)", PALETTE["ung"]),
    ]
    for ax, div_amt, title in [
        (ax1, 0.625, "Current Quarterly Dividend ($D = \\$0.625$)"),
        (ax2, 2.50, "Elevated Dividend Stress ($D = \\$2.50$, Active Early Exercise)"),
    ]:
        for k_val, lbl, col in specs:
            opt_a = _lattice.OptionSpec(
                k_val, 0.50, _lattice.OptionType.Call, _lattice.OptionStyle.American
            )
            opt_e = _lattice.OptionSpec(
                k_val, 0.50, _lattice.OptionType.Call, _lattice.OptionStyle.European
            )
            dv_a = [
                _lattice.price_adjoint_single(
                    opt_a, mkt, [_lattice.Dividend(float(d) / 365.0, div_amt)], cfg
                ).div_sensitivity
                for d in days
            ]
            ax.plot(days, dv_a, color=col, label=f"{lbl} (Amer)")
            if k_val == 175.0:
                dv_e = [
                    _lattice.price_adjoint_single(
                        opt_e, mkt, [_lattice.Dividend(float(d) / 365.0, div_amt)], cfg
                    ).div_sensitivity
                    for d in days
                ]
                ax.plot(days, dv_e, color=col, linestyle="--", alpha=0.65, label="Deep ITM (Euro)")
        ax.axhline(0.0, color=PALETTE["muted"], linestyle=":", linewidth=0.9)
        ax.set_title(title)
        ax.set_xlabel("Days to Next Ex-Dividend Date")
        ax.legend(loc="upper left", fontsize=8.0)
    ax1.set_ylabel("Dividend Sensitivity ($\\partial V / \\partial D$)")
    fig.suptitle("Cheniere (LNG) American Call Dividend Sensitivity vs Days to Ex-Date", y=1.02)
    fig.tight_layout()
    return save_figure(fig, "dividend_sensitivity", figures_dir=figures_dir)


def plot_speed_batch(results_dir: Path, figures_dir: Path, hw_footer: str) -> list[Path]:
    """Day 4: Options per second vs batch size across all 7 engines + steps sweep."""
    csv_path = results_dir / "speed.csv"
    if not csv_path.exists():
        return []
    speed = pd.read_csv(csv_path)
    batch_df = speed[speed["sweep"] == "batch_sweep"]
    steps_df = speed[speed["sweep"] == "steps_sweep"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))
    styles = [
        ("python_loop", "1. Python loop (lists)", PALETTE["muted"], "o", ":"),
        ("numpy_cpu", "2. NumPy CPU (fp64)", PALETTE["spx"], "s", "-."),
        ("cpp_1thread", "3. C++ 1 thread (fp64)", PALETTE["spy"], "^", "--"),
        ("cpp_openmp", "4. C++ OpenMP 12T (fp64)", PALETTE["lng"], "D", "-"),
        ("torch_cpu", "5. PyTorch CPU (fp64)", PALETTE["spread"], "v", "--"),
        ("torch_cuda_fp64", "6. PyTorch CUDA (fp64)", PALETTE["accent"], "P", "-"),
        ("torch_cuda_fp32", "7. PyTorch CUDA (fp32)", PALETTE["ung"], "*", "-"),
    ]
    for key, lbl, col, mk, ls in styles:
        s1 = batch_df[batch_df["implementation"] == key].sort_values("batch")
        if not s1.empty:
            ax1.loglog(
                s1["batch"], s1["options_per_second"], label=lbl, color=col, marker=mk, linestyle=ls
            )
        s2 = steps_df[steps_df["implementation"] == key].sort_values("N")
        if not s2.empty:
            ax2.loglog(
                s2["N"], s2["options_per_second"], label=lbl, color=col, marker=mk, linestyle=ls
            )

    ax1.axvline(1814, color=PALETTE["ung"], linestyle=":", linewidth=1.4)
    ax1.annotate(
        "CUDA fp32 > C++ 1T at B ≈ 1,814\n(L1-cached C++ 12T leads eager GPU\nby 1.9× at B = 100k)",
        xy=(1814, 5.8e3),
        xytext=(1.5, 1.2e4),
        arrowprops={"arrowstyle": "->", "color": PALETTE["ung"]},
        fontsize=7.8,
        fontweight="bold",
        color=PALETTE["ung"],
    )
    ax1.set_title("Throughput vs Batch Size (N = 500, All 7 Backends)")
    ax1.set_xlabel("Batch Size B (options)")
    ax1.set_ylabel("Options per Second (log scale)")
    ax1.legend(loc="lower right", fontsize=8.0)

    ax2.set_title("Throughput vs Time Steps N (B = 10,000)")
    ax2.set_xlabel("Binomial Tree Steps N")
    ax2.set_ylabel("Options per Second (log scale)")
    ax2.legend(loc="upper right", fontsize=8.0)

    fig.suptitle(
        "Plain 12-Thread C++ Beats Eager PyTorch GPU Up to 100,000 Options (L1 Cache vs VRAM)",
        y=1.01,
    )
    fig.text(0.5, -0.04, hw_footer, ha="center", fontsize=8.5, color=PALETTE["spx"])
    fig.tight_layout()
    return save_figure(fig, "speed_batch", figures_dir=figures_dir)


def plot_memory_checkpoint(results_dir: Path, figures_dir: Path, hw_footer: str) -> list[Path]:
    """Day 4: Peak GPU VRAM with/without checkpointing + max B x N in 12 GB VRAM."""
    m_path = results_dir / "memory.csv"
    l_path = results_dir / "memory_vram_limit.csv"
    if not m_path.exists():
        return []
    mem = pd.read_csv(m_path)
    has_lim = l_path.exists()
    fig, axes = plt.subplots(1, 2 if has_lim else 1, figsize=(12.6 if has_lim else 7.5, 4.8))
    ax1 = axes[0] if has_lim else axes

    sub = mem[mem["batch_size"] == mem["batch_size"].max()].sort_values("steps")
    ax1.plot(
        sub["steps"],
        sub["peak_mb_no_ckpt"],
        marker="o",
        color=PALETTE["ung"],
        label="No checkpoint",
    )
    ax1.plot(
        sub["steps"],
        sub["peak_mb_ckpt"],
        marker="s",
        color=PALETTE["ttf"],
        label="Checkpointed ($\\sqrt{N}$)",
    )
    ax1.axhline(
        12287.5, color=PALETTE["spx"], linestyle="--", alpha=0.6, label="RTX 3060 VRAM (12,288 MB)"
    )
    ax1.set_title(f"Peak GPU VRAM vs Steps (B = {int(mem['batch_size'].max()):,}, fp32)")
    ax1.set_xlabel("Tree Steps N")
    ax1.set_ylabel("Peak Allocated VRAM (MB)")
    ax1.legend(loc="upper left", fontsize=8.5)

    if has_lim:
        lim = pd.read_csv(l_path)
        ax2 = axes[1]
        modes = ["Standard\n(No Checkpoint)", "Checkpointed\n($\\sqrt{N}$ Blocks)"]
        max_m = [
            float(lim.loc[lim["mode"] == "no_checkpoint", "max_batch_x_n"].iloc[0]) / 1e6,
            float(lim.loc[lim["mode"] == "checkpointed", "max_batch_x_n"].iloc[0]) / 1e6,
        ]
        max_b = [
            int(lim.loc[lim["mode"] == "no_checkpoint", "max_batch"].iloc[0]),
            int(lim.loc[lim["mode"] == "checkpointed", "max_batch"].iloc[0]),
        ]
        bars = ax2.bar(modes, max_m, color=[PALETTE["ung"], PALETTE["ttf"]], width=0.52)
        for bar, bv, mv in zip(bars, max_b, max_m, strict=True):
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                mv + 0.8,
                f"B = {bv:,}\n({mv:.2f}M cells)",
                ha="center",
                va="bottom",
                fontsize=9.0,
                fontweight="bold",
            )
        ax2.set_ylim(0, max(max_m) * 1.22)
        ax2.set_title("Largest Autodiff Batch × N in 12 GB VRAM (N = 500)")
        ax2.set_ylabel("Max Batch × N (Millions)")

    fig.suptitle("PyTorch Autodiff GPU Memory Scaling & Checkpointing Capacity", y=1.02)
    fig.text(0.5, -0.05, hw_footer, ha="center", fontsize=8.5, color=PALETTE["spx"])
    fig.tight_layout()
    return save_figure(fig, "memory_checkpoint", figures_dir=figures_dir)


def plot_convergence_vol(results_dir: Path, figures_dir: Path, hw_footer: str) -> list[Path]:
    """Day 4: American-put convergence at 15%, 35%, and 75% volatility vs LR N=10,001."""
    c_path = results_dir / "convergence.csv"
    if not c_path.exists():
        return []
    conv = pd.read_csv(c_path)
    vols = sorted(conv["volatility"].unique())
    fig, axes = plt.subplots(1, len(vols), figsize=(13.2, 4.4), sharey=True)
    for ax, v in zip(axes, vols, strict=True):
        sub = conv[conv["volatility"] == v]
        regime = str(sub["regime"].iloc[0]) if "regime" in sub.columns else f"vol={v:.0%}"
        for mkey, mlbl, col, mk in (
            ("crr", "CRR", PALETTE["ung"], "o"),
            ("leisen_reimer", "Leisen–Reimer", PALETTE["lng"], "s"),
        ):
            s2 = sub[sub["method"] == mkey].sort_values("steps")
            ax.loglog(
                s2["steps"], s2["abs_error"].clip(lower=1e-8), label=mlbl, color=col, marker=mk
            )
        ax.axhline(0.01, color=PALETTE["muted"], linestyle=":", label="1 cent ($0.01)")
        ax.set_title(regime)
        ax.set_xlabel("Steps N")
        ax.legend(loc="lower left", fontsize=8.0)
    axes[0].set_ylabel("Absolute Error vs LR N=10,001 ($)")
    fig.suptitle(
        "American Put Convergence at Three Volatility Regimes (K=105, S=100, T=1y)", y=1.03
    )
    fig.text(0.5, -0.05, hw_footer, ha="center", fontsize=8.5, color=PALETTE["spx"])
    fig.tight_layout()
    return save_figure(fig, "convergence_vol", figures_dir=figures_dir)


def plot_gas_and_betas(hist_dir: Path, figures_dir: Path) -> list[Path]:
    """Day 5: Henry Hub, TTF (USD) & export spread since 2016 + 1-year rolling Cheniere betas."""
    sp_path = hist_dir / "gas_spread.parquet"
    lng_path = hist_dir / "prices" / "LNG.parquet"
    ng_path = hist_dir / "prices" / "NG_F.parquet"
    if not (sp_path.exists() and lng_path.exists() and ng_path.exists()):
        return []
    spread = pd.read_parquet(sp_path)
    lng = pd.read_parquet(lng_path)
    ng = pd.read_parquet(ng_path)
    for fr in (spread, lng, ng):
        fr["date"] = pd.to_datetime(fr["date"])
    sp_idx = spread.set_index("date").sort_index()
    ng_idx = ng[ng["date"] >= "2016-01-01"].set_index("date").sort_index()
    lng_idx = lng[lng["date"] >= "2016-01-01"].set_index("date").sort_index()

    saved: list[Path] = []
    fig1, (ax1, ax2) = plt.subplots(2, 1, figsize=(12.2, 6.6), sharex=True)
    ax1.plot(
        ng_idx.index, ng_idx["close"], color=PALETTE["ung"], label="Henry Hub (NG=F, USD/MMBtu)"
    )
    ax1.plot(
        sp_idx.index, sp_idx["ttf_usd_mmbtu"], color=PALETTE["ttf"], label="Dutch TTF (USD/MMBtu)"
    )
    ax1.set_title("US Henry Hub & European Dutch TTF Futures (USD/MMBtu)")
    ax1.set_ylabel("Price (USD / MMBtu)")
    ax1.legend(loc="upper left")

    ax2.fill_between(
        sp_idx.index, 0.0, sp_idx["export_spread_usd_mmbtu"], color=PALETTE["spread"], alpha=0.28
    )
    ax2.plot(
        sp_idx.index,
        sp_idx["export_spread_usd_mmbtu"],
        color=PALETTE["spread"],
        label="US–Europe Export Spread ($\\mathrm{TTF} - 1.15 \\times \\mathrm{HH}$)",
    )
    ax2.axhline(0.0, color=PALETTE["spx"], linestyle=":", linewidth=0.9)
    ax2.set_title("Cheniere Export Spread Proxy")
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Spread (USD / MMBtu)")
    ax2.legend(loc="upper left")
    fig1.tight_layout()
    saved.extend(save_figure(fig1, "gas_prices_spread", figures_dir=figures_dir))

    factors = pd.DataFrame(
        {
            "hh_ret": sp_idx["hh_derolled_return"],
            "ttf_ret": sp_idx["ttf_derolled_return"],
            "spread_chg": sp_idx["export_spread_usd_mmbtu"].diff(),
        }
    )
    win = 252 if len(factors.dropna()) >= 260 else max(30, len(factors.dropna()) // 3)
    betas = compute_rolling_betas(
        lng_idx["log_return"], factors, window=win, min_periods=max(15, win // 2)
    ).dropna(how="all")

    fig2, (bx1, bx2) = plt.subplots(2, 1, figsize=(12.2, 6.4), sharex=True)
    bx1.plot(betas.index, betas["beta_hh_ret"], color=PALETTE["ung"], label="Beta to Henry Hub")
    bx1.plot(betas.index, betas["beta_ttf_ret"], color=PALETTE["ttf"], label="Beta to Dutch TTF")
    bx1.axhline(0.0, color=PALETTE["muted"], linestyle=":", linewidth=1.0)
    bx1.set_title(f"Cheniere (LNG) Rolling {win}-Day Return Betas to US & European Gas")
    bx1.set_ylabel("OLS Beta")
    bx1.legend(loc="upper right")

    bx2.plot(
        betas.index,
        betas["beta_spread_chg"],
        color=PALETTE["spread"],
        label="Beta to Export Spread Change (per USD 1/MMBtu)",
    )
    bx2.axhline(0.0, color=PALETTE["muted"], linestyle=":", linewidth=1.0)
    bx2.set_title(f"Cheniere (LNG) Rolling {win}-Day Beta to Export Spread Changes")
    bx2.set_xlabel("Date")
    bx2.set_ylabel("OLS Beta")
    bx2.legend(loc="upper right")
    fig2.tight_layout()
    saved.extend(save_figure(fig2, "lng_betas", figures_dir=figures_dir))
    return saved


def plot_day6_results(
    snap_root: Path, hist_dir: Path, figures_dir: Path, results_dir: Path | None = None
) -> list[Path]:
    """Day 6: LNG early exercise premium & boundary, vol tracking, UNG term/smile, SPY/SPX check."""
    saved: list[Path] = []
    if not list_snapshot_dates(snap_root):
        return saved

    def _fit_ticker(sym: str, stem: str, *, is_amer: bool, has_divs: bool):
        raw, meta = load_snapshot(sym, data_dir=snap_root)
        val_date = date.fromisoformat(meta.snapshot_date)
        fwds = estimate_implied_forwards(raw, atm_band=0.15, max_rel_spread=0.50)
        raw_f = attach_implied_forwards(raw, fwds)
        cleaned, _ = clean_option_chain_with_log(
            raw_f,
            ticker=sym,
            snapshot_date=meta.snapshot_date,
            min_dte_days=7,
            max_rel_spread=0.50,
            far_strike_rel_spread=0.80,
            require_traded_today=(sym in {"SPY", "^SPX"}),
            keep_otm_band=True,
            otm_forward_band=0.05,
        )
        # Compact committed sample snapshots may hold only nearest expiries (< 7 DTE).
        if len(cleaned) < 6:
            cleaned, _ = clean_option_chain_with_log(
                raw_f,
                ticker=sym,
                snapshot_date=meta.snapshot_date,
                min_dte_days=1,
                max_rel_spread=0.80,
                far_strike_rel_spread=1.0,
                require_traded_today=False,
                keep_otm_band=False,
            )
        div_df = load_dividend_schedule(sym, data_dir=snap_root) if has_divs else None
        if div_df is None and has_divs:
            p = hist_dir / "dividends" / f"{stem}_schedule.parquet"
            if p.exists():
                div_df = pd.read_parquet(p)
        per_divs = (
            [
                dividends_between(div_df, val_date, date.fromisoformat(str(e)))
                for e in cleaned["expiry"]
            ]
            if (has_divs and div_df is not None)
            else None
        )
        q_arr = (
            np.zeros(len(cleaned))
            if has_divs
            else cleaned["implied_yield_q"].fillna(0.0).clip(-0.4, 0.2).to_numpy(dtype=np.float64)
        )
        cleaned["iv_model"] = implied_vol_cpp(
            cleaned["mid"].to_numpy(dtype=np.float64),
            cleaned["underlying_price"].to_numpy(dtype=np.float64),
            cleaned["strike"].to_numpy(dtype=np.float64),
            cleaned["time_to_expiry_years"].to_numpy(dtype=np.float64),
            cleaned["risk_free_rate_continuous"].fillna(0.043).to_numpy(dtype=np.float64),
            yields=q_arr,
            is_call=(cleaned["type"].str.lower() == "call").to_numpy(dtype=np.uint8),
            is_american=np.full(len(cleaned), 1 if is_amer else 0, dtype=np.uint8),
            per_option_dividends=per_divs,
            steps=201 if not is_amer else 200,
            method="lr" if not is_amer else "crr",
        )
        slices = fit_svi_surface(cleaned, iv_col="iv_model", min_points_per_expiry=4)
        return cleaned, fwds, slices, meta, div_df, val_date

    lng_c, _, lng_sl, lng_m, lng_div, val_date = _fit_ticker(
        "LNG", "LNG", is_amer=True, has_divs=True
    )
    ung_c, ung_fwds, ung_sl, _, _, _ = _fit_ticker("UNG", "UNG", is_amer=True, has_divs=False)
    spy_c, _, spy_sl, spy_m, spy_div, _ = _fit_ticker("SPY", "SPY", is_amer=True, has_divs=True)
    _, spx_fwds, spx_sl, _, _, _ = _fit_ticker("^SPX", "SPX", is_amer=False, has_divs=False)

    spot_lng = float(lng_m.spot)
    r_lng = float(lng_c["risk_free_rate_continuous"].dropna().iloc[0])
    next_ex = pd.to_datetime(
        lng_div[pd.to_datetime(lng_div["ex_date"]) > pd.Timestamp(val_date)]["ex_date"].iloc[0]
    ).date()
    sl_before = [s for s in lng_sl if date.fromisoformat(s.expiry) < next_ex]
    sl_after = [s for s in lng_sl if date.fromisoformat(s.expiry) > next_ex]

    # Chart 9: lng_exercise_premium.png
    fig_p, ax_p = plt.subplots(figsize=(8.4, 4.6))
    k_grid = np.linspace(0.70 * spot_lng, 1.15 * spot_lng, 46)
    cfg = _lattice.TreeConfig(400, _lattice.TreeMethod.CRR)
    picks = ([] if not sl_before else [("Before ex-date", sl_before[0])]) + (
        [("After 1st ex-date", sl_after[0])] if sl_after else []
    )
    if len(sl_after) > 1:
        picks.append(("Longest expiry", sl_after[-1]))
    cols = [PALETTE["muted"], PALETTE["lng"], PALETTE["ung"]]
    for i, (tag, sl) in enumerate(picks):
        divs_t = [
            _lattice.Dividend(t_ex, amt)
            for t_ex, amt in dividends_between(lng_div, val_date, date.fromisoformat(sl.expiry))
        ]
        fwd = (spot_lng - sum(d.amount * math.exp(-r_lng * d.t) for d in divs_t)) * math.exp(
            r_lng * sl.maturity
        )
        vols_k = svi_implied_vol(np.log(k_grid / fwd), sl)
        prem_c = []
        for kv, sv in zip(k_grid, vols_k, strict=True):
            mk = _lattice.Market(spot_lng, r_lng, 0.0, float(sv))
            pa = _lattice.price_tree(
                _lattice.OptionSpec(
                    float(kv), sl.maturity, _lattice.OptionType.Call, _lattice.OptionStyle.American
                ),
                mk,
                divs_t,
                cfg,
            )
            pe = _lattice.price_tree(
                _lattice.OptionSpec(
                    float(kv), sl.maturity, _lattice.OptionType.Call, _lattice.OptionStyle.European
                ),
                mk,
                divs_t,
                cfg,
            )
            prem_c.append((pa - pe) * 100.0)
        ax_p.plot(
            k_grid,
            prem_c,
            color=cols[i % len(cols)],
            label=f"{tag}: {sl.expiry} ({len(divs_t)} divs)",
        )
    ax_p.axvline(spot_lng, color=PALETTE["spx"], linestyle=":", label=f"Spot (${spot_lng:.2f})")
    ax_p.set_title(r"Exercising Early Pays Only for February Options (\$18–\$29 / Contract ITM)")
    ax_p.set_xlabel("Strike Price ($)")
    ax_p.set_ylabel("Early-Exercise Premium ($ per 100-share contract)")
    ax_p.legend(loc="upper right")
    saved.extend(save_figure(fig_p, "lng_exercise_premium", figures_dir=figures_dir))

    # Chart 10: lng_exercise_boundary.png
    if sl_after:
        post_sl = sl_after[0]
        divs_post = dividends_between(lng_div, val_date, date.fromisoformat(post_sl.expiry))
        t_ex1, d_amt1 = divs_post[0]
        rem_t1 = max(post_sl.maturity - t_ex1, 1e-4)
        atm_v = float(svi_implied_vol(np.array([0.0]), post_sl)[0])
        k_b = np.linspace(0.65 * spot_lng, 1.15 * spot_lng, 26)

        def _crit(kv: float, d_amt: float) -> float:
            lo_s, hi_s = kv + 1e-3, 6000.0

            def _adv(s_pre: float) -> float:
                c_c = _lattice.price_tree(
                    _lattice.OptionSpec(
                        kv, rem_t1, _lattice.OptionType.Call, _lattice.OptionStyle.American
                    ),
                    _lattice.Market(s_pre - d_amt, r_lng, 0.0, atm_v),
                    [],
                    _lattice.TreeConfig(200, _lattice.TreeMethod.CRR),
                )
                return (s_pre - kv) - c_c

            if _adv(hi_s) <= 0.0:
                return float("nan")
            for _ in range(40):
                ms = 0.5 * (lo_s + hi_s)
                if _adv(ms) > 0.0:
                    hi_s = ms
                else:
                    lo_s = ms
            return 0.5 * (lo_s + hi_s)

        fig_b, ax_b = plt.subplots(figsize=(8.4, 4.6))
        for ds, lbl, col in [
            (d_amt1, f"Current Q4 Div ($D=${d_amt1:.3f})", PALETTE["lng"]),
            (1.25, "2× Div Stress ($D=$1.25)", PALETTE["ttf"]),
            (2.50, "4× Div Stress ($D=$2.50)", PALETTE["ung"]),
        ]:
            ax_b.plot(k_b, [_crit(float(kv), ds) for kv in k_b], color=col, label=lbl)
        ax_b.plot(k_b, k_b, color=PALETTE["muted"], linestyle="--", label="45° line ($S^* = K$)")
        ax_b.axhline(
            spot_lng,
            color=PALETTE["spx"],
            linestyle=":",
            label=f"Current LNG Spot (${spot_lng:.2f})",
        )
        ax_b.set_title(
            f"Exercise Before {next_ex} Whenever Stock Sits Above $S^*$ (Exp {post_sl.expiry})"
        )
        ax_b.set_xlabel("Call Strike K ($)")
        ax_b.set_ylabel("Critical Stock Price $S^*$ ($)")
        ax_b.legend(loc="upper left", fontsize=8.5)
        saved.extend(save_figure(fig_b, "lng_exercise_boundary", figures_dir=figures_dir))

    # Chart 11: vol_tracking.png
    if (hist_dir / "gas_spread.parquet").exists() and (
        hist_dir / "prices" / "LNG.parquet"
    ).exists():
        sp = pd.read_parquet(hist_dir / "gas_spread.parquet")
        lng_h = pd.read_parquet(hist_dir / "prices" / "LNG.parquet")
        ng_h = pd.read_parquet(hist_dir / "prices" / "NG_F.parquet")
        for fr in (sp, lng_h, ng_h):
            fr["date"] = pd.to_datetime(fr["date"])
        sp_i = sp.set_index("date").sort_index()
        lng_i = lng_h.set_index("date").sort_index()
        ng_i = ng_h.set_index("date").sort_index()
        hh_f, _ = filter_first_of_month_roll_jumps(ng_i["log_return"], z_threshold=4.0)
        ttf_f, _ = filter_first_of_month_roll_jumps(
            sp_i["ttf_usd_mmbtu"].apply(np.log).diff(), z_threshold=4.0
        )

        sl_lng30 = min(lng_sl, key=lambda x: abs(x.maturity - 30.0 / 365.0)) if lng_sl else None
        sl_ung30 = min(ung_sl, key=lambda x: abs(x.maturity - 30.0 / 365.0)) if ung_sl else None
        lng_iv_v = (
            float(svi_implied_vol(np.array([0.0]), sl_lng30)[0]) * 100.0
            if sl_lng30 is not None
            else float(np.nanmedian(lng_c["iv_model"]) * 100.0)
        )
        ung_iv_v = (
            float(svi_implied_vol(np.array([0.0]), sl_ung30)[0]) * 100.0
            if sl_ung30 is not None
            else float(np.nanmedian(ung_c["iv_model"]) * 100.0)
        )
        labels = ["LNG 30d IV", "LNG 20d RV", "LNG 60d RV", "UNG 30d IV", "HH 20d RV", "TTF 20d RV"]
        vals = [
            lng_iv_v,
            float(lng_i["log_return"].rolling(20).std().iloc[-1] * math.sqrt(252) * 100.0),
            float(lng_i["log_return"].rolling(60).std().iloc[-1] * math.sqrt(252) * 100.0),
            ung_iv_v,
            float(hh_f.rolling(20, min_periods=10).std().iloc[-1] * math.sqrt(252) * 100.0),
            float(ttf_f.rolling(20, min_periods=10).std().iloc[-1] * math.sqrt(252) * 100.0),
        ]
        fac = pd.DataFrame(
            {
                "hh": sp_i["hh_derolled_return"],
                "ttf": sp_i["ttf_derolled_return"],
                "sp": sp_i["export_spread_usd_mmbtu"].diff(),
            }
        )
        win = 252 if len(fac.dropna()) >= 260 else max(30, len(fac.dropna()) // 3)
        b_last = (
            compute_rolling_betas(
                lng_i["log_return"], fac, window=win, min_periods=max(15, win // 2)
            )
            .dropna()
            .iloc[-1]
        )

        fig_v, (vx1, vx2) = plt.subplots(1, 2, figsize=(12.6, 4.6))
        vcols = [
            PALETTE["lng"],
            PALETTE["spy"],
            PALETTE["spy"],
            PALETTE["ung"],
            PALETTE["accent"],
            PALETTE["ttf"],
        ]
        bars = vx1.bar(range(len(labels)), vals, color=vcols, width=0.62)
        vx1.set_xticks(range(len(labels)))
        vx1.set_xticklabels(labels, rotation=20, ha="right", fontsize=8.5)
        for br, vl in zip(bars, vals, strict=True):
            vx1.text(
                br.get_x() + br.get_width() / 2,
                vl + 1.5,
                f"{vl:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
        vx1.set_ylim(0, max(vals) * 1.18)
        vx1.set_title("30-Day ATM Implied Vol vs Realised Gas Volatilities")
        vx1.set_ylabel("Annualised Volatility (%)")

        reg_csv = (
            results_dir / "gas_regressions_spy_controlled.csv" if results_dir is not None else None
        )
        if reg_csv is not None and reg_csv.exists():
            reg_df = pd.read_csv(reg_csv)
            sub_r = reg_df[
                (reg_df["horizon_days"] == 5) & (reg_df["sample"].str.contains("2022", na=False))
            ]
            if len(sub_r) >= 4:
                r2_l = ["Henry Hub\n(+ SPY)", "Dutch TTF\n(+ SPY)", "Export Spread\n(+ SPY)"]
                r2_v = [
                    float(
                        sub_r.loc[
                            sub_r["model"].str.contains("Henry Hub"),
                            "incremental_r2_above_spy_pct",
                        ].iloc[0]
                    ),
                    float(
                        sub_r.loc[
                            sub_r["model"].str.contains("Dutch TTF"),
                            "incremental_r2_above_spy_pct",
                        ].iloc[0]
                    ),
                    float(
                        sub_r.loc[
                            sub_r["model"].str.contains("Export Spread"),
                            "incremental_r2_above_spy_pct",
                        ].iloc[0]
                    ),
                ]
                b2 = vx2.bar(
                    r2_l,
                    r2_v,
                    color=[PALETTE["ung"], PALETTE["ttf"], PALETTE["spread"]],
                    width=0.52,
                )
                for br, vl in zip(b2, r2_v, strict=True):
                    vx2.text(
                        br.get_x() + br.get_width() / 2,
                        vl + 0.4,
                        f"+{vl:.2f}%",
                        ha="center",
                        va="bottom",
                        fontsize=9.0,
                        fontweight="bold",
                    )
                vx2.set_ylim(0, max(r2_v) * 1.28)
                vx2.set_title(
                    "5-Day Incremental $\\Delta R^2$ Above SPY (2022–2026, Timezone-Aligned)"
                )
                vx2.set_ylabel("Incremental $R^2$ Above SPY (%)")
            else:
                reg_csv = None

        if reg_csv is None or not reg_csv.exists():
            r2_l = ["Henry Hub\n(NG=F)", "Dutch TTF\n(TTF=F USD)", "US–Europe\nExport Spread"]
            r2_v = [
                float(b_last["r2_hh"]) * 100.0,
                float(b_last["r2_ttf"]) * 100.0,
                float(b_last["r2_sp"]) * 100.0,
            ]
            b2 = vx2.bar(
                r2_l,
                r2_v,
                color=[PALETTE["ung"], PALETTE["ttf"], PALETTE["spread"]],
                width=0.52,
            )
            for br, vl in zip(b2, r2_v, strict=True):
                vx2.text(
                    br.get_x() + br.get_width() / 2,
                    vl + 0.4,
                    f"{vl:.2f}%",
                    ha="center",
                    va="bottom",
                    fontsize=9.0,
                    fontweight="bold",
                )
            vx2.set_ylim(0, max(r2_v) * 1.25)
            vx2.set_title(f"Rolling {win}-Day $R^2$ of Cheniere (LNG) Daily Returns")
            vx2.set_ylabel("Explanatory Power $R^2$ (%)")
        fig_v.suptitle(
            "Cheniere Moves With European Gas, Not US Gas — Even After Controlling for SPY",
            y=1.02,
        )
        fig_v.tight_layout()
        saved.extend(save_figure(fig_v, "vol_tracking", figures_dir=figures_dir))

    # Chart 12: ung_term_smile.png
    if ung_sl and spy_sl:
        fig_u, (ux1, ux2) = plt.subplots(1, 2, figsize=(12.4, 4.6))
        ts_t = [s.maturity for s in ung_sl]
        ts_iv = [float(svi_implied_vol(np.array([0.0]), s)[0]) * 100.0 for s in ung_sl]
        ux1.plot(ts_t, ts_iv, marker="o", color=PALETTE["ung"], linewidth=2.2)
        ux1.set_title("UNG ATM Implied Vol Term Structure (Winter Peak → Summer Trough)")
        ux1.set_xlabel("Time to Expiry (years)")
        ux1.set_ylabel("ATM Implied Volatility (%)")

        u_mid = min(ung_sl, key=lambda s: abs(s.maturity - 0.25))
        s_mid = min(spy_sl, key=lambda s: abs(s.maturity - u_mid.maturity))
        z_g = np.linspace(-1.5, 1.5, 81)
        for lbl, sl, col in [
            (f"UNG ({u_mid.expiry}, T={u_mid.maturity:.2f}y)", u_mid, PALETTE["ung"]),
            (f"SPY ({s_mid.expiry}, T={s_mid.maturity:.2f}y)", s_mid, PALETTE["lng"]),
        ]:
            av = float(svi_implied_vol(np.array([0.0]), sl)[0])
            ux2.plot(
                z_g,
                svi_implied_vol(z_g * av * math.sqrt(sl.maturity), sl) / av,
                color=col,
                label=lbl,
            )
        ux2.axvline(0.0, color=PALETTE["muted"], linestyle=":", linewidth=1.0)
        ux2.axhline(1.0, color=PALETTE["muted"], linestyle=":", linewidth=1.0)
        ux2.set_title("Normalised Smile Overlay: UNG Upside Skew vs SPY")
        ux2.set_xlabel("Normalised Moneyness $k / (\\sigma_{\\mathrm{ATM}}\\sqrt{T})$")
        ux2.set_ylabel("Relative IV $\\sigma(k) / \\sigma_{\\mathrm{ATM}}$")
        ux2.legend(loc="upper center", fontsize=8.5)
        fig_u.suptitle("UNG Winter Gas Risk: Term Structure & Positive Upside Skew vs SPY", y=1.02)
        fig_u.tight_layout()
        saved.extend(save_figure(fig_u, "ung_term_smile", figures_dir=figures_dir))

    # Bonus validation chart: spy_spx_validation.png
    common = sorted(set(s.expiry for s in spy_sl).intersection(s.expiry for s in spx_sl))
    if common:
        fig_s, (sx1, sx2) = plt.subplots(1, 2, figsize=(12.4, 4.6))
        spot_spy = float(spy_m.spot)
        r_spy = float(spy_c["risk_free_rate_continuous"].dropna().iloc[0])
        m_g = np.linspace(0.82, 1.12, 41)
        vcols = [PALETTE["lng"], PALETTE["ttf"], PALETTE["ung"], PALETTE["spread"]]
        for i, exp in enumerate(common[:4]):
            sl_a = next(s for s in spy_sl if s.expiry == exp)
            sl_e = next(s for s in spx_sl if s.expiry == exp)
            divs_s = [
                _lattice.Dividend(t_ex, amt)
                for t_ex, amt in dividends_between(spy_div, val_date, date.fromisoformat(exp))
            ]
            pv_s = sum(d.amount * math.exp(-r_spy * d.t) for d in divs_s)
            fwd_s = (spot_spy - pv_s) * math.exp(r_spy * sl_a.maturity)
            lm_s = np.log((spot_spy * m_g) / fwd_s)
            iv_a = svi_implied_vol(lm_s, sl_a)
            iv_e = svi_implied_vol(lm_s, sl_e)
            prems = []
            for kv, sv in zip(spot_spy * m_g, iv_a, strict=True):
                pa = _lattice.price_tree(
                    _lattice.OptionSpec(
                        float(kv),
                        sl_a.maturity,
                        _lattice.OptionType.Put,
                        _lattice.OptionStyle.American,
                    ),
                    _lattice.Market(spot_spy, r_spy, 0.0, float(sv)),
                    divs_s,
                    _lattice.TreeConfig(301, _lattice.TreeMethod.CRR),
                )
                pe = _lattice.price_tree(
                    _lattice.OptionSpec(
                        float(kv),
                        sl_a.maturity,
                        _lattice.OptionType.Put,
                        _lattice.OptionStyle.European,
                    ),
                    _lattice.Market(spot_spy, r_spy, 0.0, float(sv)),
                    divs_s,
                    _lattice.TreeConfig(301, _lattice.TreeMethod.CRR),
                )
                prems.append((pa - pe) * 100.0)
            col = vcols[i % len(vcols)]
            sx1.plot(m_g, prems, color=col, label=f"{exp} (T={sl_a.maturity:.2f}y)")
            sx2.plot(m_g, iv_a * 100.0, color=col, label=f"SPY {exp}")
            sx2.plot(m_g, iv_e * 100.0, color=col, linestyle="--", label=f"^SPX {exp}")
        sx1.axvline(1.0, color=PALETTE["muted"], linestyle=":")
        sx1.set_title("SPY American Put Early-Exercise Premium (Amer − Euro)")
        sx1.set_xlabel("Moneyness K / S")
        sx1.set_ylabel("Early-Exercise Premium (cents)")
        sx1.legend(loc="upper left", fontsize=8.0)
        sx2.axvline(1.0, color=PALETTE["muted"], linestyle=":")
        sx2.set_title("Calibrated SVI Smiles: SPY (American) vs ^SPX (European)")
        sx2.set_xlabel("Moneyness K / S")
        sx2.set_ylabel("Implied Volatility (%)")
        sx2.legend(loc="upper right", fontsize=7.5, ncol=2)
        fig_s.suptitle(
            "Validation Pair — SPY (American) vs ^SPX (European) Same-Day Calibration", y=1.02
        )
        fig_s.tight_layout()
        saved.extend(save_figure(fig_s, "spy_spx_validation", figures_dir=figures_dir))

    return saved


def plot_hedging_backtest(results_dir: Path, figures_dir: Path) -> list[Path]:
    """Extension: Tree AAD vs Black-Scholes delta-hedging around Cheniere ex-dividend dates."""
    h_path = results_dir / "hedging_backtest_historical.csv"
    m_path = results_dir / "hedging_backtest_mc.csv"
    if not (h_path.exists() and m_path.exists()):
        return []
    hist = pd.read_csv(h_path)
    mc = pd.read_csv(m_path)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6))

    # Left panel: historical quarterly ex-dates where early exercise actually triggered
    ex_hist = hist[hist["exercised_early"].astype(bool)].copy()
    x_idx = np.arange(len(ex_hist))
    width = 0.36
    ax1.bar(
        x_idx - width / 2,
        ex_hist["abs_err_tree_usd"],
        width=width,
        color=PALETTE["lng"],
        label=f"Tree AAD (MAE ${ex_hist['abs_err_tree_usd'].mean():.2f})",
    )
    ax1.bar(
        x_idx + width / 2,
        ex_hist["abs_err_bs_usd"],
        width=width,
        color=PALETTE["ung"],
        label=f"Black–Scholes (MAE ${ex_hist['abs_err_bs_usd'].mean():.2f})",
    )
    ax1.set_xticks(x_idx)
    ax1.set_xticklabels(
        [str(d)[:7] for d in ex_hist["ex_date"]], rotation=25, ha="right", fontsize=8.5
    )
    ax1.set_title("Historical Ex-Date Early-Exercise Quarters (6 / 12, 2024–2026)")
    ax1.set_xlabel("Cheniere Ex-Dividend Quarter")
    ax1.set_ylabel("Absolute Hedging Error ($ / 100-share contract)")
    ax1.legend(loc="upper left", fontsize=8.5)

    # Right panel: 150 Monte Carlo Feb-2027 paths (exercised subset)
    mc_ex = mc[mc["exercised_early"].astype(bool)]
    lo = min(
        float(mc_ex["pnl_tree_usd_contract"].quantile(0.02)),
        float(mc_ex["pnl_bs_usd_contract"].quantile(0.02)),
    )
    hi = max(
        float(mc_ex["pnl_tree_usd_contract"].quantile(0.98)),
        float(mc_ex["pnl_bs_usd_contract"].quantile(0.98)),
    )
    bins = np.linspace(lo, hi, 24)
    ax2.hist(
        mc_ex["pnl_tree_usd_contract"],
        bins=bins,
        alpha=0.65,
        color=PALETTE["lng"],
        label=(
            f"Tree AAD (mean \\${mc_ex['pnl_tree_usd_contract'].mean():+.2f}, "
            f"MAE \\${mc_ex['abs_err_tree_usd'].mean():.2f})"
        ),
    )
    ax2.hist(
        mc_ex["pnl_bs_usd_contract"],
        bins=bins,
        alpha=0.50,
        color=PALETTE["ung"],
        label=(
            f"Black–Scholes (mean \\${mc_ex['pnl_bs_usd_contract'].mean():+.2f}, "
            f"MAE \\${mc_ex['abs_err_bs_usd'].mean():.2f})"
        ),
    )
    ax2.axvline(0.0, color=PALETTE["spx"], linestyle=":", linewidth=1.2)
    ax2.set_title(
        f"Monte Carlo Feb-2027 Early-Exercise Paths (n = {len(mc_ex)} / {len(mc)}, K = \\$280)"
    )
    ax2.set_xlabel("Short-Call Hedged P&L ($ per 100-share contract)")
    ax2.set_ylabel("Path Count")
    ax2.legend(loc="upper left", fontsize=8.0)

    fig.suptitle(
        "Tree AAD Delta-Hedging Tracks Early Exercise Cleanly Through Cheniere Ex-Dates",
        y=1.02,
    )
    fig.tight_layout()
    return save_figure(fig, "hedging_backtest", figures_dir=figures_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Regenerate every canonical chart in figures/.")
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "benchmarks" / "results")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--figures-dir", type=Path, default=REPO_ROOT / "figures")
    args = parser.parse_args(argv)

    apply_plot_style()
    hw_footer = _hardware_footer()
    snap_root, hist_dir = _resolve_dirs(args.data_dir)

    generated: list[Path] = []
    for builder in (
        lambda: plot_convergence_bs(args.figures_dir),
        lambda: plot_gamma_smooth_max(args.figures_dir),
        lambda: plot_dividend_sensitivity(args.figures_dir),
        lambda: plot_speed_batch(args.results_dir, args.figures_dir, hw_footer),
        lambda: plot_memory_checkpoint(args.results_dir, args.figures_dir, hw_footer),
        lambda: plot_convergence_vol(args.results_dir, args.figures_dir, hw_footer),
        lambda: plot_gas_and_betas(hist_dir, args.figures_dir),
        lambda: plot_day6_results(snap_root, hist_dir, args.figures_dir, args.results_dir),
        lambda: plot_hedging_backtest(args.results_dir, args.figures_dir),
    ):
        generated.extend(builder())

    console.print(f"[green]Generated {len(generated)} figure files in {args.figures_dir}:[/green]")
    for p in generated:
        console.print(f"  - {p.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
