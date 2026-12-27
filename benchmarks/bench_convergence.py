#!/usr/bin/env python
"""Day 4 Convergence (American puts vs LR N=10,001) & Cheniere discrete-vs-continuous error.

Outputs:
  - benchmarks/results/convergence.csv
  - benchmarks/results/dividend_approx_error.csv
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

from pricer import _lattice

console = Console()
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def run_convergence_study(
    step_grid: list[int],
    vols: list[float],
    output_path: Path,
    *,
    ref_steps: int = 10_001,
) -> pd.DataFrame:
    """Measure CRR & Leisen-Reimer error for American puts against LR N=10,001 at 3 vol levels.

    Default volatilities represent the three regimes of the project:
      - 15% (SPY-like equity index)
      - 35% (LNG-like Cheniere Energy)
      - 75% (UNG-like natural gas ETF)
    """
    rows: list[dict[str, object]] = []
    spot, strike, tte, r, q = 100.0, 105.0, 1.0, 0.045, 0.0
    regime_map = {0.15: "SPY-like (15%)", 0.35: "LNG-like (35%)", 0.75: "UNG-like (75%)"}

    for sig in vols:
        opt = _lattice.OptionSpec(
            strike, tte, _lattice.OptionType.Put, _lattice.OptionStyle.American
        )
        mkt = _lattice.Market(spot, r, q, sig)
        ref_price = _lattice.price_tree(
            opt, mkt, [], _lattice.TreeConfig(ref_steps, _lattice.TreeMethod.LeisenReimer)
        )
        regime = regime_map.get(round(sig, 2), f"sigma={sig:.0%}")

        for n in step_grid:
            for method_name, method_enum in (
                ("crr", _lattice.TreeMethod.CRR),
                ("leisen_reimer", _lattice.TreeMethod.LeisenReimer),
            ):
                p_tree = _lattice.price_tree(opt, mkt, [], _lattice.TreeConfig(n, method_enum))
                abs_err = abs(p_tree - ref_price)
                rows.append(
                    {
                        "volatility": sig,
                        "regime": regime,
                        "method": method_name,
                        "steps": n,
                        "ref_steps": ref_steps,
                        "ref_price": ref_price,
                        "tree_price": p_tree,
                        "abs_error": abs_err,
                        "abs_error_cents": abs_err * 100.0,
                        "rel_error_bps": 1e4 * abs_err / max(ref_price, 1e-12),
                    }
                )

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def run_dividend_approximation_study(
    output_path: Path,
    *,
    spot: float = 220.0,
    rate: float = 0.043,
    vol: float = 0.28,
    quarterly_div: float = 0.625,
    steps: int = 801,
) -> pd.DataFrame:
    """Compare American escrowed discrete-dividend pricing vs continuous-yield approximation.

    Records errors in dollars and cents across strikes and maturities.
    """
    rows: list[dict[str, object]] = []
    # Quarterly Cheniere ex-dividend schedule over 1 year (first ex-date 10 days away)
    all_divs = [
        _lattice.Dividend(10.0 / 365.0, quarterly_div),
        _lattice.Dividend(101.0 / 365.0, quarterly_div),
        _lattice.Dividend(192.0 / 365.0, quarterly_div),
        _lattice.Dividend(283.0 / 365.0, quarterly_div),
    ]
    cfg = _lattice.TreeConfig(steps, _lattice.TreeMethod.CRR)

    for tte in (0.10, 0.25, 0.50, 1.00):
        active_divs = [d for d in all_divs if d.t <= tte]
        pv_d = sum(d.amount * math.exp(-rate * d.t) for d in active_divs)
        q_equiv = -math.log((spot - pv_d) / spot) / tte if pv_d > 0.0 else 0.0

        for moneyness in (0.85, 0.90, 0.95, 1.00, 1.05, 1.10):
            strike = round(spot * moneyness, 2)
            opt_amer = _lattice.OptionSpec(
                strike, tte, _lattice.OptionType.Call, _lattice.OptionStyle.American
            )
            opt_euro = _lattice.OptionSpec(
                strike, tte, _lattice.OptionType.Call, _lattice.OptionStyle.European
            )
            mkt_disc = _lattice.Market(spot, rate, 0.0, vol)
            mkt_cont = _lattice.Market(spot, rate, q_equiv, vol)

            p_amer_disc = _lattice.price_tree(opt_amer, mkt_disc, active_divs, cfg)
            p_euro_disc = _lattice.price_tree(opt_euro, mkt_disc, active_divs, cfg)
            p_amer_cont = _lattice.price_tree(opt_amer, mkt_cont, [], cfg)

            early_ex_prem = p_amer_disc - p_euro_disc
            approx_err = p_amer_cont - p_amer_disc

            rows.append(
                {
                    "spot": spot,
                    "strike": strike,
                    "moneyness": moneyness,
                    "maturity": tte,
                    "n_dividends": len(active_divs),
                    "pv_dividends": pv_d,
                    "q_equiv": q_equiv,
                    "euro_discrete": p_euro_disc,
                    "amer_discrete": p_amer_disc,
                    "amer_continuous": p_amer_cont,
                    "early_exercise_premium": early_ex_prem,
                    "early_exercise_premium_cents": early_ex_prem * 100.0,
                    "cont_approx_error": approx_err,
                    "cont_approx_error_cents": approx_err * 100.0,
                    "cont_approx_error_bps_spot": 1e4 * approx_err / spot,
                }
            )

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run American-put convergence (vs LR N=10,001) and dividend error study."
    )
    parser.add_argument("--steps", type=int, nargs="+", default=[25, 51, 101, 201, 401, 801, 1601])
    parser.add_argument("--vols", type=float, nargs="+", default=[0.15, 0.35, 0.75])
    parser.add_argument("--ref-steps", type=int, default=10_001)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    conv_df = run_convergence_study(
        args.steps, args.vols, args.results_dir / "convergence.csv", ref_steps=args.ref_steps
    )
    div_df = run_dividend_approximation_study(args.results_dir / "dividend_approx_error.csv")

    t1 = Table(title=f"American Put Convergence vs LR N={args.ref_steps:,} (vol=35%, LNG-like)")
    t1.add_column("Steps", justify="right")
    t1.add_column("CRR Abs Err ($)", justify="right")
    t1.add_column("LR Abs Err ($)", justify="right", style="green")
    sub = conv_df[conv_df["volatility"] == args.vols[1]]
    for n in args.steps:
        crr_e = float(sub[(sub["steps"] == n) & (sub["method"] == "crr")]["abs_error"].iloc[0])
        lr_e = float(
            sub[(sub["steps"] == n) & (sub["method"] == "leisen_reimer")]["abs_error"].iloc[0]
        )
        t1.add_row(str(n), f"{crr_e:.6f}", f"{lr_e:.6f}")
    console.print(t1)

    t2 = Table(title="Cheniere Call: Discrete Early Exercise vs Continuous-Yield Error (cents)")
    t2.add_column("T", justify="right")
    t2.add_column("K/S", justify="right")
    t2.add_column("Amer Disc ($)", justify="right")
    t2.add_column("Early-Ex (¢)", justify="right", style="cyan")
    t2.add_column("Cont Err (¢)", justify="right", style="yellow")
    for _, row in div_df[div_df["maturity"].isin([0.10, 0.25, 0.50, 1.00])].iterrows():
        if row["moneyness"] in (0.85, 0.95, 1.00, 1.10):
            t2.add_row(
                f"{row['maturity']:.2f}",
                f"{row['moneyness']:.2f}",
                f"{row['amer_discrete']:.4f}",
                f"{row['early_exercise_premium_cents']:+.2f}",
                f"{row['cont_approx_error_cents']:+.2f}",
            )
    console.print(t2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
