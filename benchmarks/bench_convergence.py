#!/usr/bin/env python
"""Convergence vs steps (3 vol levels) and escrowed discrete-dividend vs continuous-yield error.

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
) -> pd.DataFrame:
    """Measure CRR & Leisen-Reimer pricing error against exact Black-Scholes across 3 vol levels."""
    rows: list[dict[str, object]] = []
    spot, strike, tte, r, q = 220.0, 225.0, 1.0, 0.043, 0.0

    for sig in vols:
        opt = _lattice.OptionSpec(
            strike, tte, _lattice.OptionType.Call, _lattice.OptionStyle.European
        )
        mkt = _lattice.Market(spot, r, q, sig)
        bs_ref = _lattice.black_scholes_price(opt, mkt)

        for n in step_grid:
            for method_name, method_enum in (
                ("crr", _lattice.TreeMethod.CRR),
                ("leisen_reimer", _lattice.TreeMethod.LeisenReimer),
            ):
                p_tree = _lattice.price_tree(opt, mkt, [], _lattice.TreeConfig(n, method_enum))
                abs_err = abs(p_tree - bs_ref)
                rows.append(
                    {
                        "volatility": sig,
                        "method": method_name,
                        "steps": n,
                        "bs_price": bs_ref,
                        "tree_price": p_tree,
                        "abs_error": abs_err,
                        "rel_error_bps": 1e4 * abs_err / max(bs_ref, 1e-12),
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

    Directly measures Research Questions #1 & #2:
      - Early exercise premium of Cheniere American calls above European value.
      - Pricing error from replacing quarterly discrete dividends with an equivalent
        continuous yield ``q_eq = -(1/T) * ln((S - PV(D)) / S)``.
    """
    rows: list[dict[str, object]] = []
    # Quarterly Cheniere ex-dividend schedule over 1 year (first ex-date just 10 days away!)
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
                    "cont_approx_error": approx_err,
                    "cont_approx_error_bps_spot": 1e4 * approx_err / spot,
                }
            )

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run convergence and discrete-vs-continuous dividend study."
    )
    parser.add_argument("--steps", type=int, nargs="+", default=[25, 51, 101, 201, 401, 801, 1601])
    parser.add_argument("--vols", type=float, nargs="+", default=[0.15, 0.30, 0.60])
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    conv_df = run_convergence_study(args.steps, args.vols, args.results_dir / "convergence.csv")
    div_df = run_dividend_approximation_study(args.results_dir / "dividend_approx_error.csv")

    t1 = Table(title="CRR vs Leisen-Reimer Convergence Error (vol=0.30)")
    t1.add_column("Steps", justify="right")
    t1.add_column("CRR Abs Err", justify="right")
    t1.add_column("LR Abs Err", justify="right", style="green")
    sub = conv_df[conv_df["volatility"] == args.vols[1]]
    for n in args.steps:
        crr_e = float(sub[(sub["steps"] == n) & (sub["method"] == "crr")]["abs_error"].iloc[0])
        lr_e = float(
            sub[(sub["steps"] == n) & (sub["method"] == "leisen_reimer")]["abs_error"].iloc[0]
        )
        t1.add_row(str(n), f"{crr_e:.6f}", f"{lr_e:.6f}")
    console.print(t1)

    t2 = Table(
        title="Cheniere Call: Discrete Early Exercise vs Continuous-Yield Error (T=0.10 & 1.00)"
    )
    t2.add_column("T", justify="right")
    t2.add_column("K/S", justify="right")
    t2.add_column("Amer Disc", justify="right")
    t2.add_column("Euro Disc", justify="right")
    t2.add_column("Early-Ex Prem", justify="right", style="cyan")
    t2.add_column("Cont Yield Err", justify="right", style="yellow")
    for _, row in div_df[div_df["maturity"].isin([0.10, 1.00])].iterrows():
        t2.add_row(
            f"{row['maturity']:.2f}",
            f"{row['moneyness']:.2f}",
            f"{row['amer_discrete']:.4f}",
            f"{row['euro_discrete']:.4f}",
            f"{row['early_exercise_premium']:+.4f}",
            f"{row['cont_approx_error']:+.4f}",
        )
    console.print(t2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
