"""Ex-dividend 'missed exercise' open-interest tracker for American calls (e.g. Cheniere LNG).

Compares option-chain snapshots immediately before and after an ex-dividend date:
  1. Uses the C++ lattice engine to flag every ITM call where early exercise on the cum-dividend
     close is strictly optimal (immediate exercise > post-ex continuation value).
  2. Computes open interest still open the day after the ex-date.
  3. Quantifies total dollars left on the table by call holders who failed to exercise.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from pricer import _lattice


def analyze_missed_exdiv_exercise(
    chain_before: pd.DataFrame,
    chain_after: pd.DataFrame,
    *,
    ex_date: date,
    dividend_amount: float,
    spot_before: float,
    rate: float = 0.043,
    default_vol: float = 0.28,
    contract_multiplier: float = 100.0,
) -> pd.DataFrame:
    """Measure unexercised ITM call OI and dollars left on the table across an ex-date."""
    calls_b = chain_before[chain_before["type"].str.lower() == "call"].copy()
    calls_a = chain_after[chain_after["type"].str.lower() == "call"].copy()
    if calls_b.empty or calls_a.empty:
        return pd.DataFrame()

    merged = pd.merge(
        calls_b[["contract_symbol", "expiry", "strike", "open_interest", "implied_volatility"]],
        calls_a[["contract_symbol", "open_interest"]],
        on="contract_symbol",
        suffixes=("_before", "_after"),
    )
    if merged.empty:
        return pd.DataFrame()

    cfg = _lattice.TreeConfig(250, _lattice.TreeMethod.CRR)
    rows: list[dict[str, object]] = []
    for _, row in merged.iterrows():
        exp_dt = date.fromisoformat(str(row["expiry"]))
        if exp_dt <= ex_date:
            continue
        rem_t = (exp_dt - ex_date).days / 365.0
        strike = float(row["strike"])
        vol = (
            float(row["implied_volatility"])
            if np.isfinite(row["implied_volatility"])
            else default_vol
        )
        vol = float(np.clip(vol, 0.08, 1.50))

        # Optimal early-exercise check at cum-dividend close: S - K vs C(S - D, K, T_rem)
        cont_val = _lattice.price_tree(
            _lattice.OptionSpec(
                strike, rem_t, _lattice.OptionType.Call, _lattice.OptionStyle.American
            ),
            _lattice.Market(max(spot_before - dividend_amount, 1e-6), rate, 0.0, vol),
            [],
            cfg,
        )
        ex_edge_per_share = (spot_before - strike) - cont_val
        should_exercise = ex_edge_per_share > 0.01  # > 1 cent/share strictly optimal

        oi_b = float(row["open_interest_before"] or 0.0)
        oi_a = float(row["open_interest_after"] or 0.0)
        oi_exercised = max(oi_b - oi_a, 0.0)
        missed_oi = oi_a if should_exercise else 0.0
        dollars_left = missed_oi * max(ex_edge_per_share, 0.0) * contract_multiplier

        rows.append(
            {
                "contract_symbol": str(row["contract_symbol"]),
                "expiry": str(row["expiry"]),
                "strike": strike,
                "should_exercise": bool(should_exercise),
                "exercise_edge_usd_per_contract": round(ex_edge_per_share * contract_multiplier, 2),
                "oi_before": int(oi_b),
                "oi_after": int(oi_a),
                "oi_exercised_est": int(oi_exercised),
                "missed_exercise_pct": round(100.0 * missed_oi / max(oi_b, 1.0), 1)
                if (should_exercise and oi_b > 0)
                else 0.0,
                "dollars_left_on_table": round(dollars_left, 2),
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(
        ["should_exercise", "dollars_left_on_table"], ascending=[False, False]
    ).reset_index(drop=True)
