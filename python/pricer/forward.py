"""Put-call parity implied forward, dividend yield, and carry term structure."""

from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd

from pricer.dividends import dividends_between


def estimate_implied_forwards(
    chain_df: pd.DataFrame,
    *,
    atm_band: float = 0.15,
    max_rel_spread: float = 0.25,
) -> pd.DataFrame:
    """Estimate per-expiry implied forward F(T), discount factor D(T), and carry q(T).

    Uses matched two-sided call/put pairs at the same ``(expiry, strike)`` near the money:
      1. OLS regression of ``C(K) - P(K) = a + b * K`` gives implied discount factor
         ``D_reg(T) = -b`` and regression forward ``F_reg(T) = -a / b``.
      2. Fixed-rate parity ``F(K, T) = K + exp(r * T) * (C_mid(K) - P_mid(K))`` (median)
         gives robust ``forward`` and implied continuous yield/carry ``q(T)``.

    For European ``^SPX`` options parity is exact. For American options (``UNG``, ``LNG``,
    ``SPY``) near-ATM pairs yield an approximate carry/forward proxy (positive ``q`` for
    dividend payers, negative ``q`` for contango gas futures ETF ``UNG``).
    """
    columns = [
        "expiry",
        "time_to_expiry_years",
        "spot",
        "rate",
        "forward",
        "implied_yield_q",
        "discount_factor_reg",
        "forward_reg",
        "n_pairs",
        "forward_std",
    ]
    if chain_df.empty:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, object]] = []
    two_sided = (chain_df["bid"] > 0.0) & (chain_df["ask"] > chain_df["bid"])
    rel_spread = (chain_df["ask"] - chain_df["bid"]) / chain_df["mid"].where(chain_df["mid"] > 0.0)
    usable = chain_df.loc[two_sided & (rel_spread <= max_rel_spread)].copy()

    for expiry, grp in usable.groupby("expiry"):
        tte = float(grp["time_to_expiry_years"].iloc[0])
        spot = float(grp["underlying_price"].iloc[0])
        r = float(grp["risk_free_rate_continuous"].iloc[0])
        if not math.isfinite(r):
            r = 0.0
        if tte <= 0.0 or spot <= 0.0:
            continue

        calls = grp[grp["type"] == "call"][["strike", "mid", "bid", "ask"]]
        puts = grp[grp["type"] == "put"][["strike", "mid", "bid", "ask"]]
        matched = pd.merge(calls, puts, on="strike", suffixes=("_c", "_p"))
        if matched.empty:
            continue

        near_atm = matched[
            (matched["strike"] >= (1.0 - atm_band) * spot)
            & (matched["strike"] <= (1.0 + atm_band) * spot)
        ]
        use = near_atm if not near_atm.empty else matched

        growth = math.exp(r * tte)
        c_minus_p = (use["mid_c"] - use["mid_p"]).to_numpy(dtype=np.float64)
        strikes_arr = use["strike"].to_numpy(dtype=np.float64)

        # OLS regression: C - P = a + b * K  =>  D_reg = -b, F_reg = -a / b
        disc_reg = math.exp(-r * tte)
        fwd_reg = float("nan")
        if len(strikes_arr) >= 2 and float(np.std(strikes_arr)) > 1e-12:
            slope, intercept = np.polyfit(strikes_arr, c_minus_p, 1)
            if slope < -1e-6:
                disc_reg = float(-slope)
                fwd_reg = float(intercept / disc_reg)

        f_vals = pd.Series(strikes_arr + growth * c_minus_p)
        f_vals = f_vals[f_vals > 0.0]
        if f_vals.empty:
            continue

        # Median is robust to any single stale strike; std diagnoses cross-strike dispersion.
        fwd = float(f_vals.median())
        if not math.isfinite(fwd_reg) or fwd_reg <= 0.0:
            fwd_reg = fwd
        q_implied = r - math.log(fwd / spot) / tte
        fwd_std = float(f_vals.std(ddof=1)) if len(f_vals) >= 2 else 0.0

        rows.append(
            {
                "expiry": str(expiry),
                "time_to_expiry_years": tte,
                "spot": spot,
                "rate": r,
                "forward": fwd,
                "implied_yield_q": q_implied,
                "discount_factor_reg": disc_reg,
                "forward_reg": fwd_reg,
                "n_pairs": int(len(f_vals)),
                "forward_std": fwd_std,
            }
        )

    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows).sort_values("time_to_expiry_years").reset_index(drop=True)[columns]


def compare_forward_vs_dividends(
    forwards_df: pd.DataFrame,
    dividend_schedule: pd.DataFrame | None,
    valuation_date: date,
) -> pd.DataFrame:
    """Compare parity-implied forward against theoretical ``(S - PV(D)) * exp(r * T)``.

    Used as a Day 5 sanity check for dividend-paying American equities/ETFs (LNG, SPY).
    """
    if forwards_df.empty:
        return forwards_df.copy()
    out = forwards_df.copy()
    pv_list: list[float] = []
    theo_fwd: list[float] = []
    for _, row in out.iterrows():
        exp_dt = date.fromisoformat(str(row["expiry"]))
        tte = float(row["time_to_expiry_years"])
        r = float(row["rate"])
        s = float(row["spot"])
        divs = (
            dividends_between(dividend_schedule, valuation_date, exp_dt)
            if dividend_schedule is not None and not dividend_schedule.empty
            else []
        )
        pv_d = sum(amt * math.exp(-r * t_ex) for t_ex, amt in divs)
        pv_list.append(pv_d)
        theo_fwd.append((s - pv_d) * math.exp(r * tte))
    out["pv_projected_dividends"] = pv_list
    out["theoretical_forward"] = theo_fwd
    out["forward_diff_usd"] = out["forward"] - out["theoretical_forward"]
    out["forward_diff_bps"] = 1e4 * out["forward_diff_usd"] / out["spot"]
    return out


def attach_implied_forwards(chain_df: pd.DataFrame, forwards_df: pd.DataFrame) -> pd.DataFrame:
    """Attach per-expiry parity forward, implied yield q, and forward log-moneyness ``ln(K/F)``."""
    if chain_df.empty:
        return chain_df.copy()
    if forwards_df.empty:
        out = chain_df.copy()
        r = out["risk_free_rate_continuous"].fillna(0.0)
        out["implied_forward"] = out["underlying_price"] * np.exp(r * out["time_to_expiry_years"])
        out["implied_yield_q"] = 0.0
        out["log_forward_moneyness"] = np.log(out["strike"] / out["implied_forward"])
        return out

    fwd_map = forwards_df.set_index("expiry")["forward"].to_dict()
    q_map = forwards_df.set_index("expiry")["implied_yield_q"].to_dict()

    out = chain_df.copy()
    fallback_fwd = out["underlying_price"] * np.exp(
        out["risk_free_rate_continuous"].fillna(0.0) * out["time_to_expiry_years"]
    )
    out["implied_forward"] = out["expiry"].map(fwd_map).fillna(fallback_fwd)
    out["implied_yield_q"] = out["expiry"].map(q_map).fillna(0.0)
    out["log_forward_moneyness"] = np.log(out["strike"] / out["implied_forward"])
    return out
