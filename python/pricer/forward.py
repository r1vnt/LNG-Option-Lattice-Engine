"""Put-call parity implied forward, dividend yield, and carry term structure."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def estimate_implied_forwards(
    chain_df: pd.DataFrame,
    *,
    atm_band: float = 0.15,
    max_rel_spread: float = 0.25,
) -> pd.DataFrame:
    """Estimate per-expiry implied forward F(T) and continuous carry/dividend yield q(T).

    Uses matched two-sided call/put pairs at the same ``(expiry, strike)`` via put-call parity:
        ``F(K, T) = K + exp(r * T) * (C_mid(K) - P_mid(K))``
        ``q(T)    = r - (1 / T) * ln(F(T) / S)``

    For European ``^SPX`` options this is exact. For American options (``UNG``, ``LNG``, ``SPY``)
    near-ATM pairs yield a close implied carry proxy (positive ``q`` for dividend payers, negative
    ``q`` for contango gas futures ETF ``UNG``).

    Returns a DataFrame with columns:
        ``expiry``, ``time_to_expiry_years``, ``spot``, ``rate``, ``forward``,
        ``implied_yield_q``, ``n_pairs``, ``forward_std``.
    """
    columns = [
        "expiry",
        "time_to_expiry_years",
        "spot",
        "rate",
        "forward",
        "implied_yield_q",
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
        f_vals = use["strike"] + growth * (use["mid_c"] - use["mid_p"])
        f_vals = f_vals[f_vals > 0.0]
        if f_vals.empty:
            continue

        # Median is robust to any single stale strike; inverse-spread std diagnoses dispersion.
        fwd = float(f_vals.median())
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
                "n_pairs": int(len(f_vals)),
                "forward_std": fwd_std,
            }
        )

    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows).sort_values("time_to_expiry_years").reset_index(drop=True)[columns]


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
