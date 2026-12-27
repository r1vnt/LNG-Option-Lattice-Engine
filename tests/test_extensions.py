"""Tests for SPY-controlled multi-day gas regressions, hedging backtest, and ex-div OI tracker."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from pricer.exdiv_tracker import analyze_missed_exdiv_exercise
from pricer.gas import run_spy_controlled_gas_regressions
from pricer.hedging import run_monte_carlo_exdiv_hedging


def test_spy_controlled_multiday_gas_regressions_recover_ttf_exposure() -> None:
    rng = np.random.default_rng(7)
    n = 600
    idx = pd.bdate_range("2023-01-02", periods=n)
    spy = pd.Series(rng.normal(0.0, 0.01, n), index=idx)
    hh = pd.Series(rng.normal(0.0, 0.04, n), index=idx)
    ttf = pd.Series(rng.normal(0.0, 0.04, n), index=idx)
    spread = ttf * 10.0 - 1.15 * hh * 3.0
    # Synthetic LNG driven strongly by SPY + TTF, with near-zero HH loading.
    lng = 0.9 * spy + 0.20 * ttf + pd.Series(rng.normal(0.0, 0.012, n), index=idx)

    res = run_spy_controlled_gas_regressions(lng, spy, hh, ttf, spread, horizons=(1, 2, 5))
    assert set(res["horizon_days"].unique()) == {1, 2, 5}
    for h in (1, 2, 5):
        sub = res[res["horizon_days"] == h]
        ttf_row = sub[sub["model"].str.contains("Dutch TTF")].iloc[0]
        hh_row = sub[sub["model"].str.contains("Henry Hub")].iloc[0]
        assert float(ttf_row["incremental_r2_above_spy_pct"]) > float(
            hh_row["incremental_r2_above_spy_pct"]
        )
        assert float(ttf_row["t_stat_factor"]) > 3.0


def test_exdiv_hedging_backtest_runs_and_handles_early_exercise() -> None:
    mc = run_monte_carlo_exdiv_hedging(
        spot=314.60,
        strike=270.0,
        dividend=0.625,
        rate=0.043,
        vol=0.26,
        days_before_ex=10,
        days_after_ex=5,
        n_paths=20,
        seed=42,
    )
    assert len(mc) == 20
    assert bool(mc["exercised_early"].any())
    assert np.isfinite(mc["pnl_tree_usd_contract"]).all()
    assert np.isfinite(mc["pnl_bs_usd_contract"]).all()


def test_missed_exdiv_exercise_tracker_flags_unexercised_itm_calls() -> None:
    chain_before = pd.DataFrame(
        [
            {
                "contract_symbol": "LNG270219C270",
                "expiry": "2027-02-19",
                "type": "call",
                "strike": 270.0,
                "open_interest": 100,
                "implied_volatility": 0.26,
            },
            {
                "contract_symbol": "LNG270219C340",
                "expiry": "2027-02-19",
                "type": "call",
                "strike": 340.0,
                "open_interest": 50,
                "implied_volatility": 0.26,
            },
        ]
    )
    chain_after = pd.DataFrame(
        [
            {"contract_symbol": "LNG270219C270", "type": "call", "open_interest": 35},
            {"contract_symbol": "LNG270219C340", "type": "call", "open_interest": 50},
        ]
    )
    out = analyze_missed_exdiv_exercise(
        chain_before,
        chain_after,
        ex_date=date(2027, 2, 9),
        dividend_amount=0.625,
        spot_before=314.60,
        rate=0.043,
    )
    itm = out[out["strike"] == 270.0].iloc[0]
    otm = out[out["strike"] == 340.0].iloc[0]
    assert bool(itm["should_exercise"]) is True
    assert float(itm["missed_exercise_pct"]) == 35.0
    assert float(itm["dollars_left_on_table"]) > 500.0
    assert bool(otm["should_exercise"]) is False
    assert float(otm["dollars_left_on_table"]) == 0.0
