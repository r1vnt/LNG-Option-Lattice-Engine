"""Tests for Python discrete dividend projection, schedule packing, and escrowed pricing."""

from __future__ import annotations

import math
from datetime import date

import pandas as pd
import pytest
import torch

from pricer.black_scholes import bs_price
from pricer.dividends import (
    chain_dividend_schedules,
    dividends_between,
    dividends_to_csr,
    dividends_to_padded_tensors,
    normalize_dividend_history,
    project_quarterly_dividends,
)
from pricer.torch_tree import price_tree_torch


def test_cheniere_dividend_projection_and_weekend_roll(lng_dividend_history: pd.Series) -> None:
    hist = normalize_dividend_history(lng_dividend_history, "LNG")
    assert len(hist) == 4
    assert (hist["status"] == "historical").all()

    sched = project_quarterly_dividends(
        hist,
        "LNG",
        as_of=date(2026, 12, 27),
        horizon_years=1.5,
        declared_ex_date=date(2027, 2, 5),
        declared_amount=0.625,
    )

    assert (sched["status"] == "historical").sum() == 4
    assert (sched["status"] == "declared").sum() == 1
    assert (sched["status"] == "projected").sum() >= 4

    # All projected ex-dates must roll off weekends onto Mon-Fri.
    projected = sched[sched["status"] == "projected"]
    assert (projected["ex_date"].dt.weekday < 5).all()
    assert (projected["amount"] == 0.625).all()

    tree_divs = dividends_between(sched, date(2026, 12, 27), date(2027, 12, 27))
    assert len(tree_divs) == 4
    first_t, first_amt = tree_divs[0]
    assert math.isclose(first_t, (date(2027, 2, 5) - date(2026, 12, 27)).days / 365.0)
    assert first_amt == 0.625

    # Packing helpers for C++ CSR and PyTorch padded tensors.
    per_opt = chain_dividend_schedules(sched, date(2026, 12, 27), ["2027-03-19", "2027-09-17"])
    offsets, times, amounts = dividends_to_csr(per_opt)
    assert list(offsets) == [0, len(per_opt[0]), len(per_opt[0]) + len(per_opt[1])]
    assert len(times) == len(amounts) == int(offsets[-1])

    div_t, div_a = dividends_to_padded_tensors(per_opt)
    assert div_t is not None and div_a is not None
    assert div_t.shape == (2, len(per_opt[1]))


def test_escrowed_dividend_pricing_european_and_american_early_exercise() -> None:
    spot, strike, tte, r, vol = 220.0, 190.0, 1.0, 0.043, 0.25
    div_times = torch.tensor([0.25, 0.75], dtype=torch.float64)
    div_amounts = torch.tensor([3.50, 3.50], dtype=torch.float64)

    pv0 = float((div_amounts * torch.exp(-r * div_times)).sum().item())
    bs_escrowed = float(bs_price(spot - pv0, strike, tte, r, vol, is_call=True).item())

    euro_tree = float(
        price_tree_torch(
            spot,
            strike,
            tte,
            r,
            vol,
            is_call=True,
            is_american=False,
            div_times=div_times,
            div_amounts=div_amounts,
            steps=201,
            method="lr",
        ).item()
    )
    amer_tree = float(
        price_tree_torch(
            spot,
            strike,
            tte,
            r,
            vol,
            is_call=True,
            is_american=True,
            div_times=div_times,
            div_amounts=div_amounts,
            steps=201,
            method="lr",
        ).item()
    )

    # European discrete-dividend call matches Black-Scholes on S - PV(D).
    assert math.isclose(euro_tree, bs_escrowed, abs_tol=1e-3)
    # American call with substantial discrete dividends commands a positive early-exercise premium.
    assert amer_tree > euro_tree + 0.35

    # Merton condition check on early-exercise boundary in C++ engine:
    # At t1=0.25, D1=3.50 < K*(1 - exp(-r*(t2 - t1))) = 4.04 -> never optimal to exercise at k=49!
    # At t2=0.75, D2=3.50 > K*(1 - exp(-r*(T - t2)))  = 2.03 -> early exercise occurs at k=149!
    # And ZERO early exercise on every non-ex-dividend step!
    _lattice = pytest.importorskip("pricer._lattice")
    bnd = _lattice.price_tree_with_boundary(
        _lattice.OptionSpec(strike, tte, _lattice.OptionType.Call, _lattice.OptionStyle.American),
        _lattice.Market(spot, r, 0.0, vol),
        [_lattice.Dividend(0.25, 3.50), _lattice.Dividend(0.75, 3.50)],
        _lattice.TreeConfig(200, _lattice.TreeMethod.CRR),
    )
    assert bnd.exercise_counts[49] == 0
    assert bnd.exercise_counts[149] > 0
    assert sum(c for idx, c in enumerate(bnd.exercise_counts[:-1]) if idx != 149) == 0
