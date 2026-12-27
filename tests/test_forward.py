"""Tests for put-call parity implied forward and continuous carry/dividend yield q recovery."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from pricer.black_scholes import bs_price
from pricer.forward import attach_implied_forwards, estimate_implied_forwards


@pytest.mark.parametrize("q_true", [0.015, 0.0, -0.18])
def test_parity_forward_recovers_known_q(q_true: float) -> None:
    spot = 100.0
    r = 0.043
    expiries = [("2027-03-26", 0.25), ("2027-06-25", 0.50), ("2027-12-17", 1.00)]
    strikes = np.array([90.0, 95.0, 100.0, 105.0, 110.0])

    rows: list[dict[str, object]] = []
    for exp_str, tte in expiries:
        for k in strikes:
            c = float(bs_price(spot, k, tte, r, 0.35, yield_q=q_true, is_call=True).item())
            p = float(bs_price(spot, k, tte, r, 0.35, yield_q=q_true, is_call=False).item())
            rows.append(
                {
                    "expiry": exp_str,
                    "time_to_expiry_years": tte,
                    "underlying_price": spot,
                    "risk_free_rate_continuous": r,
                    "type": "call",
                    "strike": k,
                    "bid": max(c - 0.05, 0.01),
                    "ask": c + 0.05,
                    "mid": c,
                }
            )
            rows.append(
                {
                    "expiry": exp_str,
                    "time_to_expiry_years": tte,
                    "underlying_price": spot,
                    "risk_free_rate_continuous": r,
                    "type": "put",
                    "strike": k,
                    "bid": max(p - 0.05, 0.01),
                    "ask": p + 0.05,
                    "mid": p,
                }
            )

    chain = pd.DataFrame(rows)
    fwds = estimate_implied_forwards(chain)
    assert len(fwds) == 3

    for _, row in fwds.iterrows():
        expected_f = spot * math.exp((r - q_true) * float(row["time_to_expiry_years"]))
        assert math.isclose(float(row["forward"]), expected_f, rel_tol=1e-5)
        assert math.isclose(float(row["implied_yield_q"]), q_true, abs_tol=1e-4)

    enriched = attach_implied_forwards(chain, fwds)
    assert "implied_forward" in enriched.columns
    assert "log_forward_moneyness" in enriched.columns
    assert np.isfinite(enriched["log_forward_moneyness"]).all()
