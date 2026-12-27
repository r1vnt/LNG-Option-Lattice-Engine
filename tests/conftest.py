"""Shared pytest fixtures and CUDA marker auto-skip configuration."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
import pytest
import torch

from pricer.black_scholes import bs_price


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "cuda: marks tests requiring a CUDA-capable GPU")


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if torch.cuda.is_available():
        return
    skip_cuda = pytest.mark.skip(reason="CUDA GPU not available")
    for item in items:
        if "cuda" in item.keywords:
            item.add_marker(skip_cuda)


@dataclass(frozen=True)
class RandomOptionBatch:
    """Reproducible random heterogeneous option batch (SoA NumPy arrays + CSR/padded dividends)."""

    spots: np.ndarray
    strikes: np.ndarray
    maturities: np.ndarray
    rates: np.ndarray
    yields: np.ndarray
    volatilities: np.ndarray
    is_call: np.ndarray
    is_american: np.ndarray
    # CSR discrete dividend arrays for zero-copy C++ _lattice.price_batch
    div_offsets: np.ndarray
    div_times: np.ndarray
    div_amounts: np.ndarray
    # Padded (B, max_divs) arrays for batched PyTorch price_tree_torch
    div_times_padded: np.ndarray
    div_amounts_padded: np.ndarray


def make_random_option_batch(n: int, seed: int = 2026) -> RandomOptionBatch:
    """Generate ``n`` random mixed options with 0-8 discrete dividends each.

    Parameter ranges match the cross-engine validation spec:
      - spot: 10 to 500
      - strike: 0.5 to 1.5 x spot
      - maturity: 1 week (1/52 yr) to 2 years
      - volatility: 10% to 120%
      - continuous yield q: -10% to +5%
      - discrete dividends: 0 to 8 per option at random times in (0, T)
    """
    rng = np.random.default_rng(seed)
    spots = rng.uniform(10.0, 500.0, size=n).astype(np.float64)
    moneyness = rng.uniform(0.5, 1.5, size=n)
    strikes = (spots * moneyness).astype(np.float64)
    maturities = rng.uniform(1.0 / 52.0, 2.0, size=n).astype(np.float64)
    rates = rng.uniform(0.01, 0.06, size=n).astype(np.float64)
    yields = rng.uniform(-0.10, 0.05, size=n).astype(np.float64)
    volatilities = rng.uniform(0.10, 1.20, size=n).astype(np.float64)
    is_call = rng.integers(0, 2, size=n, dtype=np.uint8)
    is_american = rng.integers(0, 2, size=n, dtype=np.uint8)

    # Vectorised generation of 0..8 discrete dividends per option at sorted random times in (0, T).
    max_divs = 8
    n_divs = rng.integers(0, max_divs + 1, size=n)
    mask = np.arange(max_divs)[None, :] < n_divs[:, None]
    # Keep times strictly inside (0.02*T, 0.98*T) and modest per-dividend cash so S - PV(D) > 0.
    raw_u = rng.uniform(0.02, 0.98, size=(n, max_divs))
    raw_u = np.where(mask, raw_u, 2.0)
    raw_u.sort(axis=1)
    div_times_padded = np.where(mask, raw_u * maturities[:, None], 0.0).astype(np.float64)
    div_amounts_padded = np.where(
        mask,
        rng.uniform(0.002, 0.012, size=(n, max_divs)) * spots[:, None],
        0.0,
    ).astype(np.float64)

    div_offsets = np.empty(n + 1, dtype=np.int32)
    div_offsets[0] = 0
    np.cumsum(n_divs, dtype=np.int32, out=div_offsets[1:])
    div_times = np.ascontiguousarray(div_times_padded[mask], dtype=np.float64)
    div_amounts = np.ascontiguousarray(div_amounts_padded[mask], dtype=np.float64)

    return RandomOptionBatch(
        spots=np.ascontiguousarray(spots, dtype=np.float64),
        strikes=np.ascontiguousarray(strikes, dtype=np.float64),
        maturities=np.ascontiguousarray(maturities, dtype=np.float64),
        rates=np.ascontiguousarray(rates, dtype=np.float64),
        yields=np.ascontiguousarray(yields, dtype=np.float64),
        volatilities=np.ascontiguousarray(volatilities, dtype=np.float64),
        is_call=np.ascontiguousarray(is_call, dtype=np.uint8),
        is_american=np.ascontiguousarray(is_american, dtype=np.uint8),
        div_offsets=div_offsets,
        div_times=div_times,
        div_amounts=div_amounts,
        div_times_padded=np.ascontiguousarray(div_times_padded, dtype=np.float64),
        div_amounts_padded=np.ascontiguousarray(div_amounts_padded, dtype=np.float64),
    )


@pytest.fixture
def random_batch_small() -> RandomOptionBatch:
    """Small random batch (64 options) for fast Greek and IV tests."""
    return make_random_option_batch(64, seed=42)


@pytest.fixture(scope="session")
def random_batch_10k() -> RandomOptionBatch:
    """Session-scoped 10,000-option batch for C++ vs Torch CPU vs Torch CUDA parity tests."""
    return make_random_option_batch(10_000, seed=2026)


@pytest.fixture
def lng_dividend_history() -> pd.Series:
    """Quarterly Cheniere Energy historical dividend series."""
    idx = pd.to_datetime(["2026-02-06", "2026-05-08", "2026-08-10", "2026-11-09"])
    return pd.Series([0.555, 0.555, 0.555, 0.625], index=idx, name="Dividends")


@pytest.fixture
def fixture_option_chain() -> pd.DataFrame:
    """Synthetic option chain containing clean, live-NBBO, stale, wide, and arbitrage-bad quotes."""
    spot = 220.0
    r = 0.043
    tte = 0.25
    strikes = [200.0, 210.0, 220.0, 230.0, 240.0]

    rows: list[dict[str, object]] = []
    for k in strikes:
        c = float(bs_price(spot, k, tte, r, 0.28, is_call=True).item())
        p = float(bs_price(spot, k, tte, r, 0.28, is_call=False).item())
        rows.append(
            {
                "contract_symbol": f"LNG270326C{int(k)}",
                "expiry": "2027-03-26",
                "type": "call",
                "strike": k,
                "bid": c - 0.15,
                "ask": c + 0.15,
                "last_price": c,
                "mid": c,
                "bid_ask_spread": 0.30,
                "last_trade_time": pd.Timestamp("2026-12-24 20:40:00Z"),
                "volume": 50.0,
                "open_interest": 300.0,
                "implied_volatility": 0.28,
                "days_to_expiry": 91,
                "time_to_expiry_years": tte,
                "moneyness": k / spot,
                "underlying_price": spot,
                "risk_free_rate_continuous": r,
                "option_style": "european",
                "traded_today": True,
                "snapshot_date": date(2026, 12, 24).isoformat(),
            }
        )
        rows.append(
            {
                "contract_symbol": f"LNG270326P{int(k)}",
                "expiry": "2027-03-26",
                "type": "put",
                "strike": k,
                "bid": p - 0.15,
                "ask": p + 0.15,
                "last_price": p,
                "mid": p,
                "bid_ask_spread": 0.30,
                "last_trade_time": pd.Timestamp("2026-12-24 20:42:00Z"),
                "volume": 40.0,
                "open_interest": 250.0,
                "implied_volatility": 0.28,
                "days_to_expiry": 91,
                "time_to_expiry_years": tte,
                "moneyness": k / spot,
                "underlying_price": spot,
                "risk_free_rate_continuous": r,
                "option_style": "european",
                "traded_today": True,
                "snapshot_date": date(2026, 12, 24).isoformat(),
            }
        )

    # Inject bad quotes that filters MUST drop:
    # 1. Stale trade (3 days old) with tight live NBBO (Tier 2; dropped by traded_today)
    c_215 = float(bs_price(spot, 215.0, tte, r, 0.28, is_call=True).item())
    rows.append(
        {
            "contract_symbol": "LNG270326C215_LIVE_NBBO",
            "expiry": "2027-03-26",
            "type": "call",
            "strike": 215.0,
            "bid": c_215 - 0.15,
            "ask": c_215 + 0.15,
            "last_price": c_215,
            "mid": c_215,
            "bid_ask_spread": 0.30,
            "last_trade_time": pd.Timestamp("2026-12-21 19:00:00Z"),
            "volume": 0.0,
            "open_interest": 120.0,
            "implied_volatility": 2.95,  # broken Yahoo IV
            "days_to_expiry": 91,
            "time_to_expiry_years": tte,
            "moneyness": 215.0 / spot,
            "underlying_price": spot,
            "risk_free_rate_continuous": r,
            "option_style": "european",
            "traded_today": False,
            "snapshot_date": date(2026, 12, 24).isoformat(),
        }
    )
    # 2. Zero-bid quote
    rows.append(
        {
            "contract_symbol": "LNG270326C260_ZEROBID",
            "expiry": "2027-03-26",
            "type": "call",
            "strike": 260.0,
            "bid": 0.0,
            "ask": 0.40,
            "last_price": 0.20,
            "mid": 0.20,
            "bid_ask_spread": np.nan,
            "last_trade_time": pd.Timestamp("2026-12-24 20:40:00Z"),
            "volume": 10.0,
            "open_interest": 50.0,
            "implied_volatility": 0.35,
            "days_to_expiry": 91,
            "time_to_expiry_years": tte,
            "moneyness": 260.0 / spot,
            "underlying_price": spot,
            "risk_free_rate_continuous": r,
            "option_style": "european",
            "traded_today": True,
            "snapshot_date": date(2026, 12, 24).isoformat(),
        }
    )
    # 3. Wide spread quote (> 25% rel spread)
    rows.append(
        {
            "contract_symbol": "LNG270326C250_WIDE",
            "expiry": "2027-03-26",
            "type": "call",
            "strike": 250.0,
            "bid": 1.00,
            "ask": 3.00,
            "last_price": 2.00,
            "mid": 2.00,
            "bid_ask_spread": 2.00,
            "last_trade_time": pd.Timestamp("2026-12-24 20:40:00Z"),
            "volume": 5.0,
            "open_interest": 20.0,
            "implied_volatility": 0.30,
            "days_to_expiry": 91,
            "time_to_expiry_years": tte,
            "moneyness": 250.0 / spot,
            "underlying_price": spot,
            "risk_free_rate_continuous": r,
            "option_style": "european",
            "traded_today": True,
            "snapshot_date": date(2026, 12, 24).isoformat(),
        }
    )
    # 4. Expiring tomorrow (DTE = 1 < min_dte_days=3)
    rows.append(
        {
            "contract_symbol": "LNG261225C220_SHORTDTE",
            "expiry": "2026-12-25",
            "type": "call",
            "strike": 220.0,
            "bid": 1.00,
            "ask": 1.10,
            "last_price": 1.05,
            "mid": 1.05,
            "bid_ask_spread": 0.10,
            "last_trade_time": pd.Timestamp("2026-12-24 20:40:00Z"),
            "volume": 100.0,
            "open_interest": 500.0,
            "implied_volatility": 0.25,
            "days_to_expiry": 1,
            "time_to_expiry_years": 1.0 / 365.0,
            "moneyness": 1.0,
            "underlying_price": spot,
            "risk_free_rate_continuous": r,
            "option_style": "european",
            "traded_today": True,
            "snapshot_date": date(2026, 12, 24).isoformat(),
        }
    )
    # 5. Deep out-of-moneyness (K/S = 1.90 > max_moneyness=1.50)
    rows.append(
        {
            "contract_symbol": "LNG270326C418_FAROTM",
            "expiry": "2027-03-26",
            "type": "call",
            "strike": 418.0,
            "bid": 0.10,
            "ask": 0.12,
            "last_price": 0.11,
            "mid": 0.11,
            "bid_ask_spread": 0.02,
            "last_trade_time": pd.Timestamp("2026-12-24 20:40:00Z"),
            "volume": 10.0,
            "open_interest": 50.0,
            "implied_volatility": 0.45,
            "days_to_expiry": 91,
            "time_to_expiry_years": tte,
            "moneyness": 418.0 / spot,
            "underlying_price": spot,
            "risk_free_rate_continuous": r,
            "option_style": "european",
            "traded_today": True,
            "snapshot_date": date(2026, 12, 24).isoformat(),
        }
    )
    # 6. Merton lower-bound violation (deep ITM call priced $5 below intrinsic)
    rows.append(
        {
            "contract_symbol": "LNG270326C190_ARBBAD",
            "expiry": "2027-03-26",
            "type": "call",
            "strike": 190.0,
            "bid": 24.90,
            "ask": 25.10,
            "last_price": 25.00,
            "mid": 25.00,  # intrinsic is 220 - 190 = 30!
            "bid_ask_spread": 0.20,
            "last_trade_time": pd.Timestamp("2026-12-24 20:40:00Z"),
            "volume": 15.0,
            "open_interest": 100.0,
            "implied_volatility": 0.05,
            "days_to_expiry": 91,
            "time_to_expiry_years": tte,
            "moneyness": 190.0 / spot,
            "underlying_price": spot,
            "risk_free_rate_continuous": r,
            "option_style": "european",
            "traded_today": True,
            "snapshot_date": date(2026, 12, 24).isoformat(),
        }
    )

    return pd.DataFrame(rows)
