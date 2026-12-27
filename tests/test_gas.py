"""Tests for TTF unit conversion, export spread proxy, futures roll filtering, and rolling betas."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from pricer.collectors.tickers import DEFAULT_HH_MULTIPLIER, MWH_TO_MMBTU
from pricer.gas import (
    analyze_asia_europe_basis,
    build_gas_spread_table,
    compute_bipower_volatility,
    compute_brent_oil_indexed_lng,
    compute_export_spread,
    compute_multivariate_rolling_betas,
    compute_realised_volatility,
    compute_rogers_satchell_volatility,
    compute_rolling_betas,
    convert_ttf_to_usd_mmbtu,
    detect_futures_roll_days,
    flag_roll_day_returns,
)


def test_ttf_conversion_and_export_spread_proxy() -> None:
    assert MWH_TO_MMBTU == 3.412
    assert DEFAULT_HH_MULTIPLIER == 1.15

    ttf_usd = convert_ttf_to_usd_mmbtu(40.0, 1.10)
    assert math.isclose(ttf_usd, (40.0 * 1.10) / 3.412, rel_tol=1e-12)
    assert math.isclose(compute_export_spread(ttf_usd, 3.50), ttf_usd - 1.15 * 3.50, rel_tol=1e-12)
    assert math.isclose(
        compute_export_spread(ttf_usd, 3.50, hh_multiplier=1.20),
        ttf_usd - 1.20 * 3.50,
        rel_tol=1e-12,
    )

    dates = pd.to_datetime(["2026-12-21", "2026-12-22", "2026-12-23"])
    hh = pd.DataFrame({"date": dates, "close": [3.50, 3.60, 3.70]})
    ttf = pd.DataFrame({"date": dates, "close": [40.0, 42.0, 41.0]})
    fx = pd.DataFrame({"date": pd.to_datetime(["2026-12-21", "2026-12-23"]), "close": [1.10, 1.08]})

    table = build_gas_spread_table(hh, ttf, fx, hh_multiplier=1.15)
    assert len(table) == 3
    assert math.isclose(table["eurusd"].iloc[1], 1.10, rel_tol=1e-9)
    assert math.isclose(
        table["export_spread_usd_mmbtu"].iloc[0], ttf_usd - 1.15 * 3.50, rel_tol=1e-9
    )


def test_calendar_and_ohlc_roll_filter_vs_intraday_shock() -> None:
    dates = pd.bdate_range("2026-01-02", "2026-02-13")
    n = len(dates)
    rng = np.random.default_rng(7)
    opens, highs, lows, closes = np.empty(n), np.empty(n), np.empty(n), np.empty(n)

    price = 3.50
    for i, dt in enumerate(dates):
        o = price * math.exp(rng.normal(0.0, 0.005))
        r_intra = rng.normal(0.0, 0.015)

        # Genuine mid-month intraday winter rally (+22% intraday, 0 overnight gap)
        if dt == pd.Timestamp("2026-01-21"):
            o = price
            r_intra = 0.22
        # True NYMEX month-end roll on 2026-01-29 (-40% overnight gap, small intraday)
        if dt == pd.Timestamp("2026-01-29"):
            o = price * math.exp(-0.40)
            r_intra = 0.01

        c = o * math.exp(r_intra)
        opens[i], highs[i], lows[i], closes[i] = o, max(o, c) * 1.015, min(o, c) * 0.985, c
        price = c

    df = pd.DataFrame({"date": dates, "open": opens, "high": highs, "low": lows, "close": closes})
    res = detect_futures_roll_days(df, symbol="NG=F")
    roll_dates = set(df.loc[res["is_roll_day"], "date"])

    assert pd.Timestamp("2026-01-29") in roll_dates
    assert pd.Timestamp("2026-01-21") not in roll_dates

    raw_cc = np.log(df["close"] / df["close"].shift(1))
    raw_vol = raw_cc.rolling(20).std().iloc[-1] * math.sqrt(252)
    rs_vol = compute_rogers_satchell_volatility(df, window=20, is_roll_day=res["is_roll_day"]).iloc[
        -1
    ]
    bpv_vol = compute_bipower_volatility(raw_cc, window=20).iloc[-1]
    assert rs_vol < raw_vol and bpv_vol < raw_vol

    # Close-only threshold fallback also suppresses injected roll spikes.
    rets = pd.Series(rng.normal(0.0, 0.02, size=30))
    rets.iloc[15] = 0.28
    is_roll_simple = flag_roll_day_returns(rets, threshold=0.15)
    assert bool(is_roll_simple.iloc[15]) is True
    assert (
        compute_realised_volatility(rets, is_roll_day=is_roll_simple, window=20).iloc[-1]
        < compute_realised_volatility(rets, is_roll_day=None, window=20).iloc[-1] * 0.5
    )


def test_rolling_gas_betas_and_asia_basis_diagnostics() -> None:
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2026-01-01", periods=100)
    hh = pd.Series(rng.normal(0.0, 0.03, 100), index=dates)
    ttf = pd.Series(rng.normal(0.0, 0.03, 100), index=dates)
    lng = 0.20 * hh + 0.65 * ttf + rng.normal(0.0, 0.005, 100)
    factors = pd.DataFrame({"hh": hh, "ttf": ttf}, index=dates)

    uni = compute_rolling_betas(lng, factors, window=40)
    multi = compute_multivariate_rolling_betas(lng, factors, window=40)
    assert abs(float(uni["beta_ttf"].iloc[-1]) - 0.65) < 0.12
    assert abs(float(multi["beta_hh"].iloc[-1]) - 0.20) < 0.12
    assert abs(float(multi["beta_ttf"].iloc[-1]) - 0.65) < 0.12
    assert float(multi["r2"].iloc[-1]) > 0.85

    # Asia-Europe monthly basis bound & Brent oil-indexed LNG proxy
    m_dates = pd.date_range("2024-01-01", periods=12, freq="MS")
    eur = np.linspace(10.0, 18.0, 12)
    asia = eur + 0.85
    imf = pd.DataFrame({"date": m_dates, "asia_lng_usd_mmbtu": asia, "europe_gas_usd_mmbtu": eur})
    imf["asia_log_return"] = np.log(imf["asia_lng_usd_mmbtu"] / imf["asia_lng_usd_mmbtu"].shift(1))
    imf["europe_log_return"] = np.log(
        imf["europe_gas_usd_mmbtu"] / imf["europe_gas_usd_mmbtu"].shift(1)
    )
    diag = analyze_asia_europe_basis(imf)
    assert diag.level_correlation_asia_europe > 0.99
    assert math.isclose(diag.basis_mean_usd_mmbtu, 0.85, abs_tol=1e-9)
    assert math.isclose(compute_brent_oil_indexed_lng(80.0), 10.0, rel_tol=1e-9)
