"""Research-grade mitigations for futures roll jumps, stale option quotes, and missing JKM data.

1. Futures roll-day volatility (NG=F, TTF=F):
   - Calendar-aware + overnight-gap roll detection (NYMEX / ICE expiry windows).
   - De-rolled return reconstruction (scaling valid intraday return by non-roll variance ratio).
   - Roll-invariant Rogers-Satchell (1991) range volatility.
   - Model-free jump-robust Bipower Variation (Barndorff-Nielsen & Shephard, 2004).

2. Option quote hygiene & no-arbitrage filtering (LNG, UNG, SPY, ^SPX):
   - Tiered freshness classification (fresh traded today vs live arbitrage-clean NBBO vs stale).
   - Static Merton lower/upper bounds, vertical-spread monotonicity, and American/European
     put-call parity box validation (incorporating discrete dividend PV).
   - Independent Black-76 / Black-Scholes IV solver to detect broken Yahoo IV quotes.
   - Inverse-spread calibration weights.

3. Asian LNG (JKM) omission bounding:
   - Free keyless FRED IMF monthly benchmarks (PNGASJPUSDM Asia LNG, PNGASEUUSDM Europe LNG,
     PNGASUSUSDM Henry Hub) to empirically measure JKM-TTF cointegration, R^2, and basis bounds.
   - Brent crude (BZ=F) oil-indexed LNG proxy (default 12.5% slope) as a daily Asia control factor.
"""

from __future__ import annotations

import io
import math
from collections.abc import Sequence, Set
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd
import requests
from scipy.optimize import brentq
from scipy.stats import norm

from pricer.collectors.tickers import OptionStyle

# Keyless FRED CSV URLs for IMF Primary Commodity Price System (monthly, USD/MMBtu).
FRED_IMF_LNG_URLS: dict[str, str] = {
    "asia_lng_usd_mmbtu": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=PNGASJPUSDM",
    "europe_gas_usd_mmbtu": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=PNGASEUUSDM",
    "us_hh_usd_mmbtu": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=PNGASUSUSDM",
}

# Typical oil-indexed Asian LNG contract slope (~12.5% of Brent crude in USD/bbl -> USD/MMBtu).
DEFAULT_BRENT_LNG_SLOPE: float = 0.125


# =============================================================================
# 1. FUTURES ROLL-DAY DETECTION & JUMP-ROBUST REALISED VOLATILITY
# =============================================================================


def trading_days_from_month_end(dates: pd.Series) -> pd.Series:
    """Return 0-indexed trading-day countdown to each calendar month's last trading day.

    0 = last trading day of the month, 1 = second-to-last trading day, etc.
    NYMEX NG=F typically switches front-month on ``td_from_eom == 1`` (day after expiry on
    the 3rd-to-last business day); ICE TTF=F rolls around ``td_from_eom in {0, 1, 2}``.
    """
    dt = pd.to_datetime(dates)
    ym = dt.dt.to_period("M")
    return dt.groupby(ym).cumcount(ascending=False)


def detect_futures_roll_days(
    df: pd.DataFrame,
    *,
    symbol: str = "NG=F",
    eom_window_days: int = 2,
    gap_to_range_ratio: float = 1.2,
    min_eom_gap: float = 0.03,
    extreme_gap_threshold: float = 0.25,
    known_roll_dates: Set[date] | None = None,
) -> pd.DataFrame:
    """Detect contract roll days on continuous front-month futures using calendar + OHLC structure.

    Unlike a naive ``|log_return| > 0.15`` cutoff (which misses small rolls and falsely drops
    genuine intraday winter rallies), this exploits two structural facts:
      1. Rolls occur inside a deterministic month-end exchange expiry window.
      2. A contract roll jump occurs purely in the overnight gap ``ln(Open_t / Close_{t-1})``,
         leaving day ``t``'s intraday bar ``(O_t, H_t, L_t, C_t)`` intact on the new contract.

    Returns a DataFrame aligned to ``df.index`` with:
      ``overnight_return``, ``intraday_return``, ``hl_range``, ``td_from_eom``,
      ``is_roll_day``, ``derolled_log_return``, ``variance_scale_kappa``.
    """
    o = pd.to_numeric(df["open"], errors="coerce").astype("float64")
    h = pd.to_numeric(df["high"], errors="coerce").astype("float64")
    low = pd.to_numeric(df["low"], errors="coerce").astype("float64")
    c = pd.to_numeric(df["close"], errors="coerce").astype("float64")

    cc_ret = np.log(c.where(c > 0) / c.shift(1).where(c.shift(1) > 0))
    overnight = np.log(o.where(o > 0) / c.shift(1).where(c.shift(1) > 0))
    intraday = np.log(c.where(c > 0) / o.where(o > 0))
    hl_range = np.log(h.where(h > 0) / low.where(low > 0)).clip(lower=0.0)

    td_eom = trading_days_from_month_end(df["date"])
    ym = pd.to_datetime(df["date"]).dt.to_period("M")
    td_bom = pd.to_datetime(df["date"]).groupby(ym).cumcount(ascending=True)

    # Exchange-specific roll window:
    # - NG=F: switches right after 3rd-to-last business day -> td_eom in {0, 1, 2}
    # - TTF=F: switches around penultimate/last business day or 1st trading day of new month
    in_roll_window = td_eom <= eom_window_days
    if symbol.upper() == "TTF=F":
        in_roll_window = in_roll_window | (td_bom == 0)

    denom_range = hl_range.clip(lower=0.01)
    gap_ratio = overnight.abs() / denom_range

    # Primary roll rule: inside expiry window AND overnight gap dominates intraday range.
    is_roll = in_roll_window & (overnight.abs() >= min_eom_gap) & (gap_ratio >= gap_to_range_ratio)

    # Guardrail for any off-calendar continuous-contract splice glitch (pure extreme gap).
    is_roll = is_roll | ((overnight.abs() >= extreme_gap_threshold) & (gap_ratio >= 3.0))

    if known_roll_dates:
        is_roll = is_roll | pd.to_datetime(df["date"]).dt.date.isin(known_roll_dates)

    is_roll = is_roll.fillna(False).astype(bool)

    # Estimate total-to-intraday variance ratio kappa strictly on non-roll days.
    non_roll = (~is_roll) & cc_ret.notna() & intraday.notna()
    var_cc = float(cc_ret.loc[non_roll].var(ddof=1)) if int(non_roll.sum()) >= 5 else np.nan
    var_oc = float(intraday.loc[non_roll].var(ddof=1)) if int(non_roll.sum()) >= 5 else np.nan
    if math.isfinite(var_cc) and math.isfinite(var_oc) and var_oc > 1e-12:
        kappa = max(1.0, var_cc / var_oc)
    else:
        kappa = 1.0

    # On roll days, replace the contaminated close-to-close return with variance-scaled intraday
    # return so valid same-day price discovery on the new contract is preserved without jump bias.
    derolled = cc_ret.where(~is_roll, np.sqrt(kappa) * intraday)

    return pd.DataFrame(
        {
            "overnight_return": overnight,
            "intraday_return": intraday,
            "hl_range": hl_range,
            "td_from_eom": td_eom,
            "is_roll_day": is_roll,
            "derolled_log_return": derolled,
            "variance_scale_kappa": kappa,
        },
        index=df.index,
    )


def compute_rogers_satchell_volatility(
    df: pd.DataFrame,
    *,
    window: int = 20,
    min_periods: int | None = None,
    annualization: int = 252,
    scale_to_close_to_close: bool = True,
    is_roll_day: pd.Series | None = None,
) -> pd.Series:
    """Compute annualised rolling Rogers-Satchell (1991) range volatility.

    Uses only intra-bar ``(O_t, H_t, L_t, C_t)`` so it is mathematically invariant to
    inter-day contract roll jumps and unbiased under non-zero drift. When
    ``scale_to_close_to_close=True``, scales by the non-roll empirical ratio of
    close-to-close variance to Rogers-Satchell variance (correcting for overnight variance).
    """
    o = pd.to_numeric(df["open"], errors="coerce").astype("float64")
    h = pd.to_numeric(df["high"], errors="coerce").astype("float64")
    low = pd.to_numeric(df["low"], errors="coerce").astype("float64")
    c = pd.to_numeric(df["close"], errors="coerce").astype("float64")

    valid_bar = (o > 0) & (h > 0) & (low > 0) & (c > 0) & (h > low)
    rs_var = (np.log(h / c) * np.log(h / o) + np.log(low / c) * np.log(low / o)).where(valid_bar)
    rs_var = rs_var.clip(lower=0.0)

    scale = 1.0
    if scale_to_close_to_close:
        cc = np.log(c.where(c > 0) / c.shift(1).where(c.shift(1) > 0))
        mask = valid_bar & cc.notna() & rs_var.notna()
        if is_roll_day is not None:
            mask = mask & (~is_roll_day.astype(bool))
        if int(mask.sum()) >= 10:
            mean_cc2 = float((cc.loc[mask] ** 2).mean())
            mean_rs = float(rs_var.loc[mask].mean())
            if mean_rs > 1e-12 and math.isfinite(mean_cc2):
                scale = max(1.0, mean_cc2 / mean_rs)

    req_periods = min_periods if min_periods is not None else max(5, window // 2)
    rolling_var = rs_var.rolling(window=window, min_periods=req_periods).mean() * scale
    return np.sqrt(rolling_var * annualization)


def compute_bipower_volatility(
    log_returns: pd.Series,
    *,
    window: int = 20,
    min_periods: int | None = None,
    annualization: int = 252,
) -> pd.Series:
    """Compute annualised rolling Bipower Variation volatility (Barndorff-Nielsen & Shephard 2004).

    Model-free estimator of continuous diffusive volatility:
        ``BV_t = (pi / 2) * mean(|r_i| * |r_{i-1}|)``
    Isolated contract roll jumps are automatically dampened without needing a roll calendar.
    """
    abs_r = log_returns.abs()
    prod = abs_r * abs_r.shift(1)
    req_periods = min_periods if min_periods is not None else max(5, window // 2)
    bv_daily = (math.pi / 2.0) * prod.rolling(window=window, min_periods=req_periods).mean()
    return np.sqrt(bv_daily.clip(lower=0.0) * annualization)


# =============================================================================
# 2. OPTION QUOTE HYGIENE, NO-ARBITRAGE AUDIT & INDEPENDENT BS IV
# =============================================================================


def _bs_price_from_forward(
    forward: float,
    strike: float,
    tte: float,
    discount: float,
    sigma: float,
    option_type: str,
) -> float:
    """Black-76 option price given forward F, strike K, time T, discount e^{-rT}, vol sigma."""
    if tte <= 0.0 or sigma <= 0.0:
        intrinsic = (
            max(forward - strike, 0.0) if option_type == "call" else max(strike - forward, 0.0)
        )
        return discount * intrinsic
    sqrt_t = math.sqrt(tte)
    d1 = (math.log(forward / strike) + 0.5 * sigma * sigma * tte) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    if option_type == "call":
        return discount * (forward * norm.cdf(d1) - strike * norm.cdf(d2))
    return discount * (strike * norm.cdf(-d2) - forward * norm.cdf(-d1))


def solve_black76_iv(
    price: float,
    forward: float,
    strike: float,
    tte: float,
    discount: float,
    option_type: str,
    *,
    vol_low: float = 1e-4,
    vol_high: float = 5.0,
) -> float:
    """Invert Black-76 formula for implied volatility using Brent's method; NaN if out of bounds."""
    if not (
        math.isfinite(price)
        and math.isfinite(forward)
        and math.isfinite(strike)
        and math.isfinite(tte)
        and math.isfinite(discount)
        and price > 0.0
        and forward > 0.0
        and strike > 0.0
        and tte > 0.0
        and discount > 0.0
    ):
        return float("nan")

    intrinsic = discount * (
        max(forward - strike, 0.0) if option_type == "call" else max(strike - forward, 0.0)
    )
    upper = discount * (forward if option_type == "call" else strike)
    if price <= intrinsic + 1e-8 or price >= upper - 1e-8:
        return float("nan")

    def _obj(sig: float) -> float:
        return _bs_price_from_forward(forward, strike, tte, discount, sig, option_type) - price

    f_low = _obj(vol_low)
    f_high = _obj(vol_high)
    if f_low * f_high > 0.0:
        return float("nan")
    try:
        return float(brentq(_obj, vol_low, vol_high, xtol=1e-6, maxiter=100))
    except ValueError:
        return float("nan")


def _pv_dividends(
    dividends: Sequence[tuple[float, float]] | None,
    tte: float,
    r: float,
) -> float:
    """Present value of discrete cash dividends ``(t_ex_years, amount)`` up to ``tte``."""
    if not dividends:
        return 0.0
    total = 0.0
    for t_ex, amt in dividends:
        if 0.0 < t_ex <= tte and amt > 0.0:
            total += amt * math.exp(-r * t_ex)
    return total


def audit_option_chain_hygiene(
    chain_df: pd.DataFrame,
    *,
    dividends: Sequence[tuple[float, float]] | None = None,
    max_rel_spread_fresh: float = 0.25,
    max_rel_spread_nbbo: float = 0.20,
    min_tick_tolerance: float = 0.05,
) -> pd.DataFrame:
    """Run static no-arbitrage, put-call parity, and independent BS IV hygiene on an option chain.

    Adds diagnostic columns without mutating/dropping raw quotes:
      - ``rel_spread``: ``(ask - bid) / mid``
      - ``bounds_ok``: passes Merton lower/upper intrinsic bounds (within half-spread + tick tol)
      - ``monotonic_ok``: passes strike monotonicity within each ``(expiry, type)`` slice
      - ``parity_ok``: passes European exact parity (^SPX) or American Merton parity box
      - ``parity_implied_forward``: per-expiry median parity-implied forward (matched pairs)
      - ``bs_iv``: independently inverted Black-76 IV from live ``mid``
      - ``yahoo_iv_suspect``: flags broken Yahoo IV values (e.g. ``<= 1e-3``, ``> 2.5``, or
        diverging > 15 vol pts from ``bs_iv``)
      - ``quote_tier``: ``tier_1_fresh`` | ``tier_2_live_nbbo`` | ``tier_3_stale_or_invalid``
      - ``calibration_weight``: inverse-squared spread weight (0 for ``tier_3_stale_or_invalid``)
    """
    if chain_df.empty:
        return chain_df.copy()

    df = chain_df.copy().reset_index(drop=True)
    spot = pd.to_numeric(df["underlying_price"], errors="coerce")
    strike = pd.to_numeric(df["strike"], errors="coerce")
    bid = pd.to_numeric(df["bid"], errors="coerce")
    ask = pd.to_numeric(df["ask"], errors="coerce")
    mid = pd.to_numeric(df["mid"], errors="coerce")
    tte = pd.to_numeric(df["time_to_expiry_years"], errors="coerce").clip(lower=0.0)
    r = pd.to_numeric(df["risk_free_rate_continuous"], errors="coerce").fillna(0.0)
    oi = pd.to_numeric(df["open_interest"], errors="coerce").fillna(0.0)
    vol = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)
    traded_today = df["traded_today"].fillna(False).astype(bool)

    two_sided = (bid > 0.0) & (ask > bid)
    rel_spread = ((ask - bid) / mid.where(mid > 0.0)).where(two_sided)
    half_spread = (0.5 * (ask - bid)).where(two_sided, 0.0)
    tol = np.maximum(half_spread, min_tick_tolerance)

    # 1. Per-expiry dividend PV & parity-implied forward
    expiry_pv_div: dict[str, float] = {}
    expiry_forward: dict[str, float] = {}
    for expiry, grp in df.groupby("expiry"):
        t_val = float(grp["time_to_expiry_years"].iloc[0])
        r_val = float(grp["risk_free_rate_continuous"].iloc[0])
        if not math.isfinite(r_val):
            r_val = 0.0
        s_val = float(grp["underlying_price"].iloc[0])
        pv_d = _pv_dividends(dividends, t_val, r_val)
        expiry_pv_div[str(expiry)] = pv_d

        # Estimate implied forward from near-ATM two-sided matched call/put pairs.
        calls_g = grp[(grp["type"] == "call") & (grp["bid"] > 0) & (grp["ask"] > grp["bid"])]
        puts_g = grp[(grp["type"] == "put") & (grp["bid"] > 0) & (grp["ask"] > grp["bid"])]
        matched = pd.merge(
            calls_g[["strike", "mid", "traded_today"]],
            puts_g[["strike", "mid", "traded_today"]],
            on="strike",
            suffixes=("_c", "_p"),
        )
        theo_fwd = max((s_val - pv_d) * math.exp(r_val * t_val), 1e-6)
        if not matched.empty:
            near_atm = matched[
                (matched["strike"] >= 0.85 * s_val) & (matched["strike"] <= 1.15 * s_val)
            ]
            use = near_atm if not near_atm.empty else matched
            implied_f = np.exp(r_val * t_val) * (use["mid_c"] - use["mid_p"]) + use["strike"]
            if len(implied_f) == 2:
                # For 2 pairs, median averages an outlier; pick the pair closer to theoretical F.
                closest_idx = (implied_f - theo_fwd).abs().idxmin()
                expiry_forward[str(expiry)] = float(implied_f.loc[closest_idx])
            else:
                expiry_forward[str(expiry)] = float(implied_f.median())
        else:
            expiry_forward[str(expiry)] = theo_fwd

    pv_div_series = df["expiry"].map(expiry_pv_div).astype("float64")
    fwd_series = df["expiry"].map(expiry_forward).astype("float64")
    disc = np.exp(-r * tte)

    # 2. Static Merton lower / upper bounds
    is_call = df["type"] == "call"
    is_amer = df["option_style"] == OptionStyle.AMERICAN.value

    amer_call_lb = np.maximum(spot - strike, np.maximum(spot - pv_div_series - strike * disc, 0.0))
    euro_call_lb = np.maximum((fwd_series - strike) * disc, 0.0)
    call_lb = np.where(is_amer, amer_call_lb, euro_call_lb)

    amer_put_lb = np.maximum(strike - spot, np.maximum(strike * disc - (spot - pv_div_series), 0.0))
    euro_put_lb = np.maximum((strike - fwd_series) * disc, 0.0)
    put_lb = np.where(is_amer, amer_put_lb, euro_put_lb)

    lower_bound = np.where(is_call, call_lb, put_lb)
    upper_bound = np.where(is_call, spot, strike)
    bounds_ok = two_sided & (mid >= lower_bound - tol) & (mid <= upper_bound + tol)

    # 3. Strike monotonicity within each (expiry, type) on bounds-passing two-sided quotes
    monotonic_ok = pd.Series(True, index=df.index, dtype="bool")
    for (_exp, opt_type), grp in df.loc[bounds_ok].groupby(["expiry", "type"]):
        ordered = grp.sort_values("strike")
        mids = ordered["mid"].to_numpy()
        tols = tol.loc[ordered.index].to_numpy()
        bad_idx: list[int] = []
        if len(mids) >= 2:
            if opt_type == "call":
                # Calls must be non-increasing in strike.
                for i in range(1, len(mids)):
                    if mids[i] > mids[i - 1] + (tols[i] + tols[i - 1]):
                        bad_idx.append(int(ordered.index[i]))
            else:
                # Puts must be non-decreasing in strike.
                for i in range(1, len(mids)):
                    if mids[i] + (tols[i] + tols[i - 1]) < mids[i - 1]:
                        bad_idx.append(int(ordered.index[i]))
        if bad_idx:
            monotonic_ok.loc[bad_idx] = False

    # 4. Put-call parity check on matched (expiry, strike) two-sided pairs
    parity_ok = pd.Series(True, index=df.index, dtype="bool")
    for expiry, grp in df.loc[two_sided].groupby("expiry"):
        calls_g = grp[grp["type"] == "call"].set_index("strike")
        puts_g = grp[grp["type"] == "put"].set_index("strike")
        shared = calls_g.index.intersection(puts_g.index)
        if shared.empty:
            continue
        style = str(grp["option_style"].iloc[0])
        s_val = float(grp["underlying_price"].iloc[0])
        t_val = float(grp["time_to_expiry_years"].iloc[0])
        r_val = float(grp["risk_free_rate_continuous"].iloc[0])
        if not math.isfinite(r_val):
            r_val = 0.0
        disc_val = math.exp(-r_val * t_val)
        pv_d = expiry_pv_div[str(expiry)]
        fwd_val = expiry_forward[str(expiry)]

        for k in shared:
            c_row = calls_g.loc[k]
            p_row = puts_g.loc[k]
            if isinstance(c_row, pd.DataFrame):
                c_row = c_row.iloc[0]
            if isinstance(p_row, pd.DataFrame):
                p_row = p_row.iloc[0]
            c_mid = float(c_row["mid"])
            p_mid = float(p_row["mid"])
            c_hs = 0.5 * (float(c_row["ask"]) - float(c_row["bid"]))
            p_hs = 0.5 * (float(p_row["ask"]) - float(p_row["bid"]))
            pair_tol = c_hs + p_hs + 2.0 * min_tick_tolerance
            diff = c_mid - p_mid

            if style == OptionStyle.EUROPEAN.value:
                expected = (fwd_val - float(k)) * disc_val
                ok = abs(diff - expected) <= pair_tol
            else:
                # Merton American parity box with discrete dividends:
                #   S - PV(D) - K <= C - P <= S - K * e^{-rT}
                # Allow small extra margin when negative carry (UNG) shifts forward > S*e^{rT}.
                box_low = s_val - pv_d - float(k) - pair_tol
                box_high = max(s_val, fwd_val * disc_val) - float(k) * disc_val + pair_tol
                ok = box_low <= diff <= box_high

            if not ok:
                bad_rows = grp[(grp["strike"] == k)].index
                parity_ok.loc[bad_rows] = False

    # 5. Independent Black-76 implied volatility on bounds-passing two-sided quotes
    bs_ivs = np.full(len(df), np.nan, dtype="float64")
    for idx in df.index[bounds_ok]:
        bs_ivs[idx] = solve_black76_iv(
            price=float(mid.iloc[idx]),
            forward=float(fwd_series.iloc[idx]),
            strike=float(strike.iloc[idx]),
            tte=float(tte.iloc[idx]),
            discount=float(disc.iloc[idx]),
            option_type=str(df["type"].iloc[idx]),
        )
    bs_iv_series = pd.Series(bs_ivs, index=df.index, dtype="float64")

    yf_iv = pd.to_numeric(df["implied_volatility"], errors="coerce")
    yahoo_iv_suspect = (
        yf_iv.isna()
        | (yf_iv <= 1e-3)
        | (yf_iv > 2.5)
        | (bs_iv_series.notna() & ((yf_iv - bs_iv_series).abs() > 0.15))
    )

    # 6. Tiered quote freshness & inverse-spread calibration weights
    clean_arb = bounds_ok & monotonic_ok & parity_ok
    tier_1 = clean_arb & traded_today & (rel_spread <= max_rel_spread_fresh)
    tier_2 = clean_arb & (~tier_1) & (rel_spread <= max_rel_spread_nbbo) & ((oi > 0) | (vol > 0))

    quote_tier = np.where(
        tier_1,
        "tier_1_fresh",
        np.where(tier_2, "tier_2_live_nbbo", "tier_3_stale_or_invalid"),
    )

    spread_floor = (ask - bid).clip(lower=0.02)
    raw_weight = np.where(
        quote_tier == "tier_1_fresh",
        1.0 / (spread_floor**2),
        np.where(quote_tier == "tier_2_live_nbbo", 0.5 / (spread_floor**2), 0.0),
    )

    df["rel_spread"] = rel_spread
    df["bounds_ok"] = bounds_ok
    df["monotonic_ok"] = monotonic_ok
    df["parity_ok"] = parity_ok
    df["parity_implied_forward"] = fwd_series
    df["bs_iv"] = bs_iv_series
    df["yahoo_iv_suspect"] = yahoo_iv_suspect
    df["quote_tier"] = quote_tier
    df["calibration_weight"] = pd.Series(raw_weight, index=df.index, dtype="float64")
    return df


# =============================================================================
# 3. ASIAN LNG (JKM) OMISSION BOUNDING VIA KEYLESS FRED IMF BENCHMARKS + BRENT
# =============================================================================


@dataclass(frozen=True, slots=True)
class AsianBasisDiagnostics:
    """Empirical diagnostics bounding the omission of daily Asian LNG (JKM) prices."""

    observations: int
    start_date: str
    end_date: str
    level_correlation_asia_europe: float
    return_correlation_asia_europe: float
    r_squared_returns_ttf_only: float
    basis_mean_usd_mmbtu: float
    basis_median_usd_mmbtu: float
    basis_std_usd_mmbtu: float
    basis_p05_usd_mmbtu: float
    basis_p95_usd_mmbtu: float


def fetch_imf_global_lng_benchmarks(
    *,
    start: date | None = None,
    timeout_seconds: float = 15.0,
) -> pd.DataFrame:
    """Download free keyless monthly IMF LNG benchmarks from FRED (Asia, Europe, US HH)."""
    frames: list[pd.DataFrame] = []
    for col_name, url in FRED_IMF_LNG_URLS.items():
        resp = requests.get(url, timeout=timeout_seconds)
        resp.raise_for_status()
        raw = pd.read_csv(io.StringIO(resp.text))
        date_col, val_col = raw.columns[0], raw.columns[1]
        sub = pd.DataFrame(
            {
                "date": pd.to_datetime(raw[date_col], errors="coerce"),
                col_name: pd.to_numeric(raw[val_col], errors="coerce"),
            }
        ).dropna()
        frames.append(sub)

    merged = frames[0]
    for nxt in frames[1:]:
        merged = pd.merge(merged, nxt, on="date", how="inner")

    if start is not None:
        merged = merged[merged["date"] >= pd.Timestamp(start)]
    merged = merged.sort_values("date").reset_index(drop=True)
    merged["asia_europe_basis_usd_mmbtu"] = (
        merged["asia_lng_usd_mmbtu"] - merged["europe_gas_usd_mmbtu"]
    )
    merged["asia_log_return"] = np.log(
        merged["asia_lng_usd_mmbtu"] / merged["asia_lng_usd_mmbtu"].shift(1)
    )
    merged["europe_log_return"] = np.log(
        merged["europe_gas_usd_mmbtu"] / merged["europe_gas_usd_mmbtu"].shift(1)
    )
    return merged


def analyze_asia_europe_basis(imf_df: pd.DataFrame) -> AsianBasisDiagnostics:
    """Quantify how closely European gas (TTF) tracks Asian LNG (JKM) and bound residual basis."""
    df = imf_df.dropna(subset=["asia_lng_usd_mmbtu", "europe_gas_usd_mmbtu"]).sort_values("date")
    if len(df) < 3:
        raise ValueError("Need at least 3 monthly IMF observations to analyze Asia-Europe basis.")

    basis = df["asia_lng_usd_mmbtu"] - df["europe_gas_usd_mmbtu"]
    ret_df = df.dropna(subset=["asia_log_return", "europe_log_return"])

    level_corr = float(df["asia_lng_usd_mmbtu"].corr(df["europe_gas_usd_mmbtu"]))
    ret_corr = float(ret_df["asia_log_return"].corr(ret_df["europe_log_return"]))

    return AsianBasisDiagnostics(
        observations=len(df),
        start_date=pd.Timestamp(df["date"].iloc[0]).date().isoformat(),
        end_date=pd.Timestamp(df["date"].iloc[-1]).date().isoformat(),
        level_correlation_asia_europe=level_corr,
        return_correlation_asia_europe=ret_corr,
        r_squared_returns_ttf_only=ret_corr * ret_corr,
        basis_mean_usd_mmbtu=float(basis.mean()),
        basis_median_usd_mmbtu=float(basis.median()),
        basis_std_usd_mmbtu=float(basis.std(ddof=1)),
        basis_p05_usd_mmbtu=float(basis.quantile(0.05)),
        basis_p95_usd_mmbtu=float(basis.quantile(0.95)),
    )


def compute_brent_oil_indexed_lng(
    brent_usd_bbl: float | pd.Series,
    slope: float = DEFAULT_BRENT_LNG_SLOPE,
) -> float | pd.Series:
    """Compute oil-indexed Asian LNG proxy (USD/MMBtu) from Brent crude (``BZ=F``)."""
    return slope * brent_usd_bbl
