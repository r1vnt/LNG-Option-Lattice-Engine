"""Delta-hedging backtest around Cheniere ex-dividend dates: Tree AAD vs Black-Scholes.

Quantifies P&L (in dollars per 100-share contract) for a short Cheniere call hedged daily
through a quarterly ex-dividend date using:
  1. Discrete-dividend American tree deltas (C++ AAD ``_lattice.price_adjoint_single``)
     and optimal early-exercise assignment tracking.
  2. Naive continuous-yield Black-Scholes deltas (``_lattice.black_scholes_greeks``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from pricer import _lattice


@dataclass(frozen=True, slots=True)
class HedgingEpisodeResult:
    """Hedging P&L summary for one ex-dividend window (in dollars per 100-share contract)."""

    episode: str
    ex_date: str
    spot_start: float
    strike: float
    dividend: float
    exercised_early: bool
    pnl_tree_per_contract: float
    pnl_bs_per_contract: float
    diff_tree_minus_bs_per_contract: float


def simulate_exdiv_hedge_path(
    spots_path: np.ndarray,
    *,
    ex_step: int,
    strike: float,
    dividend: float,
    rate: float,
    vol: float,
    steps_tree: int = 200,
    contract_multiplier: float = 100.0,
) -> tuple[float, float, bool]:
    """Delta-hedge a short call daily along ``spots_path`` through an ex-dividend date.

    ``spots_path`` has length ``M + 1`` (trading days ``0 .. M``), where the stock goes
    ex-dividend between day ``ex_step - 1`` (cum-div) and day ``ex_step`` (ex-div).
    The holder is assumed to exercise optimally at the close of ``ex_step - 1`` whenever
    immediate exercise beats continuation value on the American lattice.

    Returns:
        ``(pnl_tree_per_contract, pnl_bs_per_contract, exercised_early)``
    """
    m_days = len(spots_path) - 1
    dt_day = 1.0 / 252.0
    t_total = m_days * dt_day
    t_ex_0 = ex_step * dt_day
    cfg = _lattice.TreeConfig(steps_tree, _lattice.TreeMethod.CRR)

    s0 = float(spots_path[0])
    q_eq = -math.log(max((s0 - dividend * math.exp(-rate * t_ex_0)) / s0, 1e-6)) / max(
        t_total, 1e-6
    )

    opt_amer = _lattice.OptionSpec(
        strike, t_total, _lattice.OptionType.Call, _lattice.OptionStyle.American
    )
    opt_euro = _lattice.OptionSpec(
        strike, t_total, _lattice.OptionType.Call, _lattice.OptionStyle.European
    )
    mkt_disc = _lattice.Market(s0, rate, 0.0, vol)
    mkt_bs = _lattice.Market(s0, rate, q_eq, vol)

    # Collect initial American option premium (realistic market sale price) for both desks
    # so the difference isolates hedging & early-exercise management purely.
    aad0 = _lattice.price_adjoint_single(
        opt_amer, mkt_disc, [_lattice.Dividend(t_ex_0, dividend)], cfg
    )
    bs0 = _lattice.black_scholes_greeks(opt_euro, mkt_bs)

    prem0 = aad0.price
    delta_t = aad0.delta
    delta_b = bs0.delta
    cash_t = prem0 - delta_t * s0
    cash_b = prem0 - delta_b * s0

    exercised = False
    for day in range(1, m_days + 1):
        cash_t *= math.exp(rate * dt_day)
        cash_b *= math.exp(rate * dt_day)
        s_now = float(spots_path[day])

        # Long stock hedge receives the cash dividend on the ex-dividend open!
        if day == ex_step:
            cash_t += delta_t * dividend
            cash_b += delta_b * dividend

        rem_t = (m_days - day) * dt_day

        # Check optimal early exercise at the close of day == ex_step - 1 (cum-dividend)
        if day == ex_step - 1:
            rem_after_ex = (m_days - ex_step) * dt_day
            cont_ex = _lattice.price_tree(
                _lattice.OptionSpec(
                    strike,
                    max(rem_after_ex, 1e-6),
                    _lattice.OptionType.Call,
                    _lattice.OptionStyle.American,
                ),
                _lattice.Market(max(s_now - dividend, 1e-6), rate, 0.0, vol),
                [],
                cfg,
            )
            if (s_now - strike) > cont_ex + 1e-6:
                # Counterparty exercises call! Short delivers share at strike K.
                exercised = True
                pnl_t = cash_t + delta_t * s_now - (s_now - strike)
                pnl_b = cash_b + delta_b * s_now - (s_now - strike)
                return pnl_t * contract_multiplier, pnl_b * contract_multiplier, True

        if day < m_days:
            divs_rem = (
                [_lattice.Dividend((ex_step - day) * dt_day, dividend)] if day < ex_step else []
            )
            aad_k = _lattice.price_adjoint_single(
                _lattice.OptionSpec(
                    strike, rem_t, _lattice.OptionType.Call, _lattice.OptionStyle.American
                ),
                _lattice.Market(s_now, rate, 0.0, vol),
                divs_rem,
                cfg,
            )
            bs_k = _lattice.black_scholes_greeks(
                _lattice.OptionSpec(
                    strike, rem_t, _lattice.OptionType.Call, _lattice.OptionStyle.European
                ),
                _lattice.Market(s_now, rate, q_eq if day < ex_step else 0.0, vol),
            )
            cash_t -= (aad_k.delta - delta_t) * s_now
            cash_b -= (bs_k.delta - delta_b) * s_now
            delta_t = aad_k.delta
            delta_b = bs_k.delta

    s_end = float(spots_path[-1])
    payoff_end = max(s_end - strike, 0.0)
    pnl_t = cash_t + delta_t * s_end - payoff_end
    pnl_b = cash_b + delta_b * s_end - payoff_end
    return pnl_t * contract_multiplier, pnl_b * contract_multiplier, exercised


def run_historical_lng_hedging_backtest(
    lng_prices: pd.DataFrame,
    lng_dividends: pd.DataFrame,
    *,
    moneyness: float = 0.90,
    rate: float = 0.043,
    days_before_ex: int = 15,
    days_after_ex: int = 7,
    n_episodes: int = 12,
) -> pd.DataFrame:
    """Backtest Tree-AAD vs BS delta-hedging across real historical Cheniere ex-dividend dates."""
    px = lng_prices.copy()
    px["date"] = pd.to_datetime(px["date"])
    px = px.sort_values("date").reset_index(drop=True)
    divs = lng_dividends.copy()
    divs["ex_date"] = pd.to_datetime(divs["ex_date"])
    divs = divs[divs["status"] == "historical"].sort_values("ex_date").tail(n_episodes)

    rows: list[dict[str, object]] = []
    for _, drow in divs.iterrows():
        ex_dt = drow["ex_date"]
        div_amt = float(drow["amount"])
        idx_matches = px.index[px["date"] >= ex_dt]
        if len(idx_matches) == 0:
            continue
        ex_idx = int(idx_matches[0])
        start_idx = ex_idx - days_before_ex
        end_idx = ex_idx + days_after_ex
        if start_idx < 30 or end_idx >= len(px):
            continue

        window_closes = px.loc[start_idx:end_idx, "close"].to_numpy(dtype=np.float64)
        # Estimate trailing 60-day realised volatility entering the window
        trail = px.loc[max(0, start_idx - 60) : start_idx, "log_return"].dropna()
        vol_est = float(trail.std(ddof=1) * math.sqrt(252.0)) if len(trail) >= 15 else 0.28
        vol_est = float(np.clip(vol_est, 0.15, 0.70))

        s0 = float(window_closes[0])
        strike = round(s0 * moneyness, 1)
        pnl_t, pnl_b, ex_flag = simulate_exdiv_hedge_path(
            window_closes,
            ex_step=days_before_ex,
            strike=strike,
            dividend=div_amt,
            rate=rate,
            vol=vol_est,
        )
        rows.append(
            {
                "ex_date": ex_dt.strftime("%Y-%m-%d"),
                "spot_start": round(s0, 2),
                "strike": strike,
                "dividend": div_amt,
                "trailing_vol_pct": round(vol_est * 100.0, 1),
                "exercised_early": ex_flag,
                "pnl_tree_usd_contract": round(pnl_t, 2),
                "pnl_bs_usd_contract": round(pnl_b, 2),
                "tree_advantage_usd_contract": round(pnl_t - pnl_b, 2),
                "abs_err_tree_usd": round(abs(pnl_t), 2),
                "abs_err_bs_usd": round(abs(pnl_b), 2),
            }
        )

    return pd.DataFrame(rows)


def run_monte_carlo_exdiv_hedging(
    *,
    spot: float = 314.60,
    strike: float = 280.0,
    dividend: float = 0.625,
    rate: float = 0.043,
    vol: float = 0.2642,
    days_before_ex: int = 20,
    days_after_ex: int = 7,
    n_paths: int = 120,
    seed: int = 2026,
) -> pd.DataFrame:
    """Monte Carlo hedging comparison on Cheniere Feb-2027-style short call across ex-date."""
    rng = np.random.default_rng(seed)
    m_days = days_before_ex + days_after_ex
    dt_day = 1.0 / 252.0
    drift = (rate - 0.5 * vol * vol) * dt_day
    diff = vol * math.sqrt(dt_day)

    rows: list[dict[str, object]] = []
    for p_idx in range(n_paths):
        z = rng.standard_normal(m_days)
        path = np.empty(m_days + 1, dtype=np.float64)
        path[0] = spot
        for d in range(1, m_days + 1):
            s_next = path[d - 1] * math.exp(drift + diff * z[d - 1])
            if d == days_before_ex:
                s_next = max(s_next - dividend, 1e-6)
            path[d] = s_next

        pnl_t, pnl_b, ex_flag = simulate_exdiv_hedge_path(
            path,
            ex_step=days_before_ex,
            strike=strike,
            dividend=dividend,
            rate=rate,
            vol=vol,
            steps_tree=150,
        )
        rows.append(
            {
                "path": p_idx,
                "exercised_early": ex_flag,
                "pnl_tree_usd_contract": pnl_t,
                "pnl_bs_usd_contract": pnl_b,
                "abs_err_tree_usd": abs(pnl_t),
                "abs_err_bs_usd": abs(pnl_b),
            }
        )
    return pd.DataFrame(rows)
