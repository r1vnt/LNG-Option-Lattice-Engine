"""Raw SVI volatility surface fitting per expiry with Gatheral no-arbitrage penalties."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize


@dataclass(frozen=True, slots=True)
class SVIParams:
    """Raw SVI total-variance parameters for a single maturity slice.

    ``w(k) = a + b * (rho * (k - m) + sqrt((k - m)^2 + sigma^2))``
    where ``k = ln(K / F)`` and ``w(k) = sigma_IV(k)^2 * T``.
    """

    expiry: str
    maturity: float
    a: float
    b: float
    rho: float
    m: float
    sigma: float
    rmse_vol: float
    min_butterfly_g: float
    n_points: int


def svi_total_variance(
    k: np.ndarray,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
) -> np.ndarray:
    """Evaluate raw SVI total implied variance w(k)."""
    dk = k - m
    return a + b * (rho * dk + np.sqrt(dk * dk + sigma * sigma))


def svi_derivatives(
    k: np.ndarray,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(w(k), w'(k), w''(k))`` for Gatheral's butterfly no-arbitrage condition."""
    dk = k - m
    s2 = sigma * sigma
    root = np.sqrt(dk * dk + s2)
    w = a + b * (rho * dk + root)
    dw = b * (rho + dk / root)
    d2w = b * s2 / (root * root * root)
    return w, dw, d2w


def butterfly_g(
    k: np.ndarray,
    a: float,
    b: float,
    rho: float,
    m: float,
    sigma: float,
) -> np.ndarray:
    """Evaluate Gatheral's butterfly density function g(k); g(k) >= 0 means no butterfly arb."""
    w, dw, d2w = svi_derivatives(k, a, b, rho, m, sigma)
    w_safe = np.maximum(w, 1e-12)
    term1 = (1.0 - (k * dw) / (2.0 * w_safe)) ** 2
    term2 = 0.25 * (dw * dw) * (1.0 / w_safe + 0.25)
    return term1 - term2 + 0.5 * d2w


def svi_implied_vol(k: np.ndarray, params: SVIParams) -> np.ndarray:
    """Convert SVI total variance w(k) to annualised implied volatility sqrt(w(k) / T)."""
    w = svi_total_variance(k, params.a, params.b, params.rho, params.m, params.sigma)
    return np.sqrt(np.maximum(w, 0.0) / max(params.maturity, 1e-12))


def fit_svi_slice(
    log_moneyness: np.ndarray,
    implied_vols: np.ndarray,
    maturity: float,
    *,
    expiry: str = "",
    weights: np.ndarray | None = None,
    butterfly_penalty: float = 50.0,
    prev_slice: SVIParams | None = None,
    calendar_penalty: float = 50.0,
) -> SVIParams:
    """Fit raw SVI parameters to one expiry slice with wing, butterfly, and calendar penalties."""
    k = np.asarray(log_moneyness, dtype=np.float64)
    iv = np.asarray(implied_vols, dtype=np.float64)
    valid = np.isfinite(k) & np.isfinite(iv) & (iv > 1e-4)
    k = k[valid]
    iv = iv[valid]
    if len(k) < 3:
        raise ValueError(f"Need at least 3 valid IV quotes to fit SVI (got {len(k)})")

    if weights is not None:
        w_obs = np.asarray(weights, dtype=np.float64)[valid]
        w_obs = np.where(np.isfinite(w_obs) & (w_obs > 0.0), w_obs, 1.0)
    else:
        w_obs = np.ones_like(k)
    w_obs = w_obs / np.mean(w_obs)

    w_mkt = (iv * iv) * maturity
    k_grid = np.linspace(min(-1.0, float(k.min()) - 0.3), max(1.0, float(k.max()) + 0.3), 121)

    prev_w_grid = (
        svi_total_variance(
            k_grid, prev_slice.a, prev_slice.b, prev_slice.rho, prev_slice.m, prev_slice.sigma
        )
        if prev_slice is not None
        else None
    )

    # Unconstrained parameterization: (a, log_b, atanh_rho, m, log_sigma)
    w_med = max(float(np.median(w_mkt)), 1e-6)
    inv_w2 = 1.0 / (w_med * w_med)
    x0 = np.array([0.5 * w_med, math.log(max(0.2 * w_med, 1e-3)), -0.25, 0.0, math.log(0.15)])

    def _unpack(x: np.ndarray) -> tuple[float, float, float, float, float]:
        a = float(x[0])
        b = float(math.exp(np.clip(x[1], -12.0, 4.0)))
        rho = float(0.999 * math.tanh(x[2]))
        m = float(np.clip(x[3], -2.0, 2.0))
        sigma = float(math.exp(np.clip(x[4], -8.0, 2.0)))
        return a, b, rho, m, sigma

    def _objective(x: np.ndarray) -> float:
        a, b, rho, m, sigma = _unpack(x)
        w_pred = svi_total_variance(k, a, b, rho, m, sigma)
        # Scale loss by 1 / w_med^2 so gradients remain O(1) across all maturities T.
        loss = float(np.mean(w_obs * ((w_pred - w_mkt) ** 2))) * inv_w2

        # 1. Positivity constraint: min w(k) = a + b * sigma * sqrt(1 - rho^2) >= 1e-6
        min_w = a + b * sigma * math.sqrt(max(1.0 - rho * rho, 1e-12))
        if min_w < 1e-6:
            loss += 1e4 * ((1e-6 - min_w) ** 2) * inv_w2

        # 2. Roger Lee wing bound: b * (1 + |rho|) <= 4.0
        wing = b * (1.0 + abs(rho))
        if wing > 4.0:
            loss += 1e3 * (wing - 4.0) ** 2

        # 3. Gatheral butterfly no-arbitrage penalty: g(k) >= 0 on dense grid
        g_vals = butterfly_g(k_grid, a, b, rho, m, sigma)
        neg_g = np.minimum(g_vals, 0.0)
        if np.any(neg_g < 0.0):
            loss += butterfly_penalty * float(np.mean(neg_g * neg_g))

        # 4. Calendar spread no-arbitrage penalty: w(k, T) >= w(k, T_prev)
        if prev_w_grid is not None:
            w_cur_grid = svi_total_variance(k_grid, a, b, rho, m, sigma)
            cal_viol = np.minimum(w_cur_grid - prev_w_grid, 0.0)
            if np.any(cal_viol < 0.0):
                loss += calendar_penalty * float(np.mean(cal_viol * cal_viol)) * inv_w2

        return loss

    res_p = minimize(_objective, x0, method="Nelder-Mead", options={"maxiter": 600})
    res = minimize(_objective, res_p.x, method="BFGS", options={"maxiter": 400, "gtol": 1e-8})
    best_x = res.x if res.fun <= res_p.fun else res_p.x
    a, b, rho, m, sigma = _unpack(best_x)

    w_fit = np.maximum(svi_total_variance(k, a, b, rho, m, sigma), 1e-12)
    iv_fit = np.sqrt(w_fit / max(maturity, 1e-12))
    rmse_vol = float(np.sqrt(np.mean((iv_fit - iv) ** 2)))
    min_g = float(np.min(butterfly_g(k_grid, a, b, rho, m, sigma)))

    return SVIParams(
        expiry=expiry,
        maturity=maturity,
        a=a,
        b=b,
        rho=rho,
        m=m,
        sigma=sigma,
        rmse_vol=rmse_vol,
        min_butterfly_g=min_g,
        n_points=int(len(k)),
    )


def fit_svi_surface(
    chain_df: pd.DataFrame,
    *,
    iv_col: str = "iv_model",
    log_moneyness_col: str = "log_forward_moneyness",
    weight_col: str | None = "calibration_weight",
    min_points_per_expiry: int = 5,
) -> list[SVIParams]:
    """Fit no-arbitrage SVI slices sequentially from nearest to farthest expiry."""
    if chain_df.empty:
        return []

    slices: list[SVIParams] = []
    ordered_expiries = (
        chain_df[["expiry", "time_to_expiry_years"]]
        .drop_duplicates()
        .sort_values("time_to_expiry_years")
    )
    prev_slice: SVIParams | None = None

    for _, meta_row in ordered_expiries.iterrows():
        exp = str(meta_row["expiry"])
        tte = float(meta_row["time_to_expiry_years"])
        if tte <= 0.0:
            continue
        sub = chain_df[chain_df["expiry"] == exp]
        sub = sub[sub[iv_col].notna() & sub[log_moneyness_col].notna()]
        if len(sub) < min_points_per_expiry:
            continue

        weights = sub[weight_col].to_numpy() if (weight_col and weight_col in sub.columns) else None
        fitted = fit_svi_slice(
            sub[log_moneyness_col].to_numpy(),
            sub[iv_col].to_numpy(),
            tte,
            expiry=exp,
            weights=weights,
            prev_slice=prev_slice,
        )
        slices.append(fitted)
        prev_slice = fitted

    return slices
