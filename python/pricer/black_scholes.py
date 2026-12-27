"""Vectorized PyTorch Merton Black-Scholes pricing, Greeks, and European implied vol."""

from __future__ import annotations

import math

import torch

_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)


def _as_tensor(
    value: float | torch.Tensor,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(device=device or value.device, dtype=dtype or value.dtype)
    return torch.as_tensor(value, device=device, dtype=dtype or torch.float64)


def norm_pdf(x: torch.Tensor) -> torch.Tensor:
    """Standard normal density phi(x)."""
    return _INV_SQRT_2PI * torch.exp(-0.5 * x * x)


def norm_cdf(x: torch.Tensor) -> torch.Tensor:
    """Standard normal cumulative distribution function Phi(x)."""
    return 0.5 * torch.erfc(-x * _INV_SQRT_2)


def bs_price(
    spot: float | torch.Tensor,
    strike: float | torch.Tensor,
    maturity: float | torch.Tensor,
    rate: float | torch.Tensor,
    volatility: float | torch.Tensor,
    *,
    yield_q: float | torch.Tensor = 0.0,
    is_call: bool | torch.Tensor = True,
) -> torch.Tensor:
    """Merton Black-Scholes European option price supporting continuous yield q (incl. q < 0)."""
    ref = next(
        (
            v
            for v in (spot, strike, maturity, rate, volatility, yield_q)
            if isinstance(v, torch.Tensor)
        ),
        None,
    )
    device = ref.device if ref is not None else torch.device("cpu")
    dtype = ref.dtype if ref is not None else torch.float64

    s = _as_tensor(spot, device=device, dtype=dtype)
    k = _as_tensor(strike, device=device, dtype=dtype)
    t = _as_tensor(maturity, device=device, dtype=dtype)
    r = _as_tensor(rate, device=device, dtype=dtype)
    q = _as_tensor(yield_q, device=device, dtype=dtype)
    sig = _as_tensor(volatility, device=device, dtype=dtype)
    call_mask = (
        is_call.to(device=device, dtype=torch.bool)
        if isinstance(is_call, torch.Tensor)
        else torch.as_tensor(is_call, device=device, dtype=torch.bool)
    )

    s, k, t, r, q, sig, call_mask = torch.broadcast_tensors(s, k, t, r, q, sig, call_mask)

    eps = torch.finfo(dtype).eps
    safe_t = torch.clamp(t, min=eps)
    safe_sig = torch.clamp(sig, min=1e-12)
    sqrt_t = torch.sqrt(safe_t)
    sig_sqrt_t = safe_sig * sqrt_t

    d1 = (
        torch.log(torch.clamp(s, min=eps) / torch.clamp(k, min=eps))
        + (r - q + 0.5 * safe_sig * safe_sig) * safe_t
    ) / sig_sqrt_t
    d2 = d1 - sig_sqrt_t

    disc_q = torch.exp(-q * safe_t)
    disc_r = torch.exp(-r * safe_t)

    call_val = s * disc_q * norm_cdf(d1) - k * disc_r * norm_cdf(d2)
    put_val = k * disc_r * norm_cdf(-d2) - s * disc_q * norm_cdf(-d1)
    bs_val = torch.where(call_mask, call_val, put_val)

    # Exact boundary for T <= 0
    intrinsic = torch.where(call_mask, torch.clamp(s - k, min=0.0), torch.clamp(k - s, min=0.0))
    return torch.where(t <= 0.0, intrinsic, bs_val)


def bs_greeks(
    spot: float | torch.Tensor,
    strike: float | torch.Tensor,
    maturity: float | torch.Tensor,
    rate: float | torch.Tensor,
    volatility: float | torch.Tensor,
    *,
    yield_q: float | torch.Tensor = 0.0,
    is_call: bool | torch.Tensor = True,
) -> dict[str, torch.Tensor]:
    """Analytical Merton Black-Scholes price and Greeks (delta, gamma, vega, theta, rho)."""
    ref = next(
        (
            v
            for v in (spot, strike, maturity, rate, volatility, yield_q)
            if isinstance(v, torch.Tensor)
        ),
        None,
    )
    device = ref.device if ref is not None else torch.device("cpu")
    dtype = ref.dtype if ref is not None else torch.float64

    s = _as_tensor(spot, device=device, dtype=dtype)
    k = _as_tensor(strike, device=device, dtype=dtype)
    t = _as_tensor(maturity, device=device, dtype=dtype)
    r = _as_tensor(rate, device=device, dtype=dtype)
    q = _as_tensor(yield_q, device=device, dtype=dtype)
    sig = _as_tensor(volatility, device=device, dtype=dtype)
    call_mask = (
        is_call.to(device=device, dtype=torch.bool)
        if isinstance(is_call, torch.Tensor)
        else torch.as_tensor(is_call, device=device, dtype=torch.bool)
    )

    s, k, t, r, q, sig, call_mask = torch.broadcast_tensors(s, k, t, r, q, sig, call_mask)

    safe_t = torch.clamp(t, min=1e-12)
    safe_sig = torch.clamp(sig, min=1e-12)
    sqrt_t = torch.sqrt(safe_t)
    sig_sqrt_t = safe_sig * sqrt_t

    d1 = (
        torch.log(torch.clamp(s, min=1e-12) / k) + (r - q + 0.5 * safe_sig * safe_sig) * safe_t
    ) / sig_sqrt_t
    d2 = d1 - sig_sqrt_t

    disc_q = torch.exp(-q * safe_t)
    disc_r = torch.exp(-r * safe_t)
    pdf_d1 = norm_pdf(d1)
    cdf_d1 = norm_cdf(d1)
    cdf_d2 = norm_cdf(d2)
    cdf_neg_d1 = norm_cdf(-d1)
    cdf_neg_d2 = norm_cdf(-d2)

    call_price = s * disc_q * cdf_d1 - k * disc_r * cdf_d2
    put_price = k * disc_r * cdf_neg_d2 - s * disc_q * cdf_neg_d1
    price = torch.where(call_mask, call_price, put_price)

    delta = torch.where(call_mask, disc_q * cdf_d1, -disc_q * cdf_neg_d1)
    gamma = (disc_q * pdf_d1) / (s * sig_sqrt_t)
    vega = s * disc_q * pdf_d1 * sqrt_t

    common_theta = -(s * disc_q * pdf_d1 * safe_sig) / (2.0 * sqrt_t)
    theta_call = common_theta + q * s * disc_q * cdf_d1 - r * k * disc_r * cdf_d2
    theta_put = common_theta - q * s * disc_q * cdf_neg_d1 + r * k * disc_r * cdf_neg_d2
    theta = torch.where(call_mask, theta_call, theta_put)

    rho = torch.where(call_mask, k * safe_t * disc_r * cdf_d2, -k * safe_t * disc_r * cdf_neg_d2)
    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "rho": rho,
    }


@torch.no_grad()
def bs_implied_vol(
    market_price: torch.Tensor,
    spot: float | torch.Tensor,
    strike: float | torch.Tensor,
    maturity: float | torch.Tensor,
    rate: float | torch.Tensor,
    *,
    yield_q: float | torch.Tensor = 0.0,
    is_call: bool | torch.Tensor = True,
    vol_low: float = 1e-4,
    vol_high: float = 5.0,
    tol: float = 1e-7,
    max_iter: int = 50,
) -> torch.Tensor:
    """Vectorized safeguarded Newton-Bisection European implied volatility solver on Torch."""
    device = market_price.device
    dtype = market_price.dtype

    p_mkt = market_price
    s = _as_tensor(spot, device=device, dtype=dtype)
    k = _as_tensor(strike, device=device, dtype=dtype)
    t = _as_tensor(maturity, device=device, dtype=dtype)
    r = _as_tensor(rate, device=device, dtype=dtype)
    q = _as_tensor(yield_q, device=device, dtype=dtype)
    call_mask = (
        is_call.to(device=device, dtype=torch.bool)
        if isinstance(is_call, torch.Tensor)
        else torch.as_tensor(is_call, device=device, dtype=torch.bool)
    )
    p_mkt, s, k, t, r, q, call_mask = torch.broadcast_tensors(p_mkt, s, k, t, r, q, call_mask)

    disc_q = torch.exp(-q * t)
    disc_r = torch.exp(-r * t)
    intrinsic = torch.where(
        call_mask,
        torch.clamp(s * disc_q - k * disc_r, min=0.0),
        torch.clamp(k * disc_r - s * disc_q, min=0.0),
    )
    upper = torch.where(call_mask, s * disc_q, k * disc_r)
    valid = (t > 0.0) & (p_mkt > intrinsic + 1e-10) & (p_mkt < upper - 1e-10)

    lo = torch.full_like(p_mkt, vol_low)
    hi = torch.full_like(p_mkt, vol_high)
    sigma = torch.full_like(p_mkt, 0.30)

    for _ in range(max_iter):
        g = bs_greeks(s, k, t, r, sigma, yield_q=q, is_call=call_mask)
        diff = g["price"] - p_mkt
        if bool((diff.abs()[valid] < tol).all()) if valid.any() else True:
            break

        # Shrink bracket
        lo = torch.where(diff < 0.0, sigma, lo)
        hi = torch.where(diff > 0.0, sigma, hi)

        vega = g["vega"]
        newton_ok = vega > 1e-10
        cand = torch.where(newton_ok, sigma - diff / torch.clamp(vega, min=1e-10), 0.5 * (lo + hi))
        in_bracket = (cand > lo) & (cand < hi)
        sigma = torch.where(in_bracket, cand, 0.5 * (lo + hi))

    return torch.where(valid, sigma, torch.full_like(p_mkt, float("nan")))
