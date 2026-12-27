"""Batched American/European implied volatility solver: safeguarded Newton + bisection fallback."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

from pricer.dividends import dividends_to_csr, dividends_to_padded_tensors
from pricer.torch_tree import price_tree_torch


def implied_vol_cpp(
    market_prices: np.ndarray,
    spots: np.ndarray,
    strikes: np.ndarray,
    maturities: np.ndarray,
    rates: np.ndarray,
    *,
    yields: np.ndarray | None = None,
    is_call: np.ndarray | None = None,
    is_american: np.ndarray | None = None,
    per_option_dividends: Sequence[Sequence[tuple[float, float]]] | None = None,
    steps: int = 200,
    method: str = "crr",
    vol_low: float = 0.01,
    vol_high: float = 3.0,
    tol: float = 5e-4,
    max_iter: int = 50,
    vega_min: float = 1e-6,
    num_threads: int = 0,
    return_converged: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Invert American/European implied volatility via C++ OpenMP AAD Newton + bisection fallback.

    Uses ``pricer._lattice.price_adjoint`` to obtain exact price AND vega in one reverse sweep
    per Newton iteration, falling back to bisection whenever a step leaves the bracket.
    """
    from pricer import _lattice

    n = len(market_prices)
    p_mkt = np.asarray(market_prices, dtype=np.float64)
    s = np.broadcast_to(np.asarray(spots, dtype=np.float64), (n,)).copy()
    k = np.broadcast_to(np.asarray(strikes, dtype=np.float64), (n,)).copy()
    t = np.broadcast_to(np.asarray(maturities, dtype=np.float64), (n,)).copy()
    r = np.broadcast_to(np.asarray(rates, dtype=np.float64), (n,)).copy()
    q = (
        np.zeros(n, dtype=np.float64)
        if yields is None
        else np.broadcast_to(np.asarray(yields, dtype=np.float64), (n,)).copy()
    )
    call_u8 = (
        np.ones(n, dtype=np.uint8)
        if is_call is None
        else np.broadcast_to(np.asarray(is_call, dtype=np.uint8), (n,)).copy()
    )
    amer_u8 = (
        np.ones(n, dtype=np.uint8)
        if is_american is None
        else np.broadcast_to(np.asarray(is_american, dtype=np.uint8), (n,)).copy()
    )

    div_offsets = div_times = div_amounts = None
    if per_option_dividends is not None:
        div_offsets, div_times, div_amounts = dividends_to_csr(per_option_dividends)

    tree_method = (
        _lattice.TreeMethod.LeisenReimer
        if method.strip().lower() in {"lr", "leisen_reimer", "leisenreimer"}
        else _lattice.TreeMethod.CRR
    )

    # Respect the CRR no-arbitrage stability floor: sigma * sqrt(dt) > |r - q| * dt
    dt = np.maximum(t, 1e-12) / float(max(steps, 1))
    crr_floor = np.abs(r - q) * np.sqrt(dt) * 1.05 + 1e-3
    lo = np.maximum(vol_low, crr_floor)
    hi = np.maximum(np.full(n, vol_high, dtype=np.float64), lo + 0.5)
    p_lo = _lattice.price_batch(
        s,
        k,
        t,
        r,
        q,
        lo,
        call_u8,
        amer_u8,
        div_offsets,
        div_times,
        div_amounts,
        steps,
        tree_method,
        num_threads,
    )
    p_hi = _lattice.price_batch(
        s,
        k,
        t,
        r,
        q,
        hi,
        call_u8,
        amer_u8,
        div_offsets,
        div_times,
        div_amounts,
        steps,
        tree_method,
        num_threads,
    )
    valid = np.isfinite(p_mkt) & (t > 0.0) & (p_mkt > p_lo + 1e-10) & (p_mkt < p_hi - 1e-10)

    sigma = np.full(n, 0.30, dtype=np.float64)
    converged = ~valid

    for _ in range(max_iter):
        if bool(converged.all()):
            break
        res = _lattice.price_adjoint(
            s,
            k,
            t,
            r,
            q,
            sigma,
            call_u8,
            amer_u8,
            div_offsets,
            div_times,
            div_amounts,
            steps,
            tree_method,
            num_threads,
        )
        diff = res["price"] - p_mkt
        vega = res["vega"]

        newly_conv = (~converged) & (np.abs(diff) <= tol)
        converged = converged | newly_conv
        if bool(converged.all()):
            break

        active = ~converged
        lo = np.where(active & (diff < 0.0), sigma, lo)
        hi = np.where(active & (diff > 0.0), sigma, hi)

        newton_ok = active & (vega > vega_min)
        cand = np.where(newton_ok, sigma - diff / np.where(newton_ok, vega, 1.0), 0.5 * (lo + hi))
        in_bracket = (cand > lo) & (cand < hi)
        next_sigma = np.where(in_bracket, cand, 0.5 * (lo + hi))
        sigma = np.where(active, next_sigma, sigma)

        if bool((hi[active] - lo[active] <= min(tol, 1e-6)).all()) if active.any() else True:
            break

    # Final convergence check: price error <= tol (or tight bracket) on valid quotes.
    final_prices = _lattice.price_batch(
        s,
        k,
        t,
        r,
        q,
        sigma,
        call_u8,
        amer_u8,
        div_offsets,
        div_times,
        div_amounts,
        steps,
        tree_method,
        num_threads,
    )
    conv_flags = valid & (np.abs(final_prices - p_mkt) <= max(tol, 1e-5))
    iv_out = np.where(valid, sigma, np.nan)
    if return_converged:
        return iv_out, conv_flags
    return iv_out


def implied_vol_torch(
    market_prices: torch.Tensor,
    spots: float | torch.Tensor,
    strikes: float | torch.Tensor,
    maturities: float | torch.Tensor,
    rates: float | torch.Tensor,
    *,
    yields: float | torch.Tensor = 0.0,
    is_call: bool | torch.Tensor = True,
    is_american: bool | torch.Tensor = True,
    per_option_dividends: Sequence[Sequence[tuple[float, float]]] | None = None,
    steps: int = 200,
    method: str = "crr",
    vol_low: float = 0.01,
    vol_high: float = 3.0,
    tol: float = 5e-4,
    max_iter: int = 50,
    vega_min: float = 1e-6,
    return_converged: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Invert American/European IV via PyTorch batched Newton + bisection (CPU/CUDA)."""
    device = market_prices.device
    dtype = market_prices.dtype
    n = int(market_prices.shape[0])

    div_t, div_a = (
        dividends_to_padded_tensors(per_option_dividends, device=device, dtype=dtype)
        if per_option_dividends is not None
        else (None, None)
    )

    t_ten = (
        maturities.to(device=device, dtype=dtype)
        if isinstance(maturities, torch.Tensor)
        else torch.full((n,), float(maturities), device=device, dtype=dtype)
    )
    r_ten = (
        rates.to(device=device, dtype=dtype)
        if isinstance(rates, torch.Tensor)
        else torch.full((n,), float(rates), device=device, dtype=dtype)
    )
    q_ten = (
        yields.to(device=device, dtype=dtype)
        if isinstance(yields, torch.Tensor)
        else torch.full((n,), float(yields), device=device, dtype=dtype)
    )
    dt_ten = torch.clamp(t_ten, min=1e-12) / float(max(steps, 1))
    crr_floor = torch.abs(r_ten - q_ten) * torch.sqrt(dt_ten) * 1.05 + 1e-3
    lo = torch.clamp(crr_floor, min=vol_low)
    hi = torch.clamp(torch.full((n,), vol_high, device=device, dtype=dtype), min=vol_high)
    hi = torch.maximum(hi, lo + 0.5)

    with torch.no_grad():
        p_lo = price_tree_torch(
            spots,
            strikes,
            maturities,
            rates,
            lo,
            yield_q=yields,
            is_call=is_call,
            is_american=is_american,
            div_times=div_t,
            div_amounts=div_a,
            steps=steps,
            method=method,
        )
        p_hi = price_tree_torch(
            spots,
            strikes,
            maturities,
            rates,
            hi,
            yield_q=yields,
            is_call=is_call,
            is_american=is_american,
            div_times=div_t,
            div_amounts=div_a,
            steps=steps,
            method=method,
        )

    valid = (
        torch.isfinite(market_prices)
        & (t_ten > 0.0)
        & (market_prices > p_lo + 1e-10)
        & (market_prices < p_hi - 1e-10)
    )

    sigma = torch.full((n,), 0.30, device=device, dtype=dtype)
    converged = ~valid

    for _ in range(max_iter):
        if bool(converged.all()):
            break
        sig_leaf = sigma.detach().clone().requires_grad_(True)
        prices = price_tree_torch(
            spots,
            strikes,
            maturities,
            rates,
            sig_leaf,
            yield_q=yields,
            is_call=is_call,
            is_american=is_american,
            div_times=div_t,
            div_amounts=div_a,
            steps=steps,
            method=method,
        )
        vega = torch.autograd.grad(prices.sum(), (sig_leaf,))[0]

        with torch.no_grad():
            diff = prices.detach() - market_prices
            converged = converged | ((~converged) & (diff.abs() <= tol))
            if bool(converged.all()):
                break
            active = ~converged
            lo = torch.where(active & (diff < 0.0), sigma, lo)
            hi = torch.where(active & (diff > 0.0), sigma, hi)

            newton_ok = active & (vega > vega_min)
            safe_vega = torch.where(newton_ok, vega, torch.ones_like(vega))
            cand = torch.where(newton_ok, sigma - diff / safe_vega, 0.5 * (lo + hi))
            in_bracket = (cand > lo) & (cand < hi)
            next_sigma = torch.where(in_bracket, cand, 0.5 * (lo + hi))
            sigma = torch.where(active, next_sigma, sigma)

            if active.any() and bool((hi[active] - lo[active] <= min(tol, 1e-6)).all()):
                break

    with torch.no_grad():
        final_p = price_tree_torch(
            spots,
            strikes,
            maturities,
            rates,
            sigma,
            yield_q=yields,
            is_call=is_call,
            is_american=is_american,
            div_times=div_t,
            div_amounts=div_a,
            steps=steps,
            method=method,
        )
        conv_flags = valid & ((final_p - market_prices).abs() <= max(tol, 1e-5))
    iv_out = torch.where(valid, sigma, torch.full_like(sigma, float("nan")))
    if return_converged:
        return iv_out, conv_flags
    return iv_out
