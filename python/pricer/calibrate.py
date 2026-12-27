"""Differentiable tree calibration (Adam -> L-BFGS on Torch) and Nelder-Mead baseline via C++."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from scipy.optimize import minimize

from pricer.dividends import dividends_to_csr, dividends_to_padded_tensors
from pricer.torch_tree import price_tree_torch


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    """Summary of an option-chain parameter calibration run."""

    method: str
    volatility: float
    yield_q: float
    rmse_price: float
    weighted_loss: float
    elapsed_ms: float
    iterations: int


def calibrate_torch_adam_lbfgs(
    market_prices: torch.Tensor,
    spots: float | torch.Tensor,
    strikes: float | torch.Tensor,
    maturities: float | torch.Tensor,
    rates: float | torch.Tensor,
    *,
    is_call: bool | torch.Tensor = True,
    is_american: bool | torch.Tensor = True,
    per_option_dividends: Sequence[Sequence[tuple[float, float]]] | None = None,
    weights: torch.Tensor | None = None,
    steps: int = 150,
    tree_method: str = "crr",
    smooth_max_temp: float = 1.0e-3,
    fit_yield_q: bool = False,
    init_vol: float = 0.30,
    init_q: float = 0.0,
    adam_steps: int = 40,
    adam_lr: float = 0.05,
    lbfgs_steps: int = 25,
) -> CalibrationResult:
    """Calibrate ``sigma`` (and optionally carry ``q``) directly through the PyTorch binomial tree.

    Stage 1 runs Adam for fast global warm-up; Stage 2 runs L-BFGS with strong Wolfe line search
    for rapid local convergence. Runs transparently on CUDA (RTX 3060) or CPU.
    """
    t0 = time.perf_counter()
    device = market_prices.device
    dtype = market_prices.dtype

    div_t, div_a = (
        dividends_to_padded_tensors(per_option_dividends, device=device, dtype=dtype)
        if per_option_dividends is not None
        else (None, None)
    )

    if weights is None:
        w = torch.ones_like(market_prices)
    else:
        w = weights.to(device=device, dtype=dtype)
    w = w / torch.clamp(w.mean(), min=1e-12)

    log_vol = torch.tensor(
        math.log(max(init_vol, 1e-3)), device=device, dtype=dtype, requires_grad=True
    )
    q_param = torch.tensor(float(init_q), device=device, dtype=dtype, requires_grad=fit_yield_q)
    params = [log_vol, q_param] if fit_yield_q else [log_vol]

    def _compute_loss() -> torch.Tensor:
        vol = torch.exp(torch.clamp(log_vol, min=-6.0, max=2.0))
        q_val = torch.clamp(q_param, min=-1.0, max=0.5) if fit_yield_q else q_param
        pred = price_tree_torch(
            spots,
            strikes,
            maturities,
            rates,
            vol,
            yield_q=q_val,
            is_call=is_call,
            is_american=is_american,
            div_times=div_t,
            div_amounts=div_a,
            steps=steps,
            method=tree_method,
            smooth_max_temp=smooth_max_temp,
        )
        return torch.mean(w * (pred - market_prices) ** 2)

    # Stage 1: Adam warm-up
    adam = torch.optim.Adam(params, lr=adam_lr)
    iters = 0
    for _ in range(adam_steps):
        adam.zero_grad()
        loss = _compute_loss()
        loss.backward()
        adam.step()
        iters += 1

    # Stage 2: L-BFGS local refinement
    if lbfgs_steps > 0:
        lbfgs = torch.optim.LBFGS(
            params,
            lr=1.0,
            max_iter=lbfgs_steps,
            tolerance_grad=1e-8,
            tolerance_change=1e-10,
            line_search_fn="strong_wolfe",
        )

        def _closure() -> torch.Tensor:
            nonlocal iters
            lbfgs.zero_grad()
            loss_val = _compute_loss()
            loss_val.backward()
            iters += 1
            return loss_val

        lbfgs.step(_closure)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    with torch.no_grad():
        final_vol = float(torch.exp(torch.clamp(log_vol, min=-6.0, max=2.0)).item())
        final_q = (
            float(torch.clamp(q_param, min=-1.0, max=0.5).item()) if fit_yield_q else float(init_q)
        )
        final_pred = price_tree_torch(
            spots,
            strikes,
            maturities,
            rates,
            final_vol,
            yield_q=final_q,
            is_call=is_call,
            is_american=is_american,
            div_times=div_t,
            div_amounts=div_a,
            steps=steps,
            method=tree_method,
            smooth_max_temp=None,
        )
        rmse = float(torch.sqrt(torch.mean((final_pred - market_prices) ** 2)).item())
        w_loss = float(torch.mean(w * (final_pred - market_prices) ** 2).item())

    return CalibrationResult(
        method=f"torch_adam_lbfgs({device.type})",
        volatility=final_vol,
        yield_q=final_q,
        rmse_price=rmse,
        weighted_loss=w_loss,
        elapsed_ms=elapsed_ms,
        iterations=iters,
    )


def calibrate_nelder_mead_cpp(
    market_prices: np.ndarray,
    spots: np.ndarray,
    strikes: np.ndarray,
    maturities: np.ndarray,
    rates: np.ndarray,
    *,
    is_call: np.ndarray,
    is_american: np.ndarray,
    per_option_dividends: Sequence[Sequence[tuple[float, float]]] | None = None,
    weights: np.ndarray | None = None,
    steps: int = 150,
    tree_method: str = "crr",
    fit_yield_q: bool = False,
    init_vol: float = 0.30,
    init_q: float = 0.0,
    max_iter: int = 150,
    num_threads: int = 0,
) -> CalibrationResult:
    """Derivative-free Nelder-Mead calibration baseline calling C++ ``_lattice.price_batch``."""
    from pricer import _lattice

    t0 = time.perf_counter()
    n = len(market_prices)
    p_mkt = np.asarray(market_prices, dtype=np.float64)
    s = np.broadcast_to(np.asarray(spots, dtype=np.float64), (n,)).copy()
    k = np.broadcast_to(np.asarray(strikes, dtype=np.float64), (n,)).copy()
    t = np.broadcast_to(np.asarray(maturities, dtype=np.float64), (n,)).copy()
    r = np.broadcast_to(np.asarray(rates, dtype=np.float64), (n,)).copy()
    call_u8 = np.broadcast_to(np.asarray(is_call, dtype=np.uint8), (n,)).copy()
    amer_u8 = np.broadcast_to(np.asarray(is_american, dtype=np.uint8), (n,)).copy()

    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / max(float(np.mean(w)), 1e-12)

    div_offsets = div_times = div_amounts = None
    if per_option_dividends is not None:
        div_offsets, div_times, div_amounts = dividends_to_csr(per_option_dividends)

    cpp_method = (
        _lattice.TreeMethod.LeisenReimer
        if tree_method.strip().lower() in {"lr", "leisen_reimer", "leisenreimer"}
        else _lattice.TreeMethod.CRR
    )

    eval_count = 0

    def _obj(x: np.ndarray) -> float:
        nonlocal eval_count
        eval_count += 1
        vol = float(math.exp(np.clip(x[0], -6.0, 2.0)))
        q_val = float(np.clip(x[1], -1.0, 0.5)) if fit_yield_q else float(init_q)
        vols = np.full(n, vol, dtype=np.float64)
        qs = np.full(n, q_val, dtype=np.float64)
        pred = _lattice.price_batch(
            s,
            k,
            t,
            r,
            qs,
            vols,
            call_u8,
            amer_u8,
            div_offsets,
            div_times,
            div_amounts,
            steps,
            cpp_method,
            num_threads,
        )
        return float(np.mean(w * (pred - p_mkt) ** 2))

    x0 = (
        np.array([math.log(max(init_vol, 1e-3)), init_q])
        if fit_yield_q
        else np.array([math.log(max(init_vol, 1e-3))])
    )
    res = minimize(
        _obj, x0, method="Nelder-Mead", options={"maxiter": max_iter, "xatol": 1e-5, "fatol": 1e-8}
    )
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    final_vol = float(math.exp(np.clip(res.x[0], -6.0, 2.0)))
    final_q = float(np.clip(res.x[1], -1.0, 0.5)) if fit_yield_q else float(init_q)
    final_pred = _lattice.price_batch(
        s,
        k,
        t,
        r,
        np.full(n, final_q),
        np.full(n, final_vol),
        call_u8,
        amer_u8,
        div_offsets,
        div_times,
        div_amounts,
        steps,
        cpp_method,
        num_threads,
    )
    rmse = float(np.sqrt(np.mean((final_pred - p_mkt) ** 2)))
    w_loss = float(np.mean(w * (final_pred - p_mkt) ** 2))

    return CalibrationResult(
        method="scipy_nelder_mead_cpp",
        volatility=final_vol,
        yield_q=final_q,
        rmse_price=rmse,
        weighted_loss=w_loss,
        elapsed_ms=elapsed_ms,
        iterations=eval_count,
    )
