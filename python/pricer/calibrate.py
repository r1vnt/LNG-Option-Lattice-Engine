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


@dataclass(frozen=True, slots=True)
class SVICalibrationResult:
    """Summary of direct SVI-through-binomial-tree calibration (Torch GPU vs C++ Nelder-Mead)."""

    method: str
    expiry: str
    maturity: float
    a: float
    b: float
    rho: float
    m: float
    sigma: float
    rmse_price: float
    weighted_loss: float
    min_butterfly_g: float
    elapsed_ms: float
    iterations: int


def _svi_torch_w(
    k: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    rho: torch.Tensor,
    m: torch.Tensor,
    s: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dk = k - m
    s2 = s * s
    root = torch.sqrt(dk * dk + s2)
    w = a + b * (rho * dk + root)
    dw = b * (rho + dk / root)
    d2w = b * s2 / (root * root * root)
    return w, dw, d2w


def _svi_torch_butterfly_g(
    k: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    rho: torch.Tensor,
    m: torch.Tensor,
    s: torch.Tensor,
) -> torch.Tensor:
    w, dw, d2w = _svi_torch_w(k, a, b, rho, m, s)
    w_safe = torch.clamp(w, min=1e-12)
    term1 = (1.0 - (k * dw) / (2.0 * w_safe)) ** 2
    term2 = 0.25 * (dw * dw) * (1.0 / w_safe + 0.25)
    return term1 - term2 + 0.5 * d2w


def calibrate_svi_slice_torch(
    market_prices: torch.Tensor,
    spots: torch.Tensor,
    strikes: torch.Tensor,
    log_moneyness: torch.Tensor,
    maturity: float,
    rates: torch.Tensor,
    *,
    expiry: str = "",
    yields: float | torch.Tensor = 0.0,
    is_call: bool | torch.Tensor = True,
    is_american: bool | torch.Tensor = True,
    per_option_dividends: Sequence[Sequence[tuple[float, float]]] | None = None,
    vega_weights: torch.Tensor | None = None,
    prev_w_grid: torch.Tensor | None = None,
    steps: int = 100,
    tree_method: str = "crr",
    smooth_max_temp: float = 1.0e-3,
    adam_steps: int = 300,
    adam_lr: float = 0.03,
    lbfgs_steps: int = 40,
    butterfly_penalty: float = 10.0,
    calendar_penalty: float = 10.0,
    init_iv: float = 0.30,
) -> SVICalibrationResult:
    """Calibrate raw SVI ``(a, b, rho, m, s)`` directly through the PyTorch binomial tree.

    Minimises vega-weighted squared price errors plus Gatheral butterfly and calendar
    no-arbitrage penalties using Adam (default 300 steps) followed by L-BFGS.
    """
    t0 = time.perf_counter()
    device = market_prices.device
    dtype = market_prices.dtype
    n = int(market_prices.shape[0])
    t_ten = torch.full((n,), float(maturity), device=device, dtype=dtype)

    div_t, div_a = (
        dividends_to_padded_tensors(per_option_dividends, device=device, dtype=dtype)
        if per_option_dividends is not None
        else (None, None)
    )

    if vega_weights is None:
        # Compute dimensionless 1 / vega^2 weights so loss is in squared implied-vol units
        # across underlyings from UNG ($10) to ^SPX (7,430).
        sig0 = torch.full((n,), max(init_iv, 0.05), device=device, dtype=dtype, requires_grad=True)
        p0 = price_tree_torch(
            spots,
            strikes,
            t_ten,
            rates,
            sig0,
            yield_q=yields,
            is_call=is_call,
            is_american=is_american,
            div_times=div_t,
            div_amounts=div_a,
            steps=steps,
            method=tree_method,
            smooth_max_temp=None,
        )
        v0 = torch.autograd.grad(p0.sum(), (sig0,))[0].detach().abs()
        spot_scale = float(spots.mean().item())
        vega_floor = max(1e-3 * spot_scale * math.sqrt(max(maturity, 1e-4)), 1e-3)
        w_obs = 1.0 / torch.clamp(v0, min=vega_floor) ** 2
    else:
        w_obs = vega_weights.detach().to(device=device, dtype=dtype)

    # Scale smooth-max temperature proportionally to spot (and disable on European options).
    any_amer = (
        bool(is_american.any().item())
        if isinstance(is_american, torch.Tensor)
        else bool(is_american)
    )
    eff_smooth_temp = (
        smooth_max_temp * max(float(spots.mean().item()) / 100.0, 0.1)
        if (any_amer and smooth_max_temp is not None and smooth_max_temp > 0.0)
        else None
    )

    k_grid = torch.linspace(
        min(-0.8, float(log_moneyness.min().item()) - 0.2),
        max(0.8, float(log_moneyness.max().item()) + 0.2),
        81,
        device=device,
        dtype=dtype,
    )

    w0 = max(init_iv * init_iv * maturity, 1e-4)
    # Parameterize `a` and `b` relative to w0 so gradients and Adam steps are scale-invariant.
    p_a_scale = torch.tensor(0.85, device=device, dtype=dtype, requires_grad=True)
    p_log_b_scale = torch.tensor(math.log(0.25), device=device, dtype=dtype, requires_grad=True)
    p_atanh_rho = torch.tensor(-0.2, device=device, dtype=dtype, requires_grad=True)
    p_m = torch.tensor(0.0, device=device, dtype=dtype, requires_grad=True)
    p_log_s = torch.tensor(math.log(0.15), device=device, dtype=dtype, requires_grad=True)
    params = [p_a_scale, p_log_b_scale, p_atanh_rho, p_m, p_log_s]

    def _unpack() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        a = w0 * p_a_scale
        b = w0 * torch.exp(torch.clamp(p_log_b_scale, min=-8.0, max=4.0))
        rho = 0.995 * torch.tanh(p_atanh_rho)
        m = torch.clamp(p_m, min=-1.5, max=1.5)
        s = torch.exp(torch.clamp(p_log_s, min=-6.0, max=1.5))
        return a, b, rho, m, s

    def _loss() -> torch.Tensor:
        a, b, rho, m, s = _unpack()
        w_k, _, _ = _svi_torch_w(log_moneyness, a, b, rho, m, s)
        # Keep variance strictly positive and above CRR stability floor
        w_pos = torch.clamp(w_k, min=1e-5 * maturity)
        vols = torch.clamp(torch.sqrt(w_pos / max(maturity, 1e-12)), min=0.02, max=3.0)
        pred = price_tree_torch(
            spots,
            strikes,
            t_ten,
            rates,
            vols,
            yield_q=yields,
            is_call=is_call,
            is_american=is_american,
            div_times=div_t,
            div_amounts=div_a,
            steps=steps,
            method=tree_method,
            smooth_max_temp=eff_smooth_temp,
        )
        loss = torch.mean(w_obs * (pred - market_prices) ** 2)

        min_w = a + b * s * torch.sqrt(torch.clamp(1.0 - rho * rho, min=1e-8))
        neg_w = torch.clamp(1e-5 * maturity - min_w, min=0.0)
        loss = loss + 1e3 * neg_w * neg_w

        g_vals = _svi_torch_butterfly_g(k_grid, a, b, rho, m, s)
        neg_g = torch.clamp(-g_vals, min=0.0)
        loss = loss + butterfly_penalty * torch.mean(neg_g * neg_g)

        if prev_w_grid is not None:
            w_cur, _, _ = _svi_torch_w(k_grid, a, b, rho, m, s)
            cal_viol = torch.clamp(prev_w_grid - w_cur, min=0.0)
            loss = loss + calendar_penalty * torch.mean(cal_viol * cal_viol)
        return loss

    adam = torch.optim.Adam(params, lr=adam_lr)
    iters = 0
    for _ in range(adam_steps):
        adam.zero_grad()
        lv = _loss()
        lv.backward()
        adam.step()
        iters += 1

    if lbfgs_steps > 0:
        lbfgs = torch.optim.LBFGS(
            params,
            lr=1.0,
            max_iter=lbfgs_steps,
            tolerance_grad=1e-11,
            tolerance_change=1e-13,
            line_search_fn="strong_wolfe",
        )

        def _closure() -> torch.Tensor:
            nonlocal iters
            lbfgs.zero_grad()
            lv = _loss()
            lv.backward()
            iters += 1
            return lv

        lbfgs.step(_closure)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    with torch.no_grad():
        a, b, rho, m, s = _unpack()
        w_k, _, _ = _svi_torch_w(log_moneyness, a, b, rho, m, s)
        vols = torch.clamp(
            torch.sqrt(torch.clamp(w_k, min=1e-6) / max(maturity, 1e-12)), min=0.02, max=3.0
        )
        pred = price_tree_torch(
            spots,
            strikes,
            t_ten,
            rates,
            vols,
            yield_q=yields,
            is_call=is_call,
            is_american=is_american,
            div_times=div_t,
            div_amounts=div_a,
            steps=steps,
            method=tree_method,
            smooth_max_temp=None,
        )
        rmse = float(torch.sqrt(torch.mean((pred - market_prices) ** 2)).item())
        w_loss = float(torch.mean(w_obs * (pred - market_prices) ** 2).item())
        min_g = float(_svi_torch_butterfly_g(k_grid, a, b, rho, m, s).min().item())

    return SVICalibrationResult(
        method=f"torch_svi_adam_lbfgs({device.type})",
        expiry=expiry,
        maturity=float(maturity),
        a=float(a.item()),
        b=float(b.item()),
        rho=float(rho.item()),
        m=float(m.item()),
        sigma=float(s.item()),
        rmse_price=rmse,
        weighted_loss=w_loss,
        min_butterfly_g=min_g,
        elapsed_ms=elapsed_ms,
        iterations=iters,
    )


def calibrate_svi_slice_nelder_mead_cpp(
    market_prices: np.ndarray,
    spots: np.ndarray,
    strikes: np.ndarray,
    log_moneyness: np.ndarray,
    maturity: float,
    rates: np.ndarray,
    *,
    expiry: str = "",
    yields: np.ndarray | None = None,
    is_call: np.ndarray,
    is_american: np.ndarray,
    per_option_dividends: Sequence[Sequence[tuple[float, float]]] | None = None,
    vega_weights: np.ndarray | None = None,
    steps: int = 100,
    tree_method: str = "crr",
    butterfly_penalty: float = 10.0,
    init_iv: float = 0.30,
    max_iter: int = 600,
    num_threads: int = 0,
) -> SVICalibrationResult:
    """Baseline SciPy Nelder-Mead SVI calibration calling C++ ``_lattice.price_batch``."""
    from pricer import _lattice
    from pricer.surface import butterfly_g, svi_total_variance

    t0 = time.perf_counter()
    n = len(market_prices)
    p_mkt = np.asarray(market_prices, dtype=np.float64)
    s_arr = np.broadcast_to(np.asarray(spots, dtype=np.float64), (n,)).copy()
    k_arr = np.broadcast_to(np.asarray(strikes, dtype=np.float64), (n,)).copy()
    lm_arr = np.asarray(log_moneyness, dtype=np.float64)
    t_arr = np.full(n, float(maturity), dtype=np.float64)
    r_arr = np.broadcast_to(np.asarray(rates, dtype=np.float64), (n,)).copy()
    q_arr = (
        np.zeros(n, dtype=np.float64)
        if yields is None
        else np.broadcast_to(np.asarray(yields, dtype=np.float64), (n,)).copy()
    )
    call_u8 = np.broadcast_to(np.asarray(is_call, dtype=np.uint8), (n,)).copy()
    amer_u8 = np.broadcast_to(np.asarray(is_american, dtype=np.uint8), (n,)).copy()

    div_offsets = div_times = div_amounts = None
    if per_option_dividends is not None:
        div_offsets, div_times, div_amounts = dividends_to_csr(per_option_dividends)
    cpp_method = (
        _lattice.TreeMethod.LeisenReimer
        if tree_method.strip().lower() in {"lr", "leisen_reimer", "leisenreimer"}
        else _lattice.TreeMethod.CRR
    )

    if vega_weights is None:
        aad0 = _lattice.price_adjoint(
            s_arr,
            k_arr,
            t_arr,
            r_arr,
            q_arr,
            np.full(n, max(init_iv, 0.05), dtype=np.float64),
            call_u8,
            amer_u8,
            div_offsets,
            div_times,
            div_amounts,
            steps,
            cpp_method,
            num_threads,
        )
        vega_floor = max(1e-3 * float(np.mean(s_arr)) * math.sqrt(max(maturity, 1e-4)), 1e-3)
        w_obs = 1.0 / np.maximum(np.abs(aad0["vega"]), vega_floor) ** 2
    else:
        w_obs = np.asarray(vega_weights, dtype=np.float64)

    k_grid = np.linspace(
        min(-0.8, float(lm_arr.min()) - 0.2), max(0.8, float(lm_arr.max()) + 0.2), 81
    )
    w0 = max(init_iv * init_iv * maturity, 1e-4)
    x0 = np.array([0.6 * w0, math.log(max(0.25 * w0, 1e-3)), -0.2, 0.0, math.log(0.15)])
    evals = 0

    def _unpack(x: np.ndarray) -> tuple[float, float, float, float, float]:
        a = float(x[0])
        b = float(math.exp(np.clip(x[1], -10.0, 3.0)))
        rho = float(0.995 * math.tanh(x[2]))
        m = float(np.clip(x[3], -1.5, 1.5))
        s = float(math.exp(np.clip(x[4], -6.0, 1.5)))
        return a, b, rho, m, s

    def _obj(x: np.ndarray) -> float:
        nonlocal evals
        evals += 1
        a, b, rho, m, s = _unpack(x)
        w_k = svi_total_variance(lm_arr, a, b, rho, m, s)
        vols = np.clip(np.sqrt(np.maximum(w_k, 1e-5 * maturity) / max(maturity, 1e-12)), 0.02, 3.0)
        pred = _lattice.price_batch(
            s_arr,
            k_arr,
            t_arr,
            r_arr,
            q_arr,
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
        loss = float(np.mean(w_obs * (pred - p_mkt) ** 2))
        min_w = a + b * s * math.sqrt(max(1.0 - rho * rho, 1e-8))
        if min_w < 1e-5 * maturity:
            loss += 1e3 * (1e-5 * maturity - min_w) ** 2
        g_vals = butterfly_g(k_grid, a, b, rho, m, s)
        neg_g = np.minimum(g_vals, 0.0)
        if np.any(neg_g < 0.0):
            loss += butterfly_penalty * float(np.mean(neg_g * neg_g))
        return loss

    res = minimize(_obj, x0, method="Nelder-Mead", options={"maxiter": max_iter, "xatol": 1e-5})
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    a, b, rho, m, s = _unpack(res.x)
    w_k = svi_total_variance(lm_arr, a, b, rho, m, s)
    vols = np.clip(np.sqrt(np.maximum(w_k, 1e-6) / max(maturity, 1e-12)), 0.02, 3.0)
    pred = _lattice.price_batch(
        s_arr,
        k_arr,
        t_arr,
        r_arr,
        q_arr,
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
    rmse = float(np.sqrt(np.mean((pred - p_mkt) ** 2)))
    w_loss = float(np.mean(w_obs * (pred - p_mkt) ** 2))
    min_g = float(np.min(butterfly_g(k_grid, a, b, rho, m, s)))

    return SVICalibrationResult(
        method="scipy_nelder_mead_svi_cpp",
        expiry=expiry,
        maturity=float(maturity),
        a=a,
        b=b,
        rho=rho,
        m=m,
        sigma=s,
        rmse_price=rmse,
        weighted_loss=w_loss,
        min_butterfly_g=min_g,
        elapsed_ms=elapsed_ms,
        iterations=evals,
    )
