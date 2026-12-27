"""Batched PyTorch binomial lattice pricer (CPU & CUDA) with discrete dividends and smooth max."""

from __future__ import annotations

import torch


def smooth_max(a: torch.Tensor, b: torch.Tensor, temperature: float) -> torch.Tensor:
    """Numerically stable LogSumExp smooth maximum: tau * log(exp(a/tau) + exp(b/tau))."""
    m = torch.maximum(a, b)
    inv_t = 1.0 / temperature
    return m + temperature * torch.log(torch.exp((a - m) * inv_t) + torch.exp((b - m) * inv_t))


def _peizer_pratt_inv(z: torch.Tensor, n: int) -> torch.Tensor:
    """Peizer-Pratt Method 2 inversion h^{-1}(z; n) for Leisen-Reimer (1996)."""
    nf = float(n)
    denom = nf + (1.0 / 3.0) + (0.1 / (nf + 1.0))
    ratio = z / denom
    one_minus_e = torch.clamp(-torch.expm1(-(ratio * ratio) * (nf + (1.0 / 6.0))), min=1e-30)
    term = torch.sqrt(one_minus_e)
    sign = torch.where(z >= 0.0, torch.ones_like(z), -torch.ones_like(z))
    return 0.5 + 0.5 * sign * term


def _to_1d(
    value: float | torch.Tensor,
    batch_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    t = (
        value
        if isinstance(value, torch.Tensor)
        else torch.as_tensor(value, device=device, dtype=dtype)
    )
    t = t.to(device=device, dtype=dtype)
    if t.ndim == 0:
        return t.expand(batch_size)
    if t.shape != (batch_size,):
        return t.reshape(batch_size)
    return t


def _prepare_dividends(
    div_times: torch.Tensor | None,
    div_amounts: torch.Tensor | None,
    batch_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if div_times is None or div_amounts is None:
        return None, None
    dt = div_times.to(device=device, dtype=dtype)
    da = div_amounts.to(device=device, dtype=dtype)
    if dt.numel() == 0:
        return None, None
    if dt.ndim == 1:
        dt = dt.unsqueeze(0).expand(batch_size, -1)
    if da.ndim == 1:
        da = da.unsqueeze(0).expand(batch_size, -1)
    return dt, da


def price_tree_torch(
    spot: float | torch.Tensor,
    strike: float | torch.Tensor,
    maturity: float | torch.Tensor,
    rate: float | torch.Tensor,
    volatility: float | torch.Tensor,
    *,
    yield_q: float | torch.Tensor = 0.0,
    is_call: bool | torch.Tensor = True,
    is_american: bool | torch.Tensor = True,
    div_times: torch.Tensor | None = None,
    div_amounts: torch.Tensor | None = None,
    steps: int = 200,
    method: str = "crr",
    smooth_max_temp: float | None = None,
) -> torch.Tensor:
    """Price a batch of European/American options on a (B, N+1) PyTorch binomial tree.

    Args:
        spot, strike, maturity, rate, volatility, yield_q: Scalars or 1D tensors of shape ``(B,)``.
        is_call, is_american: Bool scalar or 1D tensor of shape ``(B,)``.
        div_times, div_amounts: Optional discrete cash dividends of shape ``(M,)`` or ``(B, M)``.
            Zero-amount entries are ignored, allowing ragged schedules in padded batches.
        steps: Number of time steps ``N`` (Leisen-Reimer bumps even ``N`` to ``N + 1``).
        method: ``"crr"`` (Cox-Ross-Rubinstein) or ``"lr"`` / ``"leisen_reimer"``.
        smooth_max_temp: When set (> 0), replaces hard ``max(exercise, continuation)`` and
            terminal ``max(payoff, 0)`` with smooth LogSumExp max for second-order autodiff.

    Returns:
        1D tensor of option prices of shape ``(B,)`` preserving autograd graph w.r.t. inputs.
    """
    if steps <= 0:
        raise ValueError("steps must be positive")

    tensors = [
        v
        for v in (spot, strike, maturity, rate, volatility, yield_q, div_amounts)
        if isinstance(v, torch.Tensor)
    ]
    device = tensors[0].device if tensors else torch.device("cpu")
    dtype = tensors[0].dtype if tensors else torch.float64

    batch_size = 1
    for v in (spot, strike, maturity, rate, volatility, yield_q, is_call, is_american):
        if isinstance(v, torch.Tensor) and v.ndim >= 1:
            batch_size = max(batch_size, int(v.shape[0]))

    s = _to_1d(spot, batch_size, device=device, dtype=dtype)
    k = _to_1d(strike, batch_size, device=device, dtype=dtype)
    t = _to_1d(maturity, batch_size, device=device, dtype=dtype)
    r = _to_1d(rate, batch_size, device=device, dtype=dtype)
    q = _to_1d(yield_q, batch_size, device=device, dtype=dtype)
    sig = _to_1d(volatility, batch_size, device=device, dtype=dtype)

    call_mask = (
        is_call.to(device=device, dtype=torch.bool).reshape(-1).expand(batch_size)
        if isinstance(is_call, torch.Tensor)
        else torch.full((batch_size,), bool(is_call), device=device, dtype=torch.bool)
    )
    amer_mask = (
        is_american.to(device=device, dtype=torch.bool).reshape(-1).expand(batch_size)
        if isinstance(is_american, torch.Tensor)
        else torch.full((batch_size,), bool(is_american), device=device, dtype=torch.bool)
    )

    method_norm = method.strip().lower()
    use_lr = method_norm in {"lr", "leisen_reimer", "leisenreimer"}
    n = steps + 1 if (use_lr and steps % 2 == 0) else steps

    dt_div, da_div = _prepare_dividends(
        div_times, div_amounts, batch_size, device=device, dtype=dtype
    )

    # Escrowed dividend PV at t = 0: sum_{0 < t_m <= T} D_m * exp(-r * t_m)
    if dt_div is not None and da_div is not None:
        active0 = (da_div > 0.0) & (dt_div > 1e-12) & (dt_div <= t.unsqueeze(1) + 1e-12)
        pv0 = (da_div * torch.exp(-r.unsqueeze(1) * dt_div) * active0.to(dtype)).sum(dim=1)
        s_star = torch.clamp(s - pv0, min=1e-9)
    else:
        s_star = torch.clamp(s, min=1e-9)

    dt = torch.clamp(t, min=1e-12) / float(n)
    disc = torch.exp(-r * dt)
    growth = torch.exp((r - q) * dt)

    if use_lr:
        sqrt_t = torch.sqrt(torch.clamp(t, min=1e-12))
        sig_sqrt_t = torch.clamp(sig, min=1e-12) * sqrt_t
        d1 = (torch.log(s_star / k) + (r - q + 0.5 * sig * sig) * t) / sig_sqrt_t
        d2 = d1 - sig_sqrt_t
        p_lr = _peizer_pratt_inv(d2, n)
        pp_lr = _peizer_pratt_inv(d1, n)
        valid_lr = (
            (sig > 1e-12)
            & (p_lr > 1e-12)
            & (p_lr < 1.0 - 1e-12)
            & (pp_lr > 1e-12)
            & (pp_lr < 1.0 - 1e-12)
        )
        p_safe = torch.clamp(p_lr, min=1e-12, max=1.0 - 1e-12)
        u_lr = growth * (pp_lr / p_safe)
        d_lr = growth * ((1.0 - pp_lr) / (1.0 - p_safe))

        vol_step = sig * torch.sqrt(dt)
        u_crr = torch.exp(vol_step)
        d_crr = torch.exp(-vol_step)
        p_crr = (growth - d_crr) / torch.clamp(u_crr - d_crr, min=1e-15)

        u = torch.where(valid_lr, u_lr, u_crr)
        d = torch.where(valid_lr, d_lr, d_crr)
        p = torch.where(valid_lr, p_lr, p_crr)
    else:
        vol_step = sig * torch.sqrt(dt)
        u = torch.exp(vol_step)
        d = torch.exp(-vol_step)
        p = (growth - d) / torch.clamp(u - d, min=1e-15)

    one_minus_p = 1.0 - p
    sign = torch.where(call_mask, torch.ones_like(s), -torch.ones_like(s))  # (B,)

    # Precompute remaining dividend PV at every step k = 0..n: shape (B, n + 1)
    any_american = bool(amer_mask.any())
    if any_american and dt_div is not None and da_div is not None:
        k_steps = torch.arange(n + 1, device=device, dtype=dtype)  # (n + 1,)
        t_grid = k_steps.unsqueeze(0) * dt.unsqueeze(1)  # (B, n + 1)
        # Broadcast: (B, n + 1, M)
        tau = dt_div.unsqueeze(1) - t_grid.unsqueeze(2)
        active_k = (
            (da_div.unsqueeze(1) > 0.0)
            & (tau > 1e-12)
            & (dt_div.unsqueeze(1) <= t.view(batch_size, 1, 1) + 1e-12)
        )
        pv_rem = (
            da_div.unsqueeze(1)
            * torch.exp(-r.view(batch_size, 1, 1) * torch.clamp(tau, min=0.0))
            * active_k.to(dtype)
        ).sum(dim=2)  # (B, n + 1)
    else:
        pv_rem = None

    # Precompute powers log_u, log_d so spot_{k,j} = s_star * exp(j*log_u + (k-j)*log_d)
    # without in-place mutation (autograd-safe!).
    log_u = torch.log(u).unsqueeze(1)  # (B, 1)
    log_d = torch.log(d).unsqueeze(1)  # (B, 1)
    j_all = torch.arange(n + 1, device=device, dtype=dtype).unsqueeze(0)  # (1, n + 1)

    # Terminal payoffs at k = n: shape (B, n + 1)
    spot_n = s_star.unsqueeze(1) * torch.exp(j_all * log_u + (float(n) - j_all) * log_d)
    raw_payoff = sign.unsqueeze(1) * (spot_n - k.unsqueeze(1))
    zeros_n = torch.zeros_like(raw_payoff)
    if smooth_max_temp is not None and smooth_max_temp > 0.0:
        values = smooth_max(raw_payoff, zeros_n, smooth_max_temp)
    else:
        values = torch.maximum(raw_payoff, zeros_n)

    disc_p = (disc * p).unsqueeze(1)
    disc_1mp = (disc * one_minus_p).unsqueeze(1)
    amer_col = amer_mask.unsqueeze(1)
    sign_col = sign.unsqueeze(1)
    k_col = k.unsqueeze(1)
    s_star_col = s_star.unsqueeze(1)

    # Backward induction k = n - 1 down to 0
    for step in range(n - 1, -1, -1):
        cont = disc_p * values[:, 1:] + disc_1mp * values[:, :-1]
        if any_american:
            j_slice = j_all[:, : step + 1]
            s_node = s_star_col * torch.exp(j_slice * log_u + (float(step) - j_slice) * log_d)
            if pv_rem is not None:
                s_node = s_node + pv_rem[:, step : step + 1]
            ex = sign_col * (s_node - k_col)
            if smooth_max_temp is not None and smooth_max_temp > 0.0:
                amer_val = smooth_max(ex, cont, smooth_max_temp)
            else:
                amer_val = torch.maximum(ex, cont)
            values = torch.where(amer_col, amer_val, cont)
        else:
            values = cont

    price = values[:, 0]
    intrinsic0 = torch.clamp(sign * (s - k), min=0.0)
    return torch.where(t <= 0.0, intrinsic0, price)
