"""PyTorch autodiff Greeks through the batched binomial tree (delta, gamma, vega, rho, div)."""

from __future__ import annotations

import torch

from pricer.torch_tree import price_tree_torch


def autodiff_greeks(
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
    compute_gamma: bool = True,
    gamma_mode: str = "auto",
    gamma_rel_bump: float = 0.01,
) -> dict[str, torch.Tensor]:
    """Compute price, delta, gamma, vega, rho, and dividend sensitivity via PyTorch autograd.

    First-order Greeks (``delta``, ``vega``, ``rho``, ``div_sensitivity``) come from a single
    reverse-mode ``torch.autograd.grad`` call. With ``smooth_max_temp=None`` (or ``0.0``),
    first-order Greeks match the C++ hand-written AAD pricer to ~1e-10 in float64.

    Gamma modes:
      - ``"autograd"``: second-order ``torch.autograd.grad(delta.sum(), (s,))`` with
        ``create_graph=True`` (smooth and non-zero when ``smooth_max_temp > 0``; piecewise
        zero away from lattice kinks under hard max ``tau = 0``).
      - ``"fd_delta"``: scale-invariant central difference of autograd ``delta``
        (``h = gamma_rel_bump * S``).
      - ``"auto"`` (default): uses ``"autograd"`` when ``smooth_max_temp > 0`` and
        ``"fd_delta"`` when using hard max.
    """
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

    def _leaf(val: float | torch.Tensor) -> torch.Tensor:
        t = (
            val
            if isinstance(val, torch.Tensor)
            else torch.as_tensor(val, device=device, dtype=dtype)
        )
        t = t.detach().to(device=device, dtype=dtype)
        if t.ndim == 0:
            t = t.expand(batch_size).clone()
        else:
            t = t.reshape(batch_size).clone()
        return t.requires_grad_(True)

    s = _leaf(spot)
    sig = _leaf(volatility)
    r = _leaf(rate)

    has_divs = div_times is not None and div_amounts is not None and div_amounts.numel() > 0
    if has_divs:
        assert div_amounts is not None
        da_base = div_amounts.detach().to(device=device, dtype=dtype)
        if da_base.ndim == 1:
            da_base = da_base.unsqueeze(0).expand(batch_size, -1)
        active_mask = (da_base > 0.0).to(dtype)
        div_shift = torch.zeros(batch_size, device=device, dtype=dtype, requires_grad=True)
        da_param = da_base + div_shift.unsqueeze(1) * active_mask
    else:
        div_shift = None
        da_param = None

    effective_temp = (
        float(smooth_max_temp)
        if (smooth_max_temp is not None and float(smooth_max_temp) > 0.0)
        else None
    )
    mode = gamma_mode.strip().lower()
    if mode not in {"auto", "autograd", "fd_delta"}:
        raise ValueError(
            f"Unsupported gamma_mode={gamma_mode!r}; use 'auto', 'autograd', or 'fd_delta'"
        )
    use_second_order_autograd = compute_gamma and (
        mode == "autograd" or (mode == "auto" and effective_temp is not None)
    )

    price = price_tree_torch(
        s,
        strike,
        maturity,
        r,
        sig,
        yield_q=yield_q,
        is_call=is_call,
        is_american=is_american,
        div_times=div_times,
        div_amounts=da_param,
        steps=steps,
        method=method,
        smooth_max_temp=effective_temp,
    )

    grad_inputs = [s, sig, r] + ([div_shift] if div_shift is not None else [])
    grads = torch.autograd.grad(
        outputs=price.sum(),
        inputs=grad_inputs,
        create_graph=use_second_order_autograd,
    )

    delta = grads[0]
    vega = grads[1]
    rho = grads[2]
    div_sens = grads[3] if div_shift is not None else torch.zeros_like(price)

    if compute_gamma:
        if use_second_order_autograd:
            gamma = torch.autograd.grad(outputs=delta.sum(), inputs=(s,), allow_unused=True)[0]
            if gamma is None:
                gamma = torch.zeros_like(price)
        else:
            s_base = s.detach()
            h = torch.clamp(gamma_rel_bump * s_base, min=1e-4)
            s_up = (s_base + h).requires_grad_(True)
            s_dn = torch.clamp(s_base - h, min=1e-6).requires_grad_(True)
            da_det = da_param.detach() if da_param is not None else None

            p_up = price_tree_torch(
                s_up,
                strike,
                maturity,
                r.detach(),
                sig.detach(),
                yield_q=yield_q,
                is_call=is_call,
                is_american=is_american,
                div_times=div_times,
                div_amounts=da_det,
                steps=steps,
                method=method,
                smooth_max_temp=effective_temp,
            )
            p_dn = price_tree_torch(
                s_dn,
                strike,
                maturity,
                r.detach(),
                sig.detach(),
                yield_q=yield_q,
                is_call=is_call,
                is_american=is_american,
                div_times=div_times,
                div_amounts=da_det,
                steps=steps,
                method=method,
                smooth_max_temp=effective_temp,
            )
            d_up = torch.autograd.grad(p_up.sum(), (s_up,))[0]
            d_dn = torch.autograd.grad(p_dn.sum(), (s_dn,))[0]
            gamma = (d_up - d_dn) / (s_up.detach() - s_dn.detach())
    else:
        gamma = torch.full_like(price, float("nan"))

    return {
        "price": price.detach(),
        "delta": delta.detach(),
        "gamma": gamma.detach(),
        "vega": vega.detach(),
        "rho": rho.detach(),
        "div_sensitivity": div_sens.detach(),
    }
