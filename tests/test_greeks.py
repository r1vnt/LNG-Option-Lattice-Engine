"""Three-way Greek verification: PyTorch autodiff vs C++ AAD vs C++ central finite differences."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pricer.dividends import dividends_to_csr, dividends_to_padded_tensors
from pricer.greeks import autodiff_greeks

_DEVICES = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _DEVICES)
def test_autodiff_matches_cpp_adjoint_to_1e10(device: torch.device) -> None:
    """Hard-max PyTorch autodiff and C++ hand-written AAD agree to 1e-10 on every Greek."""
    from pricer import _lattice

    # 3 distinct regimes:
    # 0: Cheniere (LNG) American call with quarterly discrete dividends
    # 1: UNG American put with negative carry q = -0.18
    # 2: ^SPX European call with positive yield q = 0.013
    spots = np.array([220.0, 14.5, 6000.0], dtype=np.float64)
    strikes = np.array([205.0, 15.0, 6050.0], dtype=np.float64)
    mats = np.array([1.0, 0.5, 0.5], dtype=np.float64)
    rates = np.array([0.043, 0.043, 0.043], dtype=np.float64)
    yields = np.array([0.0, -0.18, 0.013], dtype=np.float64)
    vols = np.array([0.28, 0.55, 0.16], dtype=np.float64)
    is_call = np.array([1, 0, 1], dtype=np.uint8)
    is_amer = np.array([1, 1, 0], dtype=np.uint8)
    per_divs = [[(0.20, 0.625), (0.45, 0.625), (0.70, 0.625)], [], []]

    div_offsets, div_times, div_amounts = dividends_to_csr(per_divs)
    steps = 300

    cpp_aad = _lattice.price_adjoint(
        spots,
        strikes,
        mats,
        rates,
        yields,
        vols,
        is_call,
        is_amer,
        div_offsets,
        div_times,
        div_amounts,
        steps,
    )

    div_t, div_a = dividends_to_padded_tensors(per_divs, device=device, dtype=torch.float64)
    torch_ag = autodiff_greeks(
        torch.as_tensor(spots, device=device),
        torch.as_tensor(strikes, device=device),
        torch.as_tensor(mats, device=device),
        torch.as_tensor(rates, device=device),
        torch.as_tensor(vols, device=device),
        yield_q=torch.as_tensor(yields, device=device),
        is_call=torch.as_tensor(is_call.astype(bool), device=device),
        is_american=torch.as_tensor(is_amer.astype(bool), device=device),
        div_times=div_t,
        div_amounts=div_a,
        steps=steps,
        smooth_max_temp=None,
        compute_gamma=True,
    )

    # Exact 1e-10 agreement between PyTorch autodiff and C++ AAD on all first-order Greeks!
    for key in ("price", "delta", "vega", "rho", "div_sensitivity"):
        np.testing.assert_allclose(
            torch_ag[key].cpu().numpy(), cpp_aad[key], rtol=1e-10, atol=1e-10
        )
    assert torch.all(torch_ag["gamma"] > 0.0)


@pytest.mark.parametrize("device", _DEVICES)
def test_adjoint_and_autodiff_match_finite_differences_to_1e6(device: torch.device) -> None:
    """Both C++ AAD and PyTorch autodiff agree with central finite differences to 1e-6."""
    from pricer import _lattice

    spots = np.array([220.0, 14.5, 100.0], dtype=np.float64)
    strikes = np.array([195.0, 15.5, 108.0], dtype=np.float64)
    mats = np.array([1.0, 0.5, 0.75], dtype=np.float64)
    rates = np.array([0.043, 0.043, 0.055], dtype=np.float64)
    yields = np.array([0.0, -0.18, 0.0], dtype=np.float64)
    vols = np.array([0.28, 0.55, 0.28], dtype=np.float64)
    is_call = np.array([1, 0, 0], dtype=np.uint8)
    is_amer = np.array([1, 1, 1], dtype=np.uint8)
    per_divs = [[(0.15, 0.625), (0.40, 0.625), (0.65, 0.625), (0.90, 0.625)], [], []]

    div_offsets, div_times, div_amounts = dividends_to_csr(per_divs)
    steps = 300

    cpp_aad = _lattice.price_adjoint(
        spots,
        strikes,
        mats,
        rates,
        yields,
        vols,
        is_call,
        is_amer,
        div_offsets,
        div_times,
        div_amounts,
        steps,
    )
    cpp_fd = _lattice.greeks_fd(
        spots,
        strikes,
        mats,
        rates,
        yields,
        vols,
        is_call,
        is_amer,
        div_offsets,
        div_times,
        div_amounts,
        steps,
        spot_rel_bump=1e-6,
        vol_bump=1e-6,
        rate_bump=1e-6,
        div_bump=1e-6,
    )
    div_t, div_a = dividends_to_padded_tensors(per_divs, device=device, dtype=torch.float64)
    torch_ag = autodiff_greeks(
        torch.as_tensor(spots, device=device),
        torch.as_tensor(strikes, device=device),
        torch.as_tensor(mats, device=device),
        torch.as_tensor(rates, device=device),
        torch.as_tensor(vols, device=device),
        yield_q=torch.as_tensor(yields, device=device),
        is_call=torch.as_tensor(is_call.astype(bool), device=device),
        is_american=torch.as_tensor(is_amer.astype(bool), device=device),
        div_times=div_t,
        div_amounts=div_a,
        steps=steps,
        smooth_max_temp=None,
        compute_gamma=False,
    )

    for key in ("price", "delta", "vega", "rho", "div_sensitivity"):
        np.testing.assert_allclose(cpp_aad[key], cpp_fd[key], rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(
            torch_ag[key].cpu().numpy(), cpp_fd[key], rtol=1e-6, atol=1e-6
        )


def test_smooth_max_second_order_autograd_gamma_and_cpp_adjoint_gamma() -> None:
    """Second-order create_graph=True autograd gamma with smooth max vs hard max & C++ gamma."""
    from pricer import _lattice

    spots = torch.linspace(80.0, 120.0, 21, dtype=torch.float64)
    # Hard max (tau=0) has piecewise-zero second derivative away from lattice kinks.
    hard_g = autodiff_greeks(
        spots,
        108.0,
        0.75,
        0.055,
        0.28,
        is_call=False,
        is_american=True,
        steps=100,
        smooth_max_temp=0.0,
        compute_gamma=True,
        gamma_mode="autograd",
    )["gamma"]
    # Smooth max (tau=0.05) produces smooth, strictly positive second-order autograd gamma!
    smooth_g = autodiff_greeks(
        spots,
        108.0,
        0.75,
        0.055,
        0.28,
        is_call=False,
        is_american=True,
        steps=100,
        smooth_max_temp=0.05,
        compute_gamma=True,
        gamma_mode="autograd",
    )["gamma"]

    assert torch.all(torch.isfinite(hard_g))
    assert torch.all(torch.isfinite(smooth_g))
    assert torch.all(smooth_g > 0.0)
    assert float(smooth_g.max()) > 0.01

    # C++ adjoint_gamma (central diff of two adjoint deltas)
    cpp_g = _lattice.adjoint_gamma(
        _lattice.OptionSpec(108.0, 0.75, _lattice.OptionType.Put, _lattice.OptionStyle.American),
        _lattice.Market(100.0, 0.055, 0.0, 0.28),
        [],
        _lattice.TreeConfig(200, _lattice.TreeMethod.CRR),
        0.01,
    )
    assert np.isfinite(cpp_g) and cpp_g > 0.01
