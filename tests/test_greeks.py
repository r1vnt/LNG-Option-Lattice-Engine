"""Three-way Greek verification: PyTorch autodiff vs C++ AAD vs C++ central finite differences."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pricer.dividends import dividends_to_csr, dividends_to_padded_tensors
from pricer.greeks import autodiff_greeks

_DEVICES = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _DEVICES)
def test_autodiff_vs_adjoint_vs_finite_differences(device: torch.device) -> None:
    _lattice = pytest.importorskip("pricer._lattice")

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
    steps = 250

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
        smooth_max_temp=1e-4,
        compute_gamma=True,
    )

    # 1. C++ AAD vs C++ FD
    np.testing.assert_allclose(cpp_aad["price"], cpp_fd["price"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cpp_aad["delta"], cpp_fd["delta"], rtol=5e-3, atol=1e-3)
    np.testing.assert_allclose(cpp_aad["vega"], cpp_fd["vega"], rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(cpp_aad["rho"], cpp_fd["rho"], rtol=5e-3, atol=5e-3)
    np.testing.assert_allclose(
        cpp_aad["div_sensitivity"], cpp_fd["div_sensitivity"], rtol=5e-3, atol=1e-3
    )

    # 2. PyTorch Autodiff vs C++ AAD
    np.testing.assert_allclose(
        torch_ag["price"].cpu().numpy(), cpp_aad["price"], rtol=2e-3, atol=5e-2
    )
    np.testing.assert_allclose(
        torch_ag["delta"].cpu().numpy(), cpp_aad["delta"], rtol=5e-3, atol=5e-3
    )
    np.testing.assert_allclose(
        torch_ag["vega"].cpu().numpy(), cpp_aad["vega"], rtol=1e-2, atol=5e-2
    )
    np.testing.assert_allclose(torch_ag["rho"].cpu().numpy(), cpp_aad["rho"], rtol=1e-2, atol=5e-2)
    np.testing.assert_allclose(
        torch_ag["div_sensitivity"].cpu().numpy(), cpp_aad["div_sensitivity"], rtol=1e-2, atol=5e-3
    )
    assert torch.all(torch_ag["gamma"] > 0.0)
