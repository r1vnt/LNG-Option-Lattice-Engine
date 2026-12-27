"""Calibration tests: recovering known SVI parameters and (sigma, q) from synthetic prices."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from pricer.black_scholes import bs_implied_vol, bs_price
from pricer.calibrate import calibrate_nelder_mead_cpp, calibrate_torch_adam_lbfgs
from pricer.surface import fit_svi_slice, svi_implied_vol, svi_total_variance
from pricer.torch_tree import price_tree_torch

_DEVICES = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])


def test_recover_known_svi_parameters_from_synthetic_prices() -> None:
    """End-to-end recovery: known SVI smile -> synthetic option prices -> IV -> SVI fit."""
    spot = 220.0
    r = 0.043
    q = 0.0
    tte = 0.50
    fwd = spot * math.exp((r - q) * tte)

    # Known arbitrage-free raw SVI parameters
    true_a, true_b, true_rho, true_m, true_sigma = 0.020, 0.080, -0.35, 0.02, 0.18
    k_grid = np.linspace(-0.35, 0.35, 19)
    strikes = fwd * np.exp(k_grid)
    true_w = svi_total_variance(k_grid, true_a, true_b, true_rho, true_m, true_sigma)
    true_iv = np.sqrt(true_w / tte)

    # Generate synthetic option prices (OTM puts for k < 0, OTM calls for k >= 0)
    is_call = torch.as_tensor(k_grid >= 0.0, dtype=torch.bool)
    prices = bs_price(
        spot,
        torch.as_tensor(strikes, dtype=torch.float64),
        tte,
        r,
        torch.as_tensor(true_iv, dtype=torch.float64),
        yield_q=q,
        is_call=is_call,
    )

    # Invert IV from synthetic prices and fit SVI
    inverted_iv = bs_implied_vol(
        prices,
        spot,
        torch.as_tensor(strikes, dtype=torch.float64),
        tte,
        r,
        yield_q=q,
        is_call=is_call,
    ).numpy()
    fit = fit_svi_slice(k_grid, inverted_iv, tte, expiry="2027-06-25")

    assert fit.rmse_vol < 5e-4
    assert fit.min_butterfly_g >= -1e-4
    np.testing.assert_allclose(svi_implied_vol(k_grid, fit), true_iv, atol=1e-3)
    assert math.isclose(fit.a, true_a, abs_tol=2e-3)
    assert math.isclose(fit.b, true_b, abs_tol=5e-3)
    assert math.isclose(fit.rho, true_rho, abs_tol=2e-2)
    assert math.isclose(fit.m, true_m, abs_tol=1e-2)
    assert math.isclose(fit.sigma, true_sigma, abs_tol=1e-2)


@pytest.mark.parametrize("device", _DEVICES)
def test_tree_calibration_adam_lbfgs_and_nelder_mead_cpp(device: torch.device) -> None:
    pytest.importorskip("pricer._lattice")

    # Synthetic UNG American option chain with true sigma = 0.52 and negative carry q = -0.16.
    strikes = np.array([12.0, 13.0, 14.0, 15.0, 16.0, 17.0], dtype=np.float64)
    n = len(strikes)
    spots = np.full(n, 14.5)
    mats = np.full(n, 0.5)
    rates = np.full(n, 0.043)
    true_vol = 0.52
    true_q = -0.16
    is_call = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
    is_amer = np.ones(n, dtype=np.uint8)

    mkt_t = price_tree_torch(
        torch.as_tensor(spots, device=device),
        torch.as_tensor(strikes, device=device),
        torch.as_tensor(mats, device=device),
        torch.as_tensor(rates, device=device),
        true_vol,
        yield_q=true_q,
        is_call=torch.as_tensor(is_call.astype(bool), device=device),
        is_american=True,
        steps=120,
    )

    torch_res = calibrate_torch_adam_lbfgs(
        mkt_t,
        torch.as_tensor(spots, device=device),
        torch.as_tensor(strikes, device=device),
        torch.as_tensor(mats, device=device),
        torch.as_tensor(rates, device=device),
        is_call=torch.as_tensor(is_call.astype(bool), device=device),
        is_american=True,
        steps=120,
        fit_yield_q=True,
        init_vol=0.35,
        init_q=0.0,
        adam_steps=30,
        lbfgs_steps=20,
    )
    cpp_res = calibrate_nelder_mead_cpp(
        mkt_t.cpu().numpy(),
        spots,
        strikes,
        mats,
        rates,
        is_call=is_call,
        is_american=is_amer,
        steps=120,
        fit_yield_q=True,
        init_vol=0.35,
        init_q=0.0,
    )

    assert abs(torch_res.volatility - true_vol) < 5e-3
    assert abs(torch_res.yield_q - true_q) < 5e-3
    assert torch_res.rmse_price < 5e-3
    assert abs(cpp_res.volatility - true_vol) < 5e-3
    assert abs(cpp_res.yield_q - true_q) < 5e-3
    assert cpp_res.rmse_price < 5e-3


def test_direct_svi_through_tree_calibration_recovers_smile() -> None:
    """Direct Adam->L-BFGS SVI-through-tree calibration recovers known synthetic smile prices."""
    from pricer.calibrate import calibrate_svi_slice_nelder_mead_cpp, calibrate_svi_slice_torch
    from pricer.surface import svi_total_variance

    spot, r, tte = 220.0, 0.043, 0.5
    fwd = spot * np.exp(r * tte)
    k_lm = np.linspace(-0.20, 0.20, 15, dtype=np.float64)
    strikes = fwd * np.exp(k_lm)
    is_call = (strikes >= fwd).astype(np.uint8)

    true_w = svi_total_variance(k_lm, a=0.032, b=0.08, rho=-0.35, m=0.0, sigma=0.14)
    true_vols = np.sqrt(true_w / tte)

    dev = torch.device("cpu")
    with torch.no_grad():
        mkt_p = price_tree_torch(
            torch.full((len(strikes),), spot, device=dev, dtype=torch.float64),
            torch.as_tensor(strikes, device=dev, dtype=torch.float64),
            torch.full((len(strikes),), tte, device=dev, dtype=torch.float64),
            torch.full((len(strikes),), r, device=dev, dtype=torch.float64),
            torch.as_tensor(true_vols, device=dev, dtype=torch.float64),
            is_call=torch.as_tensor(is_call.astype(bool), device=dev),
            is_american=True,
            steps=80,
        )

    res_t = calibrate_svi_slice_torch(
        mkt_p,
        torch.full((len(strikes),), spot, device=dev, dtype=torch.float64),
        torch.as_tensor(strikes, device=dev, dtype=torch.float64),
        torch.as_tensor(k_lm, device=dev, dtype=torch.float64),
        tte,
        torch.full((len(strikes),), r, device=dev, dtype=torch.float64),
        is_call=torch.as_tensor(is_call.astype(bool), device=dev),
        is_american=True,
        steps=80,
        adam_steps=150,
        adam_lr=0.04,
        lbfgs_steps=40,
    )
    res_nm = calibrate_svi_slice_nelder_mead_cpp(
        mkt_p.cpu().numpy(),
        np.full(len(strikes), spot),
        strikes,
        k_lm,
        tte,
        np.full(len(strikes), r),
        is_call=is_call,
        is_american=np.ones(len(strikes), dtype=np.uint8),
        steps=80,
        max_iter=500,
    )

    assert res_t.rmse_price < 0.05
    assert res_nm.rmse_price < 0.10
    assert res_t.min_butterfly_g >= -1e-2
