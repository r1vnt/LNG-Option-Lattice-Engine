"""Round-trip implied volatility tests: price -> implied vol -> price across engines."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pricer.black_scholes import bs_implied_vol, bs_price
from pricer.dividends import dividends_to_csr, dividends_to_padded_tensors
from pricer.implied_vol import implied_vol_cpp, implied_vol_torch
from pricer.torch_tree import price_tree_torch

_DEVICES = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _DEVICES)
def test_bs_implied_vol_round_trip(device: torch.device) -> None:
    s = torch.tensor([100.0, 220.0, 14.5, 6000.0], device=device, dtype=torch.float64)
    k = torch.tensor([95.0, 230.0, 15.0, 6100.0], device=device, dtype=torch.float64)
    t = torch.tensor([0.5, 1.0, 0.4, 0.75], device=device, dtype=torch.float64)
    r = torch.tensor([0.043, 0.043, 0.043, 0.043], device=device, dtype=torch.float64)
    q = torch.tensor([0.0, 0.01, -0.18, 0.013], device=device, dtype=torch.float64)
    true_vol = torch.tensor([0.22, 0.31, 0.58, 0.16], device=device, dtype=torch.float64)
    is_call = torch.tensor([True, True, False, True], device=device)

    prices = bs_price(s, k, t, r, true_vol, yield_q=q, is_call=is_call)
    solved_iv = bs_implied_vol(prices, s, k, t, r, yield_q=q, is_call=is_call)
    repriced = bs_price(s, k, t, r, solved_iv, yield_q=q, is_call=is_call)

    assert torch.allclose(solved_iv, true_vol, atol=1e-6)
    assert torch.allclose(repriced, prices, atol=1e-6)


@pytest.mark.parametrize("device", _DEVICES)
def test_american_tree_implied_vol_round_trip_cpp_and_torch(device: torch.device) -> None:
    _lattice = pytest.importorskip("pricer._lattice")

    # Mix: Cheniere calls with discrete dividends + UNG puts with negative carry + ^SPX European
    spots = np.array([220.0, 220.0, 14.5, 14.5, 6000.0], dtype=np.float64)
    strikes = np.array([205.0, 235.0, 13.5, 16.0, 6050.0], dtype=np.float64)
    mats = np.array([0.8, 0.8, 0.5, 0.5, 0.5], dtype=np.float64)
    rates = np.full(5, 0.043, dtype=np.float64)
    yields = np.array([0.0, 0.0, -0.18, -0.18, 0.013], dtype=np.float64)
    true_vols = np.array([0.27, 0.32, 0.54, 0.58, 0.16], dtype=np.float64)
    is_call = np.array([1, 1, 1, 0, 1], dtype=np.uint8)
    is_amer = np.array([1, 1, 1, 1, 0], dtype=np.uint8)
    per_divs = [
        [(0.20, 0.625), (0.45, 0.625), (0.70, 0.625)],
        [(0.20, 0.625), (0.45, 0.625), (0.70, 0.625)],
        [],
        [],
        [],
    ]
    steps = 150

    div_offsets, div_times, div_amounts = dividends_to_csr(per_divs)
    mkt_prices = _lattice.price_batch(
        spots,
        strikes,
        mats,
        rates,
        yields,
        true_vols,
        is_call,
        is_amer,
        div_offsets,
        div_times,
        div_amounts,
        steps,
    )

    # 1. C++ AAD Newton + bisection round trip
    iv_cpp = implied_vol_cpp(
        mkt_prices,
        spots,
        strikes,
        mats,
        rates,
        yields=yields,
        is_call=is_call,
        is_american=is_amer,
        per_option_dividends=per_divs,
        steps=steps,
    )
    repriced_cpp = _lattice.price_batch(
        spots,
        strikes,
        mats,
        rates,
        yields,
        iv_cpp,
        is_call,
        is_amer,
        div_offsets,
        div_times,
        div_amounts,
        steps,
    )
    np.testing.assert_allclose(iv_cpp, true_vols, atol=1e-4)
    np.testing.assert_allclose(repriced_cpp, mkt_prices, atol=1e-4)

    # 2. PyTorch (CPU / CUDA) Newton + bisection round trip
    div_t, div_a = dividends_to_padded_tensors(per_divs, device=device, dtype=torch.float64)
    iv_t = implied_vol_torch(
        torch.as_tensor(mkt_prices, device=device),
        torch.as_tensor(spots, device=device),
        torch.as_tensor(strikes, device=device),
        torch.as_tensor(mats, device=device),
        torch.as_tensor(rates, device=device),
        yields=torch.as_tensor(yields, device=device),
        is_call=torch.as_tensor(is_call.astype(bool), device=device),
        is_american=torch.as_tensor(is_amer.astype(bool), device=device),
        per_option_dividends=per_divs,
        steps=steps,
    )
    repriced_t = (
        price_tree_torch(
            torch.as_tensor(spots, device=device),
            torch.as_tensor(strikes, device=device),
            torch.as_tensor(mats, device=device),
            torch.as_tensor(rates, device=device),
            iv_t,
            yield_q=torch.as_tensor(yields, device=device),
            is_call=torch.as_tensor(is_call.astype(bool), device=device),
            is_american=torch.as_tensor(is_amer.astype(bool), device=device),
            div_times=div_t,
            div_amounts=div_a,
            steps=steps,
        )
        .cpu()
        .numpy()
    )

    np.testing.assert_allclose(iv_t.cpu().numpy(), true_vols, atol=1e-4)
    np.testing.assert_allclose(repriced_t, mkt_prices, atol=1e-4)
