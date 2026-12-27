"""Tests for PyTorch binomial tree against Black-Scholes, American bounds, and smooth max."""

from __future__ import annotations

import pytest
import torch

from pricer.black_scholes import bs_price
from pricer.torch_tree import price_tree_torch


def test_torch_tree_converges_to_black_scholes_crr_and_lr() -> None:
    s = torch.tensor([100.0, 220.0, 14.5, 6000.0], dtype=torch.float64)
    k = torch.tensor([105.0, 210.0, 15.0, 6100.0], dtype=torch.float64)
    t = torch.tensor([1.0, 0.75, 0.5, 0.5], dtype=torch.float64)
    r = torch.tensor([0.05, 0.043, 0.043, 0.043], dtype=torch.float64)
    q = torch.tensor([0.0, 0.01, -0.18, 0.013], dtype=torch.float64)
    sig = torch.tensor([0.25, 0.28, 0.55, 0.16], dtype=torch.float64)
    is_call = torch.tensor([True, True, False, True])

    bs = bs_price(s, k, t, r, sig, yield_q=q, is_call=is_call)
    crr = price_tree_torch(
        s, k, t, r, sig, yield_q=q, is_call=is_call, is_american=False, steps=400, method="crr"
    )
    lr = price_tree_torch(
        s, k, t, r, sig, yield_q=q, is_call=is_call, is_american=False, steps=151, method="lr"
    )

    assert torch.allclose(crr, bs, rtol=3e-3, atol=5e-2)
    assert torch.allclose(lr, bs, rtol=2e-4, atol=5e-3)


def test_torch_tree_american_bounds_and_negative_carry() -> None:
    s = torch.tensor([100.0, 100.0, 14.5, 14.5], dtype=torch.float64)
    k = torch.tensor([110.0, 100.0, 15.0, 16.0], dtype=torch.float64)
    t = torch.tensor([1.0, 1.0, 0.5, 0.5], dtype=torch.float64)
    r = torch.tensor([0.06, 0.06, 0.043, 0.043], dtype=torch.float64)
    q = torch.tensor([0.0, 0.0, -0.20, -0.20], dtype=torch.float64)
    sig = torch.tensor([0.25, 0.25, 0.55, 0.55], dtype=torch.float64)
    is_call = torch.tensor([False, True, True, False])

    euro = price_tree_torch(
        s, k, t, r, sig, yield_q=q, is_call=is_call, is_american=False, steps=200
    )
    amer = price_tree_torch(
        s, k, t, r, sig, yield_q=q, is_call=is_call, is_american=True, steps=200
    )
    intrinsic = torch.where(is_call, torch.clamp(s - k, min=0.0), torch.clamp(k - s, min=0.0))

    assert torch.all(amer >= euro - 1e-12)
    assert torch.all(amer >= intrinsic - 1e-12)
    # Non-dividend American put (idx 0) has material early-exercise premium.
    assert float(amer[0] - euro[0]) > 0.2
    # Non-dividend call (idx 1) and negative-q UNG call (idx 2) never exercise early.
    assert torch.isclose(amer[1], euro[1], atol=1e-12)
    assert torch.isclose(amer[2], euro[2], atol=1e-12)


def test_torch_tree_smooth_max_converges_to_hard_max() -> None:
    hard = price_tree_torch(
        100.0, 108.0, 0.75, 0.05, 0.28, is_call=False, is_american=True, steps=150
    )
    smooth_coarse = price_tree_torch(
        100.0,
        108.0,
        0.75,
        0.05,
        0.28,
        is_call=False,
        is_american=True,
        steps=150,
        smooth_max_temp=1e-2,
    )
    smooth_tight = price_tree_torch(
        100.0,
        108.0,
        0.75,
        0.05,
        0.28,
        is_call=False,
        is_american=True,
        steps=150,
        smooth_max_temp=1e-4,
    )
    assert float(smooth_coarse) >= float(hard)
    assert abs(float(smooth_tight - hard)) < abs(float(smooth_coarse - hard))
    assert abs(float(smooth_tight - hard)) < 5e-3


@pytest.mark.cuda
def test_torch_tree_cuda_matches_cpu() -> None:
    s = torch.tensor([220.0, 14.5], dtype=torch.float64)
    k = torch.tensor([210.0, 15.0], dtype=torch.float64)
    t = torch.tensor([0.75, 0.50], dtype=torch.float64)
    r = torch.tensor([0.043, 0.043], dtype=torch.float64)
    q = torch.tensor([0.0, -0.18], dtype=torch.float64)
    sig = torch.tensor([0.28, 0.55], dtype=torch.float64)
    is_call = torch.tensor([True, False])

    cpu_p = price_tree_torch(
        s, k, t, r, sig, yield_q=q, is_call=is_call, is_american=True, steps=200
    )
    gpu_p = price_tree_torch(
        s.cuda(),
        k.cuda(),
        t.cuda(),
        r.cuda(),
        sig.cuda(),
        yield_q=q.cuda(),
        is_call=is_call.cuda(),
        is_american=True,
        steps=200,
    ).cpu()
    assert torch.allclose(gpu_p, cpu_p, rtol=1e-12, atol=1e-12)
