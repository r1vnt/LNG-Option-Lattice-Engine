"""Cross-engine parity tests: C++ OpenMP, PyTorch CPU, and PyTorch CUDA on 10,000 options."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from pricer.dividends import dividends_to_csr, dividends_to_padded_tensors
from pricer.torch_tree import price_tree_torch


def _run_torch_chunked(
    batch: Any,
    *,
    device: torch.device,
    steps: int,
    method: str,
    chunk_size: int = 2048,
) -> np.ndarray:
    """Evaluate 10,000 options (with discrete dividends) in bounded chunks on CPU or CUDA."""
    n = len(batch.spots)
    out = np.empty(n, dtype=np.float64)
    with torch.no_grad():
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            p = price_tree_torch(
                torch.as_tensor(batch.spots[start:end], device=device, dtype=torch.float64),
                torch.as_tensor(batch.strikes[start:end], device=device, dtype=torch.float64),
                torch.as_tensor(batch.maturities[start:end], device=device, dtype=torch.float64),
                torch.as_tensor(batch.rates[start:end], device=device, dtype=torch.float64),
                torch.as_tensor(batch.volatilities[start:end], device=device, dtype=torch.float64),
                yield_q=torch.as_tensor(
                    batch.yields[start:end], device=device, dtype=torch.float64
                ),
                is_call=torch.as_tensor(batch.is_call[start:end].astype(bool), device=device),
                is_american=torch.as_tensor(
                    batch.is_american[start:end].astype(bool), device=device
                ),
                div_times=torch.as_tensor(
                    batch.div_times_padded[start:end], device=device, dtype=torch.float64
                ),
                div_amounts=torch.as_tensor(
                    batch.div_amounts_padded[start:end], device=device, dtype=torch.float64
                ),
                steps=steps,
                method=method,
            )
            out[start:end] = p.cpu().numpy()
    return out


def test_cross_engine_cpp_vs_torch_cpu_10k_options(random_batch_10k: Any) -> None:
    from pricer import _lattice

    b = random_batch_10k
    steps = 100

    # Confirm set_num_threads works and produces identical results across thread counts.
    _lattice.set_num_threads(2)
    cpp_t2 = _lattice.price_batch(
        b.spots,
        b.strikes,
        b.maturities,
        b.rates,
        b.yields,
        b.volatilities,
        b.is_call,
        b.is_american,
        b.div_offsets,
        b.div_times,
        b.div_amounts,
        steps=steps,
        method=_lattice.TreeMethod.CRR,
    )
    _lattice.set_num_threads(_lattice.openmp_max_threads())
    cpp_prices = _lattice.price_batch(
        b.spots,
        b.strikes,
        b.maturities,
        b.rates,
        b.yields,
        b.volatilities,
        b.is_call,
        b.is_american,
        b.div_offsets,
        b.div_times,
        b.div_amounts,
        steps=steps,
        method=_lattice.TreeMethod.CRR,
    )
    np.testing.assert_array_equal(cpp_t2, cpp_prices)

    cpu_prices = _run_torch_chunked(b, device=torch.device("cpu"), steps=steps, method="crr")

    assert cpp_prices.shape == (10_000,)
    np.testing.assert_allclose(cpu_prices, cpp_prices, rtol=1e-10, atol=1e-10)


@pytest.mark.cuda
def test_cross_engine_cpp_vs_torch_cuda_10k_options(random_batch_10k: Any) -> None:
    from pricer import _lattice

    b = random_batch_10k
    steps = 100

    cpp_prices = _lattice.price_batch(
        b.spots,
        b.strikes,
        b.maturities,
        b.rates,
        b.yields,
        b.volatilities,
        b.is_call,
        b.is_american,
        b.div_offsets,
        b.div_times,
        b.div_amounts,
        steps=steps,
        method=_lattice.TreeMethod.CRR,
    )
    cuda_prices = _run_torch_chunked(b, device=torch.device("cuda"), steps=steps, method="crr")

    assert cuda_prices.shape == (10_000,)
    np.testing.assert_allclose(cuda_prices, cpp_prices, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("method", ["crr", "lr"])
def test_cross_engine_discrete_dividends_all_backends(method: str) -> None:
    _lattice = pytest.importorskip("pricer._lattice")

    n = 128
    rng = np.random.default_rng(99)
    spots = rng.uniform(180.0, 260.0, size=n)
    strikes = spots * rng.uniform(0.85, 1.15, size=n)
    mats = rng.uniform(0.3, 1.2, size=n)
    rates = np.full(n, 0.043)
    yields = np.zeros(n)
    vols = rng.uniform(0.20, 0.40, size=n)
    is_call = rng.integers(0, 2, size=n, dtype=np.uint8)
    is_amer = np.ones(n, dtype=np.uint8)
    per_divs = [[(0.15, 0.625), (0.40, 0.625), (0.65, 0.625), (0.90, 0.625)] for _ in range(n)]

    div_offsets, div_times, div_amounts = dividends_to_csr(per_divs)
    cpp_method = _lattice.TreeMethod.LeisenReimer if method == "lr" else _lattice.TreeMethod.CRR
    cpp_p = _lattice.price_batch(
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
        151,
        cpp_method,
    )

    devices = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    for dev in devices:
        div_t, div_a = dividends_to_padded_tensors(per_divs, device=dev, dtype=torch.float64)
        torch_p = (
            price_tree_torch(
                torch.as_tensor(spots, device=dev),
                torch.as_tensor(strikes, device=dev),
                torch.as_tensor(mats, device=dev),
                torch.as_tensor(rates, device=dev),
                torch.as_tensor(vols, device=dev),
                yield_q=torch.as_tensor(yields, device=dev),
                is_call=torch.as_tensor(is_call.astype(bool), device=dev),
                is_american=torch.as_tensor(is_amer.astype(bool), device=dev),
                div_times=div_t,
                div_amounts=div_a,
                steps=151,
                method=method,
            )
            .cpu()
            .numpy()
        )
        np.testing.assert_allclose(torch_p, cpp_p, rtol=1e-10, atol=1e-10)


@pytest.mark.cuda
def test_cross_engine_custom_cuda_kernel_matches_cpp(random_batch_10k: Any) -> None:
    """Verify optional custom CUDA kernel (_lattice.price_cuda) when compiled with nvcc."""
    from pricer import _lattice

    if not _lattice.cuda_available():
        pytest.skip("Native CUDA kernel not compiled (nvcc / LATTICE_CUDA=ON required)")

    b = random_batch_10k
    steps = 100
    cpp_p = _lattice.price_batch(
        b.spots,
        b.strikes,
        b.maturities,
        b.rates,
        b.yields,
        b.volatilities,
        b.is_call,
        b.is_american,
        b.div_offsets,
        b.div_times,
        b.div_amounts,
        steps=steps,
        method=_lattice.TreeMethod.CRR,
    )
    cuda_p = _lattice.price_cuda(
        b.spots,
        b.strikes,
        b.maturities,
        b.rates,
        b.yields,
        b.volatilities,
        b.is_call,
        b.is_american,
        b.div_offsets,
        b.div_times,
        b.div_amounts,
        steps=steps,
        method=_lattice.TreeMethod.CRR,
    )
    np.testing.assert_allclose(cuda_p, cpp_p, rtol=1e-6, atol=1e-6)
