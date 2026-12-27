#!/usr/bin/env python
"""Benchmark pricing & Greeks across Python loop, NumPy, C++ OpenMP, PyTorch CPU, and CUDA GPU.

Outputs:
  - benchmarks/results/timing.csv        (pricing latency & throughput vs batch size)
  - benchmarks/results/greeks_timing.csv (C++ FD vs C++ AAD vs Torch Autodiff CPU/CUDA)
"""

from __future__ import annotations

import argparse
import functools
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rich.console import Console
from rich.table import Table

from pricer import _lattice
from pricer.dividends import dividends_to_csr, dividends_to_padded_tensors
from pricer.greeks import autodiff_greeks
from pricer.torch_tree import price_tree_torch

console = Console()
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _make_batch(n: int, seed: int = 2026) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    spots = rng.uniform(180.0, 260.0, size=n)
    strikes = spots * rng.uniform(0.85, 1.15, size=n)
    maturities = rng.uniform(0.25, 1.25, size=n)
    rates = np.full(n, 0.043, dtype=np.float64)
    yields = np.zeros(n, dtype=np.float64)
    vols = rng.uniform(0.20, 0.45, size=n)
    is_call = rng.integers(0, 2, size=n, dtype=np.uint8)
    is_amer = np.ones(n, dtype=np.uint8)
    per_divs = [[(0.15, 0.625), (0.40, 0.625), (0.65, 0.625)] for _ in range(n)]
    div_offsets, div_times, div_amounts = dividends_to_csr(per_divs)
    return {
        "spots": spots,
        "strikes": strikes,
        "maturities": maturities,
        "rates": rates,
        "yields": yields,
        "vols": vols,
        "is_call": is_call,
        "is_amer": is_amer,
        "per_divs": per_divs,
        "div_offsets": div_offsets,
        "div_times": div_times,
        "div_amounts": div_amounts,
    }


def price_python_loop(batch: dict[str, object], steps: int) -> np.ndarray:
    """Pure Python CRR American discrete-dividend binomial pricer (baseline)."""
    spots = batch["spots"]
    strikes = batch["strikes"]
    mats = batch["maturities"]
    rates = batch["rates"]
    yields = batch["yields"]
    vols = batch["vols"]
    is_call = batch["is_call"]
    per_divs = batch["per_divs"]
    n = len(spots)
    out = np.empty(n, dtype=np.float64)

    for i in range(n):
        s, k, t, r, q, sig = (
            float(spots[i]),
            float(strikes[i]),
            float(mats[i]),
            float(rates[i]),
            float(yields[i]),
            float(vols[i]),
        )
        call = bool(is_call[i])
        divs = per_divs[i]
        pv0 = sum(a * math.exp(-r * tm) for tm, a in divs if 0.0 < tm <= t)
        s_star = max(s - pv0, 1e-9)
        dt = t / steps
        u = math.exp(sig * math.sqrt(dt))
        d = 1.0 / u
        ratio = u / d
        disc = math.exp(-r * dt)
        p = (math.exp((r - q) * dt) - d) / (u - d)
        omp = 1.0 - p

        vals = [0.0] * (steps + 1)
        s_node = s_star * (d**steps)
        for j in range(steps + 1):
            pay = (s_node - k) if call else (k - s_node)
            vals[j] = pay if pay > 0.0 else 0.0
            s_node *= ratio

        for step in range(steps - 1, -1, -1):
            t_k = step * dt
            pv_rem = sum(a * math.exp(-r * (tm - t_k)) for tm, a in divs if t_k < tm <= t)
            s_node = s_star * (d**step)
            for j in range(step + 1):
                cont = disc * (p * vals[j + 1] + omp * vals[j])
                full_s = s_node + pv_rem
                ex = (full_s - k) if call else (k - full_s)
                vals[j] = ex if ex > cont else cont
                s_node *= ratio
        out[i] = vals[0]
    return out


def price_numpy_batch(batch: dict[str, object], steps: int) -> np.ndarray:
    """Vectorized NumPy (B, N+1) CRR American discrete-dividend binomial pricer."""
    s = batch["spots"]
    k = batch["strikes"]
    t = batch["maturities"]
    r = batch["rates"]
    q = batch["yields"]
    sig = batch["vols"]
    call = batch["is_call"].astype(bool)
    sign = np.where(call, 1.0, -1.0)
    b = len(s)

    div_t = np.array([[0.15, 0.40, 0.65]], dtype=np.float64)
    div_a = np.array([[0.625, 0.625, 0.625]], dtype=np.float64)
    active0 = (div_t > 1e-12) & (div_t <= t[:, None] + 1e-12)
    pv0 = np.sum(div_a * np.exp(-r[:, None] * div_t) * active0, axis=1)
    s_star = np.maximum(s - pv0, 1e-9)

    dt = t / float(steps)
    vol_step = sig * np.sqrt(dt)
    u = np.exp(vol_step)
    d = np.exp(-vol_step)
    disc = np.exp(-r * dt)
    p = (np.exp((r - q) * dt) - d) / (u - d)
    disc_p = (disc * p)[:, None]
    disc_1mp = (disc * (1.0 - p))[:, None]

    log_u = np.log(u)[:, None]
    log_d = np.log(d)[:, None]
    j_all = np.arange(steps + 1, dtype=np.float64)[None, :]

    # Precompute PV_rem(t_k): shape (B, steps + 1)
    t_grid = np.arange(steps + 1, dtype=np.float64)[None, :] * dt[:, None]
    tau = div_t[:, None, :] - t_grid[:, :, None]
    active_k = (tau > 1e-12) & (div_t[:, None, :] <= t[:, None, None] + 1e-12)
    pv_rem = np.sum(
        div_a[:, None, :] * np.exp(-r[:, None, None] * np.maximum(tau, 0.0)) * active_k, axis=2
    )

    spot_n = s_star[:, None] * np.exp(j_all * log_u + (float(steps) - j_all) * log_d)
    vals = np.maximum(sign[:, None] * (spot_n - k[:, None]), 0.0)

    for step in range(steps - 1, -1, -1):
        cont = disc_p * vals[:, 1:] + disc_1mp * vals[:, :-1]
        j_s = j_all[:, : step + 1]
        s_node = s_star[:, None] * np.exp(j_s * log_u + (float(step) - j_s) * log_d)
        s_node += pv_rem[:, step : step + 1]
        ex = sign[:, None] * (s_node - k[:, None])
        vals = np.maximum(ex, cont)

    return vals[:, 0].reshape(b)


def _time_fn(fn, *, warmup: int = 1, repeats: int = 3, sync_cuda: bool = False) -> float:
    for _ in range(warmup):
        fn()
    if sync_cuda:
        torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        if sync_cuda:
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(times))


def run_pricing_benchmarks(
    batch_sizes: list[int],
    steps: int,
    output_path: Path,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    has_cuda = torch.cuda.is_available()

    for b in batch_sizes:
        batch = _make_batch(b)
        repeats = 5 if b <= 1024 else 3

        # 1. Pure Python loop (run directly for B <= 64 to keep runtime bounded)
        if b <= 64:
            ms_py = _time_fn(
                functools.partial(price_python_loop, batch, steps), warmup=0, repeats=2
            )
            rows.append(
                {
                    "backend": "python_loop",
                    "dtype": "float64",
                    "batch_size": b,
                    "steps": steps,
                    "median_ms": ms_py,
                    "us_per_option": (ms_py * 1e3) / b,
                    "options_per_sec": b / (ms_py * 1e-3),
                }
            )

        # 2. Vectorized NumPy
        if b <= 4096:
            ms_np = _time_fn(
                functools.partial(price_numpy_batch, batch, steps), warmup=1, repeats=repeats
            )
            rows.append(
                {
                    "backend": "numpy_cpu",
                    "dtype": "float64",
                    "batch_size": b,
                    "steps": steps,
                    "median_ms": ms_np,
                    "us_per_option": (ms_np * 1e3) / b,
                    "options_per_sec": b / (ms_np * 1e-3),
                }
            )

        # 3. C++ via _lattice bindings (1 thread & OpenMP max threads)
        for label, threads in (("cpp_1thread", 1), ("cpp_openmp", 0)):
            ms_cpp = _time_fn(
                functools.partial(
                    _lattice.price_batch,
                    batch["spots"],
                    batch["strikes"],
                    batch["maturities"],
                    batch["rates"],
                    batch["yields"],
                    batch["vols"],
                    batch["is_call"],
                    batch["is_amer"],
                    batch["div_offsets"],
                    batch["div_times"],
                    batch["div_amounts"],
                    steps,
                    _lattice.TreeMethod.CRR,
                    threads,
                ),
                warmup=1,
                repeats=repeats,
            )
            rows.append(
                {
                    "backend": label,
                    "dtype": "float64",
                    "batch_size": b,
                    "steps": steps,
                    "median_ms": ms_cpp,
                    "us_per_option": (ms_cpp * 1e3) / b,
                    "options_per_sec": b / (ms_cpp * 1e-3),
                }
            )

        # 4. PyTorch CPU (float64)
        if b <= 4096:
            dev_cpu = torch.device("cpu")
            s_c = torch.as_tensor(batch["spots"], device=dev_cpu, dtype=torch.float64)
            k_c = torch.as_tensor(batch["strikes"], device=dev_cpu, dtype=torch.float64)
            t_c = torch.as_tensor(batch["maturities"], device=dev_cpu, dtype=torch.float64)
            r_c = torch.as_tensor(batch["rates"], device=dev_cpu, dtype=torch.float64)
            q_c = torch.as_tensor(batch["yields"], device=dev_cpu, dtype=torch.float64)
            v_c = torch.as_tensor(batch["vols"], device=dev_cpu, dtype=torch.float64)
            ic_c = torch.as_tensor(batch["is_call"].astype(bool), device=dev_cpu)
            dt_c, da_c = dividends_to_padded_tensors(
                batch["per_divs"], device=dev_cpu, dtype=torch.float64
            )
            with torch.no_grad():
                ms_tc = _time_fn(
                    functools.partial(
                        price_tree_torch,
                        s_c,
                        k_c,
                        t_c,
                        r_c,
                        v_c,
                        yield_q=q_c,
                        is_call=ic_c,
                        is_american=True,
                        div_times=dt_c,
                        div_amounts=da_c,
                        steps=steps,
                    ),
                    warmup=1,
                    repeats=repeats,
                )
            rows.append(
                {
                    "backend": "torch_cpu",
                    "dtype": "float64",
                    "batch_size": b,
                    "steps": steps,
                    "median_ms": ms_tc,
                    "us_per_option": (ms_tc * 1e3) / b,
                    "options_per_sec": b / (ms_tc * 1e-3),
                }
            )

        # 5. PyTorch CUDA (float64 and float32)
        if has_cuda:
            dev_gpu = torch.device("cuda")
            for dt_name, dt_torch in (("float64", torch.float64), ("float32", torch.float32)):
                s_g = torch.as_tensor(batch["spots"], device=dev_gpu, dtype=dt_torch)
                k_g = torch.as_tensor(batch["strikes"], device=dev_gpu, dtype=dt_torch)
                t_g = torch.as_tensor(batch["maturities"], device=dev_gpu, dtype=dt_torch)
                r_g = torch.as_tensor(batch["rates"], device=dev_gpu, dtype=dt_torch)
                q_g = torch.as_tensor(batch["yields"], device=dev_gpu, dtype=dt_torch)
                v_g = torch.as_tensor(batch["vols"], device=dev_gpu, dtype=dt_torch)
                ic_g = torch.as_tensor(batch["is_call"].astype(bool), device=dev_gpu)
                dt_g, da_g = dividends_to_padded_tensors(
                    batch["per_divs"], device=dev_gpu, dtype=dt_torch
                )
                with torch.no_grad():
                    ms_tg = _time_fn(
                        functools.partial(
                            price_tree_torch,
                            s_g,
                            k_g,
                            t_g,
                            r_g,
                            v_g,
                            yield_q=q_g,
                            is_call=ic_g,
                            is_american=True,
                            div_times=dt_g,
                            div_amounts=da_g,
                            steps=steps,
                        ),
                        warmup=2,
                        repeats=repeats,
                        sync_cuda=True,
                    )
                rows.append(
                    {
                        "backend": f"torch_cuda_{dt_name}",
                        "dtype": dt_name,
                        "batch_size": b,
                        "steps": steps,
                        "median_ms": ms_tg,
                        "us_per_option": (ms_tg * 1e3) / b,
                        "options_per_sec": b / (ms_tg * 1e-3),
                    }
                )

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def run_greeks_benchmarks(
    batch_sizes: list[int],
    steps: int,
    output_path: Path,
) -> pd.DataFrame:
    """Compare C++ OpenMP FD, C++ OpenMP AAD, Torch Autodiff CPU, and Torch Autodiff CUDA."""
    rows: list[dict[str, object]] = []
    has_cuda = torch.cuda.is_available()

    for b in batch_sizes:
        batch = _make_batch(b)

        ms_fd = _time_fn(
            functools.partial(
                _lattice.greeks_fd,
                batch["spots"],
                batch["strikes"],
                batch["maturities"],
                batch["rates"],
                batch["yields"],
                batch["vols"],
                batch["is_call"],
                batch["is_amer"],
                batch["div_offsets"],
                batch["div_times"],
                batch["div_amounts"],
                steps,
            ),
            warmup=1,
            repeats=3,
        )
        ms_aad = _time_fn(
            functools.partial(
                _lattice.price_adjoint,
                batch["spots"],
                batch["strikes"],
                batch["maturities"],
                batch["rates"],
                batch["yields"],
                batch["vols"],
                batch["is_call"],
                batch["is_amer"],
                batch["div_offsets"],
                batch["div_times"],
                batch["div_amounts"],
                steps,
            ),
            warmup=1,
            repeats=3,
        )
        rows.append(
            {
                "method": "cpp_fd_openmp",
                "batch_size": b,
                "steps": steps,
                "median_ms": ms_fd,
                "us_per_option": ms_fd * 1e3 / b,
            }
        )
        rows.append(
            {
                "method": "cpp_aad_openmp",
                "batch_size": b,
                "steps": steps,
                "median_ms": ms_aad,
                "us_per_option": ms_aad * 1e3 / b,
            }
        )

        # Torch autodiff (first-order Greeks without Gamma, matching AAD output set)
        devices = [("torch_autodiff_cpu_fp64", torch.device("cpu"), torch.float64)]
        if has_cuda:
            devices.append(("torch_autodiff_cuda_fp64", torch.device("cuda"), torch.float64))
            devices.append(("torch_autodiff_cuda_fp32", torch.device("cuda"), torch.float32))

        for label, dev, dt_t in devices:
            if dev.type == "cpu" and b > 1024:
                continue
            s_t = torch.as_tensor(batch["spots"], device=dev, dtype=dt_t)
            k_t = torch.as_tensor(batch["strikes"], device=dev, dtype=dt_t)
            t_t = torch.as_tensor(batch["maturities"], device=dev, dtype=dt_t)
            r_t = torch.as_tensor(batch["rates"], device=dev, dtype=dt_t)
            q_t = torch.as_tensor(batch["yields"], device=dev, dtype=dt_t)
            v_t = torch.as_tensor(batch["vols"], device=dev, dtype=dt_t)
            ic_t = torch.as_tensor(batch["is_call"].astype(bool), device=dev)
            dt_d, da_d = dividends_to_padded_tensors(batch["per_divs"], device=dev, dtype=dt_t)
            ms_ad = _time_fn(
                functools.partial(
                    autodiff_greeks,
                    s_t,
                    k_t,
                    t_t,
                    r_t,
                    v_t,
                    yield_q=q_t,
                    is_call=ic_t,
                    is_american=True,
                    div_times=dt_d,
                    div_amounts=da_d,
                    steps=steps,
                    smooth_max_temp=None,
                    compute_gamma=False,
                ),
                warmup=1,
                repeats=3,
                sync_cuda=(dev.type == "cuda"),
            )
            rows.append(
                {
                    "method": label,
                    "batch_size": b,
                    "steps": steps,
                    "median_ms": ms_ad,
                    "us_per_option": ms_ad * 1e3 / b,
                }
            )

    df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark pricing & Greeks across all backends.")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument(
        "--batches",
        type=int,
        nargs="+",
        default=[1, 16, 64, 256, 1024, 4096, 16384],
    )
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    timing_df = run_pricing_benchmarks(args.batches, args.steps, args.results_dir / "timing.csv")
    greeks_df = run_greeks_benchmarks(
        [64, 256, 1024, 4096], args.steps, args.results_dir / "greeks_timing.csv"
    )

    table = Table(title=f"Pricing Latency (N={args.steps} CRR American Discrete-Dividend)")
    table.add_column("Backend", style="cyan")
    table.add_column("Batch", justify="right")
    table.add_column("Median (ms)", justify="right")
    table.add_column("us/opt", justify="right")
    table.add_column("Opts/sec", justify="right")
    for _, row in timing_df.iterrows():
        table.add_row(
            str(row["backend"]),
            str(int(row["batch_size"])),
            f"{row['median_ms']:.2f}",
            f"{row['us_per_option']:.2f}",
            f"{row['options_per_sec']:,.0f}",
        )
    console.print(table)

    g_table = Table(title=f"Greeks Latency: C++ FD vs C++ AAD vs Torch Autodiff (N={args.steps})")
    g_table.add_column("Method", style="cyan")
    g_table.add_column("Batch", justify="right")
    g_table.add_column("Median (ms)", justify="right")
    g_table.add_column("us/opt", justify="right")
    for _, row in greeks_df.iterrows():
        g_table.add_row(
            str(row["method"]),
            str(int(row["batch_size"])),
            f"{row['median_ms']:.2f}",
            f"{row['us_per_option']:.2f}",
        )
    console.print(g_table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
