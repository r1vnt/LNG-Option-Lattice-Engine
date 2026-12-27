#!/usr/bin/env python
"""Day 4 Speed, Steps, Precision & Crossover Benchmarks across 7 implementations.

Implementations compared:
  1. python_loop      - Naive pure-Python loop with Python lists
  2. numpy_cpu        - Vectorised NumPy over the batch
  3. cpp_1thread      - C++ single-threaded (OMP_NUM_THREADS=1)
  4. cpp_openmp       - C++ OpenMP across all CPU cores
  5. torch_cpu        - PyTorch on CPU (float64, explicit thread count)
  6. torch_cuda_fp64  - PyTorch on CUDA (float64)
  7. torch_cuda_fp32  - PyTorch on CUDA (float32)

Timing rules:
  - 3 warm-up runs discarded; median of >= 10 timed runs reported.
  - CUDA runs timed with torch.cuda.Event pairs + torch.cuda.synchronize().
  - OMP_NUM_THREADS and torch.set_num_threads fixed explicitly per CPU run.

Outputs:
  - benchmarks/results/speed.csv
  - benchmarks/results/precision.csv
  - benchmarks/results/timing.csv (mirror of batch sweep for backward compatibility)
"""

from __future__ import annotations

import argparse
import functools
import gc
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rich.console import Console
from rich.table import Table

from pricer import _lattice
from pricer.dividends import dividends_to_csr, dividends_to_padded_tensors
from pricer.torch_tree import price_tree_torch

console = Console()
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _make_batch(n: int, seed: int = 2026) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    spots = np.ascontiguousarray(rng.uniform(180.0, 260.0, size=n), dtype=np.float64)
    strikes = np.ascontiguousarray(spots * rng.uniform(0.85, 1.15, size=n), dtype=np.float64)
    maturities = np.ascontiguousarray(rng.uniform(0.25, 1.25, size=n), dtype=np.float64)
    rates = np.full(n, 0.043, dtype=np.float64)
    yields = np.zeros(n, dtype=np.float64)
    vols = np.ascontiguousarray(rng.uniform(0.20, 0.45, size=n), dtype=np.float64)
    is_call = np.ascontiguousarray(rng.integers(0, 2, size=n), dtype=np.uint8)
    is_amer = np.ones(n, dtype=np.uint8)
    # 3 quarterly Cheniere-like discrete dividends per option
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


def price_python_loop(batch: dict[str, object], steps: int) -> list[float]:
    """Naive pure-Python CRR American discrete-dividend pricer using Python lists."""
    spots = batch["spots"].tolist()  # type: ignore[union-attr]
    strikes = batch["strikes"].tolist()  # type: ignore[union-attr]
    mats = batch["maturities"].tolist()  # type: ignore[union-attr]
    rates = batch["rates"].tolist()  # type: ignore[union-attr]
    yields = batch["yields"].tolist()  # type: ignore[union-attr]
    vols = batch["vols"].tolist()  # type: ignore[union-attr]
    is_call = batch["is_call"].tolist()  # type: ignore[union-attr]
    per_divs = batch["per_divs"]
    out: list[float] = []

    for i in range(len(spots)):
        s, k, t, r, q, sig = spots[i], strikes[i], mats[i], rates[i], yields[i], vols[i]
        call = bool(is_call[i])
        divs = per_divs[i]  # type: ignore[index]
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
        out.append(vals[0])
    return out


def price_numpy_batch(batch: dict[str, object], steps: int) -> np.ndarray:
    """Vectorised NumPy (B, N+1) CRR American discrete-dividend pricer."""
    s = batch["spots"]
    k = batch["strikes"]
    t = batch["maturities"]
    r = batch["rates"]
    q = batch["yields"]
    sig = batch["vols"]
    call = batch["is_call"].astype(bool)  # type: ignore[union-attr]
    sign = np.where(call, 1.0, -1.0)
    b = len(s)  # type: ignore[arg-type]

    div_t = np.array([[0.15, 0.40, 0.65]], dtype=np.float64)
    div_a = np.array([[0.625, 0.625, 0.625]], dtype=np.float64)
    active0 = (div_t > 1e-12) & (div_t <= t[:, None] + 1e-12)  # type: ignore[index]
    pv0 = np.sum(div_a * np.exp(-r[:, None] * div_t) * active0, axis=1)  # type: ignore[index]
    s_star = np.maximum(s - pv0, 1e-9)  # type: ignore[operator]

    dt = t / float(steps)  # type: ignore[operator]
    vol_step = sig * np.sqrt(dt)  # type: ignore[operator]
    u = np.exp(vol_step)
    d = np.exp(-vol_step)
    disc = np.exp(-r * dt)  # type: ignore[operator]
    p = (np.exp((r - q) * dt) - d) / (u - d)  # type: ignore[operator]
    disc_p = (disc * p)[:, None]
    disc_1mp = (disc * (1.0 - p))[:, None]

    log_u = np.log(u)[:, None]
    log_d = np.log(d)[:, None]
    j_all = np.arange(steps + 1, dtype=np.float64)[None, :]

    t_grid = np.arange(steps + 1, dtype=np.float64)[None, :] * dt[:, None]
    tau = div_t[:, None, :] - t_grid[:, :, None]
    active_k = (tau > 1e-12) & (div_t[:, None, :] <= t[:, None, None] + 1e-12)  # type: ignore[index]
    pv_rem = np.sum(
        div_a[:, None, :] * np.exp(-r[:, None, None] * np.maximum(tau, 0.0)) * active_k,  # type: ignore[index]
        axis=2,
    )

    spot_n = s_star[:, None] * np.exp(j_all * log_u + (float(steps) - j_all) * log_d)
    vals = np.maximum(sign[:, None] * (spot_n - k[:, None]), 0.0)  # type: ignore[index]

    for step in range(steps - 1, -1, -1):
        cont = disc_p * vals[:, 1:] + disc_1mp * vals[:, :-1]
        j_s = j_all[:, : step + 1]
        s_node = s_star[:, None] * np.exp(j_s * log_u + (float(step) - j_s) * log_d)
        s_node += pv_rem[:, step : step + 1]
        ex = sign[:, None] * (s_node - k[:, None])  # type: ignore[index]
        vals = np.maximum(ex, cont)

    return vals[:, 0].reshape(b)


def _time_cpu_seconds(fn, *, warmup: int = 3, repeats: int = 10) -> float:
    for _ in range(warmup):
        fn()
    times: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def _time_cuda_seconds(fn, *, warmup: int = 3, repeats: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(repeats):
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        ev_start.record()
        fn()
        ev_end.record()
        torch.cuda.synchronize()
        times.append(ev_start.elapsed_time(ev_end) * 1e-3)
    return float(np.median(times))


def _run_torch_no_grad(
    batch: dict[str, object],
    steps: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    warmup: int,
    repeats: int,
    chunk_size: int | None = None,
) -> tuple[float, np.ndarray]:
    """Time PyTorch forward tree pricing cleanly (chunking only if needed for VRAM)."""
    b = len(batch["spots"])  # type: ignore[arg-type]
    if chunk_size is None:
        s_t = torch.as_tensor(batch["spots"], device=device, dtype=dtype)
        k_t = torch.as_tensor(batch["strikes"], device=device, dtype=dtype)
        t_t = torch.as_tensor(batch["maturities"], device=device, dtype=dtype)
        r_t = torch.as_tensor(batch["rates"], device=device, dtype=dtype)
        q_t = torch.as_tensor(batch["yields"], device=device, dtype=dtype)
        v_t = torch.as_tensor(batch["vols"], device=device, dtype=dtype)
        ic_t = torch.as_tensor(batch["is_call"].astype(bool), device=device)  # type: ignore[union-attr]
        dt_t, da_t = dividends_to_padded_tensors(batch["per_divs"], device=device, dtype=dtype)  # type: ignore[arg-type]

        last_out: list[torch.Tensor] = []

        def _call() -> None:
            with torch.no_grad():
                out = price_tree_torch(
                    s_t,
                    k_t,
                    t_t,
                    r_t,
                    v_t,
                    yield_q=q_t,
                    is_call=ic_t,
                    is_american=True,
                    div_times=dt_t,
                    div_amounts=da_t,
                    steps=steps,
                )
            if not last_out:
                last_out.append(out.detach().cpu())

        med_s = (
            _time_cuda_seconds(_call, warmup=warmup, repeats=repeats)
            if device.type == "cuda"
            else _time_cpu_seconds(_call, warmup=warmup, repeats=repeats)
        )
        return med_s, last_out[0].numpy().astype(np.float64)

    # Chunked GPU/CPU evaluation when single-shot exceeds VRAM (e.g. B=100,000, N=500 fp64)
    chunks = []
    for s0 in range(0, b, chunk_size):
        s1 = min(s0 + chunk_size, b)
        dt_t, da_t = dividends_to_padded_tensors(
            batch["per_divs"][s0:s1],
            device=device,
            dtype=dtype,  # type: ignore[index]
        )
        chunks.append(
            (
                torch.as_tensor(batch["spots"][s0:s1], device=device, dtype=dtype),  # type: ignore[index]
                torch.as_tensor(batch["strikes"][s0:s1], device=device, dtype=dtype),  # type: ignore[index]
                torch.as_tensor(batch["maturities"][s0:s1], device=device, dtype=dtype),  # type: ignore[index]
                torch.as_tensor(batch["rates"][s0:s1], device=device, dtype=dtype),  # type: ignore[index]
                torch.as_tensor(batch["yields"][s0:s1], device=device, dtype=dtype),  # type: ignore[index]
                torch.as_tensor(batch["vols"][s0:s1], device=device, dtype=dtype),  # type: ignore[index]
                torch.as_tensor(batch["is_call"][s0:s1].astype(bool), device=device),  # type: ignore[index]
                dt_t,
                da_t,
            )
        )

    out_arr = np.empty(b, dtype=np.float64)

    def _call_chunked() -> None:
        with torch.no_grad():
            pos = 0
            for s_t, k_t, t_t, r_t, q_t, v_t, ic_t, dt_t, da_t in chunks:
                res = price_tree_torch(
                    s_t,
                    k_t,
                    t_t,
                    r_t,
                    v_t,
                    yield_q=q_t,
                    is_call=ic_t,
                    is_american=True,
                    div_times=dt_t,
                    div_amounts=da_t,
                    steps=steps,
                )
                sz = int(res.shape[0])
                out_arr[pos : pos + sz] = res.detach().cpu().numpy()
                pos += sz

    med_s = (
        _time_cuda_seconds(_call_chunked, warmup=warmup, repeats=repeats)
        if device.type == "cuda"
        else _time_cpu_seconds(_call_chunked, warmup=warmup, repeats=repeats)
    )
    return med_s, out_arr


def compute_crossover(df_batch: pd.DataFrame, gpu_impl: str) -> float | None:
    """Log-log interpolate batch size where ``gpu_impl`` overtakes ``cpp_openmp``."""
    cpp = df_batch[df_batch["implementation"] == "cpp_openmp"].sort_values("batch")
    gpu = df_batch[df_batch["implementation"] == gpu_impl].sort_values("batch")
    merged = pd.merge(
        cpp[["batch", "options_per_second"]],
        gpu[["batch", "options_per_second"]],
        on="batch",
        suffixes=("_cpp", "_gpu"),
    )
    if merged.empty:
        return None
    diff = np.log10(merged["options_per_second_gpu"].to_numpy()) - np.log10(
        merged["options_per_second_cpp"].to_numpy()
    )
    batches = merged["batch"].to_numpy(dtype=float)
    for i in range(len(diff) - 1):
        if diff[i] <= 0.0 and diff[i + 1] > 0.0:
            frac = -diff[i] / (diff[i + 1] - diff[i])
            return float(
                10.0
                ** (
                    math.log10(batches[i])
                    + frac * (math.log10(batches[i + 1]) - math.log10(batches[i]))
                )
            )
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Day 4 speed, steps & precision benchmarks.")
    parser.add_argument(
        "--batches", type=int, nargs="+", default=[1, 10, 100, 1_000, 10_000, 100_000]
    )
    parser.add_argument("--batch-n", type=int, default=500)
    parser.add_argument("--steps-sweep", type=int, nargs="+", default=[100, 250, 500, 1_000, 2_000])
    parser.add_argument("--steps-batch", type=int, default=10_000)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    max_threads = _lattice.openmp_max_threads()
    has_cuda = torch.cuda.is_available()
    rows: list[dict[str, object]] = []
    precision_rows: list[dict[str, object]] = []

    def _add(sweep: str, impl: str, batch: int, n_steps: int, dtype: str, med_s: float) -> None:
        rows.append(
            {
                "sweep": sweep,
                "implementation": impl,
                "batch": batch,
                "N": n_steps,
                "dtype": dtype,
                "median_seconds": med_s,
                "options_per_second": float(batch) / med_s,
            }
        )
        console.print(
            f"[dim]{sweep:11s}[/dim] {impl:16s} B={batch:7d} N={n_steps:4d} "
            f"{dtype:7s} -> {med_s * 1e3:9.3f} ms  ({batch / med_s:11,.1f} opts/s)"
        )

    # ==========================================================================
    # Sweep 1: Batch size (1 .. 100,000) at N = 500 across all 7 implementations
    # ==========================================================================
    console.rule(
        f"Sweep 1: Batch Size at N = {args.batch_n} (warmup={args.warmup}, repeats={args.repeats})"
    )
    n_fixed = args.batch_n

    for b in args.batches:
        batch = _make_batch(b)

        # 1. Naive pure Python loop (B <= 100; 100 opts @ N=500 is ~1.5 s/run)
        if b <= 100:
            rep_py = args.repeats if b <= 10 else max(3, args.repeats // 2)
            wu_py = args.warmup if b <= 10 else 1
            med = _time_cpu_seconds(
                functools.partial(price_python_loop, batch, n_fixed), warmup=wu_py, repeats=rep_py
            )
            _add("batch_sweep", "python_loop", b, n_fixed, "float64", med)

        # 2. NumPy vectorised (B <= 10,000)
        if b <= 10_000:
            os.environ["OMP_NUM_THREADS"] = str(max_threads)
            rep_np = args.repeats if b <= 1_000 else max(3, args.repeats // 2)
            med = _time_cpu_seconds(
                functools.partial(price_numpy_batch, batch, n_fixed),
                warmup=args.warmup if b <= 1_000 else 1,
                repeats=rep_np,
            )
            _add("batch_sweep", "numpy_cpu", b, n_fixed, "float64", med)

        # 3 & 4. C++ single-threaded (OMP_NUM_THREADS=1) & OpenMP all cores
        for impl, n_thr in (("cpp_1thread", 1), ("cpp_openmp", max_threads)):
            os.environ["OMP_NUM_THREADS"] = str(n_thr)
            _lattice.set_num_threads(n_thr)
            rep_cpp = args.repeats if (b < 100_000 or n_thr > 1) else 3
            wu_cpp = args.warmup if (b < 100_000 or n_thr > 1) else 1
            med = _time_cpu_seconds(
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
                    n_fixed,
                    _lattice.TreeMethod.CRR,
                    n_thr,
                ),
                warmup=wu_cpp,
                repeats=rep_cpp,
            )
            _add("batch_sweep", impl, b, n_fixed, "float64", med)

        # 5. PyTorch CPU (float64, explicit thread count)
        if b <= 10_000:
            os.environ["OMP_NUM_THREADS"] = str(max_threads)
            torch.set_num_threads(max_threads)
            rep_tc = args.repeats if b <= 1_000 else max(3, args.repeats // 2)
            med, _ = _run_torch_no_grad(
                batch,
                n_fixed,
                device=torch.device("cpu"),
                dtype=torch.float64,
                warmup=args.warmup if b <= 1_000 else 1,
                repeats=rep_tc,
            )
            _add("batch_sweep", "torch_cpu", b, n_fixed, "float64", med)

        # 6 & 7. PyTorch CUDA (float64 & float32)
        if has_cuda:
            cuda_outputs: dict[str, tuple[float, np.ndarray]] = {}
            for impl, dt_t, dt_name in (
                ("torch_cuda_fp64", torch.float64, "float64"),
                ("torch_cuda_fp32", torch.float32, "float32"),
            ):
                gc.collect()
                torch.cuda.empty_cache()
                chunk = (
                    25_000
                    if (b >= 100_000 and dt_t == torch.float64)
                    else (50_000 if b >= 100_000 else None)
                )
                med, prices = _run_torch_no_grad(
                    batch,
                    n_fixed,
                    device=torch.device("cuda"),
                    dtype=dt_t,
                    warmup=args.warmup,
                    repeats=args.repeats,
                    chunk_size=chunk,
                )
                _add("batch_sweep", impl, b, n_fixed, dt_name, med)
                cuda_outputs[dt_name] = (med, prices)

            # Sweep 4: Precision check on CUDA at B = 10,000 (and 100,000)
            if b in (10_000, 100_000):
                t64, p64 = cuda_outputs["float64"]
                t32, p32 = cuda_outputs["float32"]
                abs_diff_cents = np.abs(p32 - p64) * 100.0
                precision_rows.append(
                    {
                        "batch": b,
                        "N": n_fixed,
                        "fp64_median_seconds": t64,
                        "fp32_median_seconds": t32,
                        "fp32_speedup_x": t64 / t32,
                        "max_abs_diff_cents": float(np.max(abs_diff_cents)),
                        "p99_abs_diff_cents": float(np.percentile(abs_diff_cents, 99)),
                        "mean_abs_diff_cents": float(np.mean(abs_diff_cents)),
                    }
                )

    # ==========================================================================
    # Sweep 2: Steps (100, 250, 500, 1,000, 2,000) at batch = 10,000
    # ==========================================================================
    console.rule(f"Sweep 2: Steps at B = {args.steps_batch}")
    b_steps = args.steps_batch
    batch_s = _make_batch(b_steps, seed=2027)

    for n_st in args.steps_sweep:
        for impl, n_thr in (("cpp_1thread", 1), ("cpp_openmp", max_threads)):
            if n_thr == 1 and n_st >= 2_000:
                rep_s, wu_s = 3, 1
            else:
                rep_s, wu_s = args.repeats, args.warmup
            os.environ["OMP_NUM_THREADS"] = str(n_thr)
            _lattice.set_num_threads(n_thr)
            med = _time_cpu_seconds(
                functools.partial(
                    _lattice.price_batch,
                    batch_s["spots"],
                    batch_s["strikes"],
                    batch_s["maturities"],
                    batch_s["rates"],
                    batch_s["yields"],
                    batch_s["vols"],
                    batch_s["is_call"],
                    batch_s["is_amer"],
                    batch_s["div_offsets"],
                    batch_s["div_times"],
                    batch_s["div_amounts"],
                    n_st,
                    _lattice.TreeMethod.CRR,
                    n_thr,
                ),
                warmup=wu_s,
                repeats=rep_s,
            )
            _add("steps_sweep", impl, b_steps, n_st, "float64", med)

        if has_cuda:
            for impl, dt_t, dt_name in (
                ("torch_cuda_fp64", torch.float64, "float64"),
                ("torch_cuda_fp32", torch.float32, "float32"),
            ):
                gc.collect()
                torch.cuda.empty_cache()
                chunk = 5_000 if (n_st >= 2_000 and dt_t == torch.float64) else None
                med, _ = _run_torch_no_grad(
                    batch_s,
                    n_st,
                    device=torch.device("cuda"),
                    dtype=dt_t,
                    warmup=args.warmup,
                    repeats=args.repeats,
                    chunk_size=chunk,
                )
                _add("steps_sweep", impl, b_steps, n_st, dt_name, med)

    args.results_dir.mkdir(parents=True, exist_ok=True)
    speed_df = pd.DataFrame(rows)
    speed_df.to_csv(args.results_dir / "speed.csv", index=False)

    # Also update timing.csv for backward compatibility with existing scripts/notebooks
    batch_df = speed_df[speed_df["sweep"] == "batch_sweep"].copy()
    compat_df = batch_df.rename(
        columns={
            "implementation": "backend",
            "batch": "batch_size",
            "N": "steps",
            "options_per_second": "options_per_sec",
        }
    )
    compat_df["median_ms"] = compat_df["median_seconds"] * 1e3
    compat_df["us_per_option"] = (compat_df["median_ms"] * 1e3) / compat_df["batch_size"]
    compat_df[
        ["backend", "dtype", "batch_size", "steps", "median_ms", "us_per_option", "options_per_sec"]
    ].to_csv(args.results_dir / "timing.csv", index=False)

    if precision_rows:
        prec_df = pd.DataFrame(precision_rows)
        prec_df.to_csv(args.results_dir / "precision.csv", index=False)
        t_prec = Table(title="CUDA Precision: float32 vs float64")
        for col in prec_df.columns:
            t_prec.add_column(col, justify="right")
        for _, r in prec_df.iterrows():
            t_prec.add_row(*[f"{v:.4f}" if isinstance(v, float) else str(int(v)) for v in r])
        console.print(t_prec)

    for gpu_impl in ("torch_cuda_fp32", "torch_cuda_fp64"):
        cross = compute_crossover(batch_df, gpu_impl)
        if cross is not None:
            console.print(
                f"[bold green]Crossover ({gpu_impl} overtakes cpp_openmp @ N={n_fixed}): "
                f"B ≈ {cross:,.0f} options[/bold green]"
            )
        else:
            max_b = max(args.batches)
            console.print(
                f"[yellow]{gpu_impl} did not cross cpp_openmp within B <= {max_b:,}[/yellow]"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
