#!/usr/bin/env python
"""Benchmark peak GPU VRAM for autodiff with and without checkpointing, plus max B x N limit.

Outputs:
  - benchmarks/results/memory.csv
  - benchmarks/results/memory_vram_limit.csv
"""

from __future__ import annotations

import argparse
import gc
import math
import time
import tracemalloc
from pathlib import Path

import pandas as pd
import torch
from rich.console import Console
from rich.table import Table
from torch.utils.checkpoint import checkpoint

console = Console()
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _backward_segment(
    values: torch.Tensor,
    s_star_col: torch.Tensor,
    k_col: torch.Tensor,
    sign_col: torch.Tensor,
    log_u: torch.Tensor,
    log_d: torch.Tensor,
    disc_p: torch.Tensor,
    disc_1mp: torch.Tensor,
    j_all: torch.Tensor,
    step_start: int,
    step_end: int,
) -> torch.Tensor:
    """Run backward induction steps ``step_start`` down to ``step_end`` (inclusive)."""
    v = values
    for step in range(step_start, step_end - 1, -1):
        cont = disc_p * v[:, 1:] + disc_1mp * v[:, :-1]
        j_s = j_all[:, : step + 1]
        s_node = s_star_col * torch.exp(j_s * log_u + (float(step) - j_s) * log_d)
        ex = sign_col * (s_node - k_col)
        v = torch.maximum(ex, cont)
    return v


def run_autodiff_tree(
    batch_size: int,
    steps: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    use_checkpointing: bool,
) -> float:
    """Run forward + backward autodiff through the CRR tree; return elapsed ms."""
    s = torch.full((batch_size,), 220.0, device=device, dtype=dtype, requires_grad=True)
    k = torch.linspace(180.0, 260.0, batch_size, device=device, dtype=dtype)
    t = torch.full((batch_size,), 1.0, device=device, dtype=dtype)
    r = torch.full((batch_size,), 0.043, device=device, dtype=dtype, requires_grad=True)
    sig = torch.full((batch_size,), 0.28, device=device, dtype=dtype, requires_grad=True)
    sign = torch.ones((batch_size, 1), device=device, dtype=dtype)

    dt = t / float(steps)
    vol_step = sig * torch.sqrt(dt)
    u = torch.exp(vol_step)
    d = torch.exp(-vol_step)
    disc = torch.exp(-r * dt)
    p = (torch.exp(r * dt) - d) / (u - d)

    log_u = torch.log(u).unsqueeze(1)
    log_d = torch.log(d).unsqueeze(1)
    disc_p = (disc * p).unsqueeze(1)
    disc_1mp = (disc * (1.0 - p)).unsqueeze(1)
    s_col = s.unsqueeze(1)
    k_col = k.unsqueeze(1)
    j_all = torch.arange(steps + 1, device=device, dtype=dtype).unsqueeze(0)

    t0 = time.perf_counter()
    spot_n = s_col * torch.exp(j_all * log_u + (float(steps) - j_all) * log_d)
    vals = torch.maximum(sign * (spot_n - k_col), torch.zeros_like(spot_n))

    if not use_checkpointing:
        vals = _backward_segment(
            vals, s_col, k_col, sign, log_u, log_d, disc_p, disc_1mp, j_all, steps - 1, 0
        )
    else:
        seg_len = max(1, int(math.sqrt(steps)))
        cur = steps - 1
        while cur >= 0:
            nxt = max(0, cur - seg_len + 1)
            vals = checkpoint(
                _backward_segment,
                vals,
                s_col,
                k_col,
                sign,
                log_u,
                log_d,
                disc_p,
                disc_1mp,
                j_all,
                cur,
                nxt,
                use_reentrant=False,
            )
            cur = nxt - 1

    loss = vals[:, 0].sum()
    loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter() - t0) * 1e3


def measure_peak_memory(
    batch_size: int,
    steps: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    use_checkpointing: bool,
) -> tuple[float, float]:
    """Return ``(peak_memory_mb, elapsed_ms)`` for one forward + backward pass."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        elapsed_ms = run_autodiff_tree(
            batch_size, steps, device=device, dtype=dtype, use_checkpointing=use_checkpointing
        )
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024.0**2)
        return peak_mb, elapsed_ms

    tracemalloc.start()
    elapsed_ms = run_autodiff_tree(
        batch_size, steps, device=device, dtype=dtype, use_checkpointing=use_checkpointing
    )
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak_bytes / (1024.0**2), elapsed_ms


def find_max_batch_in_vram(
    steps: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    use_checkpointing: bool,
    start_batch: int = 1024,
    cap_batch: int = 131_072,
) -> dict[str, object]:
    """Binary search the largest batch B (at fixed N) that fits inside physical GPU VRAM."""
    total_vram_mb = torch.cuda.get_device_properties(device).total_memory / (1024.0**2)
    # Keep within physical GDDR6 VRAM (avoid WDDM system-RAM paging on Windows).
    vram_budget_mb = 0.92 * total_vram_mb

    def _try_batch(b: int) -> tuple[bool, float]:
        try:
            peak_mb, _ = measure_peak_memory(
                b, steps, device=device, dtype=dtype, use_checkpointing=use_checkpointing
            )
            return (peak_mb <= vram_budget_mb), peak_mb
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            if "out of memory" not in str(exc).lower():
                raise
            gc.collect()
            torch.cuda.empty_cache()
            return False, float("inf")

    lo = 0
    hi = start_batch
    best_peak_mb = 0.0

    # 1. Exponential bracket until OOM or physical VRAM budget reached
    while hi <= cap_batch:
        ok, peak_mb = _try_batch(hi)
        if ok:
            lo = hi
            best_peak_mb = peak_mb
            hi *= 2
        else:
            break

    # 2. Binary search within (lo, min(hi, cap_batch)] to ~3% resolution
    right = min(hi, cap_batch)
    while right - lo > max(128, lo // 32):
        mid = ((lo + right) // 2 // 64) * 64
        if mid <= lo:
            break
        ok, peak_mb = _try_batch(mid)
        if ok:
            lo = mid
            best_peak_mb = peak_mb
        else:
            right = mid

    return {
        "mode": "checkpointed" if use_checkpointing else "no_checkpoint",
        "dtype": str(dtype).replace("torch.", ""),
        "steps": steps,
        "max_batch": int(lo),
        "max_batch_x_n": int(lo * steps),
        "peak_allocated_mb": round(best_peak_mb, 2),
        "total_vram_mb": round(total_vram_mb, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark GPU peak VRAM with/without checkpointing and find max B x N."
    )
    parser.add_argument("--batches", type=int, nargs="+", default=[256, 1024, 4096])
    parser.add_argument("--steps", type=int, nargs="+", default=[100, 250, 500])
    parser.add_argument("--limit-steps", type=int, default=500)
    parser.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64 if args.dtype == "float64" else torch.float32

    if device.type == "cuda":
        run_autodiff_tree(32, 50, device=device, dtype=dtype, use_checkpointing=False)

    rows: list[dict[str, object]] = []
    for b in args.batches:
        for n in args.steps:
            mem_no, ms_no = measure_peak_memory(
                b, n, device=device, dtype=dtype, use_checkpointing=False
            )
            mem_ck, ms_ck = measure_peak_memory(
                b, n, device=device, dtype=dtype, use_checkpointing=True
            )
            reduction = mem_no / max(mem_ck, 1e-6)
            rows.append(
                {
                    "device": device.type,
                    "dtype": args.dtype,
                    "batch_size": b,
                    "steps": n,
                    "peak_mb_no_ckpt": round(mem_no, 2),
                    "peak_mb_ckpt": round(mem_ck, 2),
                    "memory_reduction_x": round(reduction, 2),
                    "ms_no_ckpt": round(ms_no, 2),
                    "ms_ckpt": round(ms_ck, 2),
                    "time_overhead_x": round(ms_ck / max(ms_no, 1e-6), 2),
                }
            )

    df = pd.DataFrame(rows)
    out_path = args.results_dir / "memory.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    table = Table(
        title=f"Autodiff Peak Memory ({device.type}, {args.dtype}): Standard vs Checkpointed"
    )
    table.add_column("Batch", justify="right")
    table.add_column("Steps", justify="right")
    table.add_column("No Ckpt (MB)", justify="right")
    table.add_column("Ckpt (MB)", justify="right")
    table.add_column("Mem Saved", justify="right", style="green")
    table.add_column("Time No Ckpt (ms)", justify="right")
    table.add_column("Time Ckpt (ms)", justify="right")
    for _, row in df.iterrows():
        table.add_row(
            str(int(row["batch_size"])),
            str(int(row["steps"])),
            f"{row['peak_mb_no_ckpt']:.2f}",
            f"{row['peak_mb_ckpt']:.2f}",
            f"{row['memory_reduction_x']:.2f}x",
            f"{row['ms_no_ckpt']:.1f}",
            f"{row['ms_ckpt']:.1f}",
        )
    console.print(table)

    if device.type == "cuda":
        limit_rows = [
            find_max_batch_in_vram(
                args.limit_steps, device=device, dtype=dtype, use_checkpointing=False
            ),
            find_max_batch_in_vram(
                args.limit_steps, device=device, dtype=dtype, use_checkpointing=True
            ),
        ]
        lim_df = pd.DataFrame(limit_rows)
        lim_df.to_csv(args.results_dir / "memory_vram_limit.csv", index=False)

        t_lim = Table(
            title=f"Largest Autodiff Batch x N Fitting in GPU VRAM (N={args.limit_steps})"
        )
        for col in lim_df.columns:
            t_lim.add_column(col, justify="right")
        for _, row in lim_df.iterrows():
            t_lim.add_row(*[f"{v:,}" if isinstance(v, int) else str(v) for v in row])
        console.print(t_lim)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
