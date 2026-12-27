"""Discrete dividend schedule projection and C++/PyTorch batch conversion helpers."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import numpy as np
import pandas as pd
import torch

from pricer.collectors.dividends import (
    DividendCollector,
    dividends_between,
    normalize_dividend_history,
    project_quarterly_dividends,
)


def dividends_to_csr(
    per_option_dividends: Sequence[Sequence[tuple[float, float]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack per-option ``[(t_ex, amount), ...]`` lists into C++ CSR arrays.

    Returns:
        ``(div_offsets[int32], div_times[float64], div_amounts[float64])``
    """
    offsets: list[int] = [0]
    times: list[float] = []
    amounts: list[float] = []
    for sched in per_option_dividends:
        for t_ex, amt in sched:
            times.append(float(t_ex))
            amounts.append(float(amt))
        offsets.append(len(times))
    return (
        np.asarray(offsets, dtype=np.int32),
        np.asarray(times, dtype=np.float64),
        np.asarray(amounts, dtype=np.float64),
    )


def dividends_to_padded_tensors(
    per_option_dividends: Sequence[Sequence[tuple[float, float]]],
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Pack ragged per-option dividend schedules into zero-padded ``(B, M)`` PyTorch tensors."""
    batch_size = len(per_option_dividends)
    max_divs = max((len(s) for s in per_option_dividends), default=0)
    if batch_size == 0 or max_divs == 0:
        return None, None

    t_arr = np.zeros((batch_size, max_divs), dtype=np.float64)
    a_arr = np.zeros((batch_size, max_divs), dtype=np.float64)
    for i, sched in enumerate(per_option_dividends):
        for j, (t_ex, amt) in enumerate(sched):
            t_arr[i, j] = float(t_ex)
            a_arr[i, j] = float(amt)

    return (
        torch.as_tensor(t_arr, device=device, dtype=dtype),
        torch.as_tensor(a_arr, device=device, dtype=dtype),
    )


def chain_dividend_schedules(
    schedule_df: pd.DataFrame | None,
    valuation_date: date,
    expiries: Sequence[date | str],
) -> list[list[tuple[float, float]]]:
    """Build per-contract ``(t_ex_years, amount)`` lists for every contract expiry in a chain."""
    if schedule_df is None or schedule_df.empty:
        return [[] for _ in expiries]

    cache: dict[str, list[tuple[float, float]]] = {}
    out: list[list[tuple[float, float]]] = []
    for exp in expiries:
        key = exp.isoformat() if isinstance(exp, date) else str(exp)
        if key not in cache:
            exp_date = exp if isinstance(exp, date) else date.fromisoformat(key)
            cache[key] = dividends_between(schedule_df, valuation_date, exp_date)
        out.append(cache[key])
    return out


__all__ = [
    "DividendCollector",
    "chain_dividend_schedules",
    "dividends_between",
    "dividends_to_csr",
    "dividends_to_padded_tensors",
    "normalize_dividend_history",
    "project_quarterly_dividends",
]
