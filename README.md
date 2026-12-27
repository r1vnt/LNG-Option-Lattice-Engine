# LNG Option Lattice Engine

[![CI](https://github.com/r1vnt/LNG-Option-Lattice-Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/r1vnt/LNG-Option-Lattice-Engine/actions/workflows/ci.yml)

**A differentiable C++/OpenMP and PyTorch (GPU/CPU) binomial lattice engine that measures how discrete dividends drive early exercise in Cheniere Energy (`LNG`) options, and tests whether Cheniere behaves like a US domestic gas producer (`NG=F` / `UNG`) or a US–Europe LNG export spread business (`TTF=F − 1.15 × NG=F`).**

> **Interactive Explorer:** Open [docs/demo.html](docs/demo.html) in any browser to inspect calibrated SVI smiles, slide Cheniere's quarterly dividend and strike, and see live early-exercise premia (`$/contract`) and critical exercise boundaries.

---

## Headline Results

1. **Early exercise:** If you hold a deep in-the-money Cheniere call expiring in February (`2027-02-19`), exercising the day before the `9 February` dividend (`$0.625`) is worth **`$18–$29` more per contract** (100 shares) than holding on. Standard Black–Scholes misses this completely; the escrowed-dividend tree captures it.
2. **Dividend shortcut:** Treating Cheniere's quarterly dividend as a smooth yield instead of a lump cash payment changes near-term call prices by at most **`$5` per contract** (`5¢/share`), well inside the **`$90+` per contract** bid–ask spread. It only becomes material on long-dated LEAPS (`$28` per contract on `2029` calls).
3. **Gas exposure (equity returns, controlling for `SPY`):** Cheniere's stock moves with European gas, not US gas. On non-overlapping weekly (`5`-day) returns (`2022–2026`) that align European and New York closes, Dutch TTF adds **`+14.8%` explanatory power (`R²`) above `SPY`** (`t = 6.79`), versus **`+4.7%`** for US Henry Hub (`t = 3.61`).
4. **Greeks:** Hand-written C++ reverse-mode adjoint (AAD) produces every first-order sensitivity (`delta`, `vega`, `rho`, and `∂V/∂D`) for **`3.5×` the cost of one pricing** (`215 ms` vs `62 ms` on 10,000 options); finite differences cost **`10.2×`** (`635 ms`), and AAD matches PyTorch autodiff to `< 1e-10`.
5. **Speed:** Surprise — on a 6-core desktop, plain 12-thread C++ (`37,873 opts/s`) beat eager PyTorch on an RTX 3060 (`19,879 opts/s` in `fp32`) at every batch size up to `100,000` options (`N = 500`). Each CPU thread keeps its entire 501-node tree in its `32 KB` L1 cache, whereas eager PyTorch makes `500` round trips to GPU global memory.

---

## Cheniere Early Exercise & Gas Exposure

![Exercising Early Pays Only for February Options](figures/lng_exercise_premium.png)

![Exercise Before Feb 9 Whenever Stock Sits Above S*](figures/lng_exercise_boundary.png)

![Cheniere Moves With European Gas, Not US Gas](figures/vol_tracking.png)

---

## Engineering Benchmarks & Hardware

![Plain 12-Thread C++ Beats Eager PyTorch GPU Up to 100,000 Options](figures/speed_batch.png)

| Component | Specification ([HARDWARE.md](HARDWARE.md)) |
|---|---|
| **GPU** | NVIDIA GeForce RTX 3060 (Ampere `sm_86`, 12 GB GDDR6, 28 SMs) |
| **CPU** | Intel Core i5-10400F @ 2.90 GHz (6 cores / 12 threads, 32 GB RAM) |
| **Toolchain** | GCC `16.2.0` (`-O3 -march=native`, OpenMP), CMake `4.4.4`, Ninja `1.13.2`, PyTorch `2.11.0+cu128` |

*(Note: `cpp/cuda/tree_kernel.cu` contains an uncompiled prototype CUDA kernel for future benchmarking once `nvcc` is installed; all GPU measurements in this repository come from PyTorch on CUDA.)*

---

## Quick Start

```bash
# 1. Create the reproducible Conda environment (or use local Python >= 3.11)
conda env create -f environment.yml
conda activate lng-lattice

# 2. Build and install the C++20/OpenMP pybind11 extension + Python package
pip install -e .

# 3. Run C++ CTest and Python/CUDA pytest suites together
make test

# 4. Run the full chain pipeline (auto-falls back to committed data/sample/ on a fresh clone)
python -m pricer.run --ticker LNG --device auto --calibrate

# 5. Regenerate all publication figures from saved results and sample data
make figures

# 6. Track 'missed early exercise' open interest across Cheniere's ex-dividend date
python scripts/track_exdiv_oi.py --ticker LNG --ex-date 2027-02-09 --dividend 0.625 --before 2027-02-08 --after 2027-02-09
```

---

## Repository Layout

```text
LNG-Option-Lattice-Engine/
├── cpp/                 # C++20/OpenMP library, bit-packed AAD, uncompiled CUDA kernel prototype, pybind11 _lattice, tests, bench
├── python/pricer/       # PyTorch CPU/CUDA tree, collectors, chain hygiene, IV solver, SVI, hedging backtest, ex-div OI tracker, CLI
├── tests/               # 11-file pytest suite (10k cross-engine parity, 1e-10 Greeks, IV, gas/SPY regressions, hedging, calibration)
├── benchmarks/          # Speed (7 backends), GPU VRAM checkpointing, convergence + saved CSV results
├── scripts/             # check_env.py, snapshot.py, fetch_history.py, make_figures.py, track_exdiv_oi.py
├── config/              # tickers.yaml and model.yaml
├── data/                # gitignored daily snapshots/ & history/ + committed reproducible data/sample/
├── notebooks/           # 01_validation .. 05_calibration analysis notebooks
├── figures/             # Generated 300 DPI PNG + PDF charts
├── docs/                # METHODS.md, RESULTS.md, and interactive demo.html
└── .github/workflows/   # CI workflow (Ubuntu, Python 3.11, CPU PyTorch, CMake cache, CTest, pytest)
```

---

## Documentation

- **[docs/METHODS.md](docs/METHODS.md)** — CRR and odd-step Leisen–Reimer lattices (`-expm1` ATM fix), escrowed dividend model & known bias, smooth-max LogSumExp, bit-packed C++ AAD derivation, safeguarded Newton–bisection IV solver, raw SVI with arbitrage penalties, and gas spread construction.
- **[docs/RESULTS.md](docs/RESULTS.md)** — All 6 empirical and engineering tables + 14 figures, including SPY-controlled multi-day gas regressions, fixed GPU vs Nelder–Mead calibration benchmarks, ex-dividend delta-hedging backtest (`Tree AAD` vs `Black–Scholes`), and honest commentary on every trade-off.
- **[docs/demo.html](docs/demo.html)** — Standalone browser explorer for calibrated smiles and live early-exercise boundaries.

---

## Limitations

- **Single holiday snapshot for options:** Live option calibrations currently rest on one thin holiday snapshot captured `2026-12-26` (underlying quotes from the Christmas Eve half-day session; `27` liquid `LNG` contracts after strict cleaning). Re-running across normal January trading sessions is required before leaning heavily on the options-surface estimates; multi-year return regressions (`2017–2026`) carry the statistical weight for gas exposure.
- **Constant rate & projected dividends:** Risk-free rate `r` from the 13-week T-bill (`^IRX`, fallback FRED `DGS3MO`) is held constant per expiry; future quarterly Cheniere dividends beyond the latest declaration (`$0.625`) are projected (with `±10%` sensitivity reported in [docs/RESULTS.md](docs/RESULTS.md)).
- **Escrowed dividend model bias:** Volatility is applied to spot net of discounted dividends (`S* = S − PV(D)`) rather than total spot `S`, creating a small downward effective-volatility bias (`< 1%` relative at Cheniere's `~0.8%` yield).
- **US-listed equity/ETF options only (no daily Asian JKM):** True LNG cargo options (ICE/CME JKM or TTF) are paid; gas exposure enters through Cheniere equity (`LNG`) and `UNG`, with free monthly FRED IMF benchmarks bounding the missing daily Asian basis (`r = 0.977`).
- **Free Yahoo Finance caveats:** Quotes can be stale outside US hours (mitigated by ~20:45 UK capture + tiered hygiene filters), and continuous front-month futures (`NG=F`, `TTF=F`) jump on roll dates (mitigated by first-of-month `> 4σ` + calendar/overnight-gap de-rolling).
- **Hardware-specific timings & untested `.cu` kernel:** All CPU, OpenMP, and PyTorch GPU timings reflect [HARDWARE.md](HARDWARE.md). The custom CUDA kernel in [cpp/cuda/tree_kernel.cu](cpp/cuda/tree_kernel.cu) is an uncompiled prototype because `nvcc` is not installed locally (`LATTICE_CUDA=OFF`).

## Sources & License

- [Cheniere Energy Q3 2026 Earnings & Dividend Declaration (Form 8-K Exhibit 99.1, October 2026)](https://www.sec.gov/Archives/edgar/data/0000003570/000000357026000040/cei20263rdqtrerex991.htm) — `$0.625` quarterly cash dividend (raised `>12%` from `$0.555`, payable November 17, 2026).
- [Dutch TTF Natural Gas Futures (`TTF=F`), Yahoo Finance](https://finance.yahoo.com/quote/TTF%3DF) — overlap starting `2017-10-23`, quoted in `EUR/MWh`.

Licensed under the MIT License — see [LICENSE](LICENSE).
