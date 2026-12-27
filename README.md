# LNG Option Lattice Engine

[![CI](https://github.com/bradl/LNG-Option-Lattice-Engine/actions/workflows/ci.yml/badge.svg)](https://github.com/bradl/LNG-Option-Lattice-Engine/actions/workflows/ci.yml)

**A GPU-accelerated, differentiable C++/CUDA/PyTorch binomial lattice engine that measures how discrete dividends drive early exercise in Cheniere Energy (`LNG`) options, and whether the options market prices Cheniere like a US gas producer (`NG=F` / `UNG`) or a US–Europe LNG export spread business (`TTF=F − 1.15 × NG=F`).**

---

## Headline Results

1. **Cheniere calls carry an early-exercise premium of up to `+28.8¢` (`0.3%` ITM; `> 1%` OTM) on the expiry immediately following an ex-dividend date** (`2027-02-19`, 10 days after the `2027-02-09` ex-date; critical boundary $S^* = \$303.93$ for $K = \$283$), which European models miss.
2. **Treating Cheniere's quarterly dividend (`\$0.625`) as a continuous yield misprices near-term calls by up to `4.98¢` (`0.098` vol pts; `27.9¢` on 2029 LEAPS) — only `0.03×–0.07×` the typical `\$0.90–\$3.70` quoted bid–ask spread**, meaning it matters for institutional Greeks and LEAPS rather than retail arbitrage.
3. **Cheniere's volatility tracks European TTF and the US–Europe export spread far more closely than US Henry Hub**: rolling 1-year beta **`+0.161`** (`R² = 14.73%` for TTF and `14.23%` for spread changes vs `0.22%` for Henry Hub), with `LNG` 30-day ATM IV (`24.8%`) at **`0.85×`** 20-day realised volatility (`29.1%`).
4. **Hand-written C++ adjoint (AAD) Greeks cost `3.47×` one pricing on 10,000 options (`215.1 ms` vs `62.1 ms`); central finite differences cost `10.23×` (`635.2 ms`)**, with `< 1e-10` agreement against PyTorch autodiff across CPU and CUDA.
5. **Multithreaded C++ (`12T`, `-O3 -march=native`) beats NumPy by `166×–189×` at $N = 500$**; PyTorch CUDA (`fp32`) overtakes single-threaded C++ above **`B ≈ 1,814`** options (`3.68×` faster at `B = 100,000`) and runs **`2.37×`** faster than CUDA `fp64` with max error **`1.29¢`** (`0.18¢` mean), while L1-cached 12-thread C++ leads eager PyTorch GPU by `1.9×` up to `B = 100,000` (and $\sqrt{N}$ checkpointing lifts 12 GB GPU autodiff capacity **`10.84×`** from `5,760` to `62,464` options at $N = 500$).

---

## Cheniere Early Exercise & Volatility Tracking

![Cheniere Early-Exercise Premium by Strike](figures/lng_exercise_premium.png)

![Cheniere Call Exercise Boundary Before Ex-Date](figures/lng_exercise_boundary.png)

![Cheniere Implied vs Realised Gas Volatilities and Rolling R2](figures/vol_tracking.png)

---

## Engineering Benchmarks & Hardware

![Throughput Scaling Across All 7 Backends](figures/speed_batch.png)

| Component | Specification ([HARDWARE.md](HARDWARE.md)) |
|---|---|
| **GPU** | NVIDIA GeForce RTX 3060 (Ampere `sm_86`, 12 GB GDDR6, 28 SMs) |
| **CPU** | Intel Core i5-10400F @ 2.90 GHz (6 cores / 12 threads, 32 GB RAM) |
| **Toolchain** | GCC `16.2.0` (`-O3 -march=native`, OpenMP), CMake `4.4.4`, Ninja `1.13.2`, PyTorch `2.11.0+cu128` |

---

## Quick Start

```bash
# 1. Create the reproducible Conda environment (or use your local Python >= 3.11)
conda env create -f environment.yml
conda activate lng-lattice

# 2. Build and install the C++20/OpenMP pybind11 extension + Python package
pip install -e .

# 3. Run C++ CTest and Python/CUDA pytest suites together
make test

# 4. Run the full chain pipeline (auto-falls back to committed data/sample/ on a fresh clone)
python -m pricer.run --ticker LNG --device auto --calibrate

# 5. Regenerate all 12+ publication figures from saved results and sample data
make figures
```

---

## Repository Layout

```text
LNG-Option-Lattice-Engine/
├── cpp/                 # C++20/OpenMP library, bit-packed AAD, optional CUDA kernel, pybind11 _lattice, tests, bench
├── python/pricer/       # PyTorch CPU/CUDA tree, collectors, chain hygiene, IV solver, SVI surface, calibration, CLI
├── tests/               # 10-file pytest suite (10k cross-engine parity, 1e-10 Greeks, IV, data, gas, calibration)
├── benchmarks/          # Speed (7 backends), GPU VRAM checkpointing, convergence + saved CSV results
├── scripts/             # check_env.py, snapshot.py, fetch_history.py, make_figures.py
├── config/              # tickers.yaml and model.yaml
├── data/                # gitignored daily snapshots/ & history/ + committed reproducible data/sample/
├── notebooks/           # 01_validation .. 05_calibration analysis notebooks
├── figures/             # Generated 300 DPI PNG + PDF charts
├── docs/                # METHODS.md and RESULTS.md
└── .github/workflows/   # CI workflow (Ubuntu, Python 3.11, CPU PyTorch, CMake cache, CTest, pytest)
```

---

## Documentation

- **[docs/METHODS.md](docs/METHODS.md)** — CRR and odd-step Leisen–Reimer lattices, escrowed dividend model & known bias, smooth-max LogSumExp, hand-written bit-packed C++ AAD derivation, safeguarded Newton–bisection IV solver, raw SVI with butterfly/calendar penalties, and gas spread construction.
- **[docs/RESULTS.md](docs/RESULTS.md)** — Complete Day 3–6 tables and figures (Greeks accuracy/cost, 7-backend speed & `-O2` vs `-O3 -march=native`, `fp32` precision, 12 GB VRAM checkpointing, 15%/35%/75% American-put convergence, 100% IV convergence & `^SPX` `0.00056` vol-pt check, Results 1–4, and `SPY`/`^SPX` validation).

---

## Limitations

- **Short snapshot window**: Live option snapshots cover a single week rather than a multi-year time series of option chains; long-horizon conclusions rely on 10 years of daily underlying and futures history (`2016–2026`).
- **Constant rate & projected dividends**: Risk-free rate $r$ from the 13-week T-bill (`^IRX`, fallback FRED `DGS3MO`) is held constant per expiry; only Cheniere's next dividend is officially declared, while subsequent quarterly dividends are projected at the latest declared cash amount (`\$0.625`).
- **Escrowed dividend model bias**: Volatility $\sigma$ is applied to spot net of discounted dividends ($S^* = S - \mathrm{PV}(D)$) rather than total spot $S$, introducing a small downward effective-volatility bias (`< 1%` relative at Cheniere's `~0.8%` yield).
- **US-listed equity/ETF options only (no daily Asian JKM)**: True LNG cargo options (ICE/CME JKM or TTF) are paid; gas exposure enters through Cheniere equity (`LNG`) and the US gas ETF (`UNG`), with free monthly FRED IMF benchmarks (`PNGASJPUSDM` vs `PNGASEUUSDM`) bounding the missing daily Asian basis (`r = 0.977`, monthly return `R² = 71.6%`).
- **Free Yahoo Finance quote & futures caveats**: Option quotes can be stale outside US hours (mitigated by ~20:45 UK capture + tiered hygiene filters), and continuous front-month futures (`NG=F`, `TTF=F`) jump on roll dates (mitigated by first-of-month `> 4σ` + calendar/overnight-gap de-rolling and Rogers–Satchell/Bipower estimators).
- **Hardware-specific timings**: All CPU, OpenMP, and CUDA throughput and VRAM numbers are measured on the specific desktop hardware recorded in [HARDWARE.md](HARDWARE.md). Native `.cu` compilation requires the NVIDIA CUDA Toolkit (`nvcc`), which is optional and disabled by default (`LATTICE_CUDA=OFF`).

## Sources & License

- [Cheniere Energy Quarterly Dividend Declaration (Form 8-K Exhibit 99.1, July 2026)](https://www.sec.gov/Archives/edgar/data/0000003570/000000357026000025/cei2026ex991dividendjuly.htm)
- [Dutch TTF Natural Gas Futures (`TTF=F`), Yahoo Finance](https://finance.yahoo.com/quote/TTF%3DF) (overlap starting `2017-10-23`, quoted in `EUR/MWh`)

Licensed under the MIT License — see [LICENSE](LICENSE).
