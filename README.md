# LNG Option Lattice Engine

> **Pitch:** A GPU-accelerated, differentiable C++/CUDA/PyTorch binomial lattice engine that measures how discrete dividends drive early exercise in Cheniere Energy (`LNG`) options, and whether the options market prices Cheniere like a US gas producer (`NG=F` / `UNG`) or a US–Europe LNG export spread business (`TTF=F − 1.15 × NG=F`).

`SPY` (American) and `^SPX` (European) act as the real-market validation pair alongside exact Black–Scholes checks.

## Headline Results

Full derivations and complete empirical tables live in [docs/METHODS.md](docs/METHODS.md) and [docs/RESULTS.md](docs/RESULTS.md).

| Finding | Measurement |
|---|---|
| **Cross-engine parity (10,000 options)** | C++ OpenMP, PyTorch CPU, and PyTorch CUDA (RTX 3060) agree to `< 1e-10` |
| **Leisen–Reimer vs CRR accuracy ($N = 201, \sigma = 30\%$)** | `0.000032` vs `0.025441` (**`795×`** more accurate than CRR) |
| **Peak CPU throughput ($N = 200$ American discrete-div)** | **`172,812 opts/sec`** (`5.79 µs/opt`, **`612×`** faster than pure Python, **`131×`** faster than NumPy) |
| **Hand-written C++ AAD vs Central FD (`B = 4,096`)** | `74.2 ms` vs `248.5 ms` (**`3.35×` speedup** for exact Δ, ν, ρ, and ∂V/∂D) |
| **RTX 3060 GPU VRAM with $\sqrt{N}$ checkpointing (`B = 4,096, N = 400`)** | `5,074 MB` → **`541 MB`** (**`9.38×`** VRAM saved at `1.36×` time overhead) |
| **Cheniere (`LNG`) return exposure (`2022–2026`, $n = 1,249$)** | Henry Hub $R^2 = 2.8\%$, Dutch TTF **$R^2 = 5.4\%$**, Brent oil-indexed LNG **$R^2 = 13.0\%$** (joint $R^2 = 16.6\%$) |
| **Asian LNG (JKM) omission bound (FRED IMF `2022–2026`)** | Asia–Europe level $r = 0.977$, monthly return $R^2 = 71.6\%$, median basis `+$0.48/MMBtu` |

### Key Figures

![CRR vs Leisen-Reimer Convergence](figures/convergence_crr_vs_lr.png)

![Backend Throughput and Greeks Scaling](figures/backend_throughput_scaling.png)

![Cheniere Early Exercise and Discrete-vs-Continuous Error](figures/cheniere_early_exercise_boundary.png)

![US Henry Hub, European TTF, Export Spread and Cheniere Betas](figures/gas_spread_and_volatility.png)

## Repository Layout

```text
LNG-Option-Lattice-Engine/
├── cpp/                 # C++20/OpenMP/CUDA lattice library, AAD, pybind11 _lattice, tests, bench
├── python/pricer/       # PyTorch GPU/CPU engine, collectors, IV, SVI surface, calibration, CLI
├── tests/               # 10-file pytest suite (cross-engine 10k, Greeks, data, gas, calibration)
├── benchmarks/          # Python/C++/CUDA timing, GPU VRAM checkpointing, convergence + CSVs
├── scripts/             # check_env.py, snapshot.py, fetch_history.py (10y), make_figures.py
├── config/              # tickers.yaml and model.yaml
├── data/                # snapshots/ & history/ (gitignored) + committed reproducible data/sample/
├── notebooks/           # 01_validation .. 05_calibration analysis notebooks
├── figures/             # Generated 300 DPI PNG + PDF charts
├── docs/                # METHODS.md and RESULTS.md
└── .github/workflows/   # CI workflow (C++ build, CTest, ruff, pytest)
```

## Quick Start

```bash
# 1. Install Python package (or create Conda env via environment.yml)
pip install -e ".[dev]" --no-build-isolation --no-deps

# 2. Build C++20/OpenMP library, tests, benchmarks, and pybind11 _lattice module
cmake -S . -B build -G Ninja -DLATTICE_OPENMP=ON -DLATTICE_TESTS=ON -DLATTICE_BENCHMARKS=ON -DLATTICE_PYTHON_BINDINGS=ON
cmake --build build --parallel

# 3. Verify environment, C++ CTest, and full Python/CUDA pytest suite
python scripts/check_env.py
ctest --test-dir build --output-on-failure
pytest -v

# 4. Capture evening snapshot (~20:45 UK), fetch 10y history, run pricer CLI, regenerate figures
python scripts/snapshot.py --quote-filter arbitrage_clean
python scripts/fetch_history.py
python -m pricer.run --ticker LNG --device cuda --calibrate
python scripts/make_figures.py
```

## Limitations & Data Caveats

- **No free daily Asian LNG (JKM) series**: JKM futures on ICE/CME are paid and omitted from daily spread modeling; residual bias is bounded via keyless FRED IMF monthly benchmarks (`PNGASJPUSDM` vs `PNGASEUUSDM`) and daily Brent crude (`BZ=F`).
- **Continuous futures roll jumps (`NG=F`, `TTF=F`)**: Mitigated in `pricer.gas` via deterministic exchange expiry windows + overnight-gap de-rolling, roll-invariant Rogers–Satchell (1991) range vol, and Bipower Variation (Barndorff-Nielsen & Shephard, 2004).
- **Stale Yahoo Finance option quotes outside US hours**: Snapshots target US close (~20:45 UK) and apply spot-drift bracketing, Merton bounds, monotonicity, put–call parity box validation, and independent Black-76 IV inversion.
- **Export spread simplification**: $\mathrm{Spread}_t = \mathrm{TTF}_{\$/\mathrm{MMBtu},t} - 1.15 \times \mathrm{HH}_t$ ignores shipping, regasification, and Cheniere's fixed liquefaction fee.
- **Projected dividends**: Only Cheniere's next dividend is officially declared; future quarterly ex-dates are projected at the latest declared cash amount (`$0.625` as of Nov 2026).

## Development Log

- **Day 1 — C++ core pricer with discrete dividends**: Implemented Merton Black–Scholes (`black_scholes.hpp/.cpp`), escrowed discrete dividends with per-step remaining PV precomputation (`dividends.hpp/.cpp`), and single-buffer backward induction for CRR and odd-step Leisen–Reimer trees (`tree.hpp/.cpp`) with explicit $p \in (0, 1)$ stability guards. Verified 1-cent accuracy at $N = 1{,}000$ (CRR) and $N = 101$ (Leisen–Reimer), exact discrete-dividend European parity, ex-date-only American call early exercise, and negative carry down to $q = -20\%$ across Release and Debug builds.
- **Day 2 — Batching, OpenMP, zero-copy pybind11 bindings & PyTorch GPU engine**: Added SoA `BatchInput`/`BatchView` with CSR dividends, OpenMP `#pragma omp for schedule(dynamic, 32)` with per-thread `TreeScratch` reuse, zero-copy NumPy `pybind11` bindings with GIL release and `set_num_threads`, and batched `(B, N+1)` PyTorch CPU/CUDA engine. Verified bit-identical thread-count invariance and `< 1e-10` float64 cross-engine agreement across C++, PyTorch CPU, and PyTorch CUDA on 10,000 random options with 0–8 discrete dividends each.
- **Day 3 — Adjoint (AAD) & PyTorch autodiff Greeks, smooth-max gamma & dividend sensitivity**: Packed C++ AAD exercise flags into a 1-bit-per-node bitset (~62 KB at $N = 1{,}000$), added `adjoint_gamma`, fixed ATM Peizer–Pratt cancellation via `-expm1`, added second-order `create_graph=True` autograd gamma with smooth-max temperature $\tau$, and verified `< 1e-10` agreement between PyTorch autodiff and C++ AAD (`< 1e-6` vs FD). On 10,000 options ($N = 200$), C++ AAD runs in `215.1 ms` (`3.47×` single pricing) vs `635.2 ms` (`10.23×`) for central FD.
- **Day 4 — Benchmarks (speed, crossover, precision, VRAM checkpointing & convergence)**: Measured all 7 backends across $B \in [1, 100{,}000]$ at $N = 500$ and $N \in [100, 2{,}000]$ at $B = 10{,}000$ (`3` warm-up, median of `10` runs), C++ `-O2` vs `-O3 -march=native` (`+32.3%` OpenMP gain), CUDA `fp32` vs `fp64` (`2.37×` speed-up, max error `1.29¢`), RTX 3060 12 GB VRAM autodiff capacity (`5,760` → `62,464` options at $N = 500$, `10.84×` via $\sqrt{N}$ checkpointing), and American-put convergence at `15%/35%/75%` vol vs Leisen–Reimer $N = 10{,}001$.
- **Day 5 — Data layer, parity forwards, GPU/C++ implied vol & gas market**: Added logged multi-stage chain cleaning (`clean_option_chain_with_log`), parity OLS regression + discrete-dividend forward sanity check (`LNG` matches `(S - PV(D)) e^{rT}` within `+1.9 bps`), GPU Newton+bisection IV (`>99%` convergence across `LNG`, `UNG`, `SPY`, `^SPX`, exact `^SPX` BS match), first-of-month `> 4σ` roll filtering, 20d/60d realised vols, and 1-year rolling Cheniere gas betas.

## Hardware & License

See [HARDWARE.md](HARDWARE.md) for benchmark hardware specifications and [LICENSE](LICENSE) (MIT).
