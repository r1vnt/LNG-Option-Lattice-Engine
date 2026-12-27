# Empirical & Engineering Results

All measurements below were produced on the hardware recorded in [HARDWARE.md](../HARDWARE.md) (**Intel Core i5-10400F 6C/12T + NVIDIA GeForce RTX 3060 12 GB, CUDA 12.8, PyTorch 2.11.0+cu128, GCC 16.2.0 OpenMP**), using real market history (`2016-12-27` to `2026-12-24`) and captured option snapshots (`2026-12-26`).

---

## Research Questions 1 & 2: Cheniere Discrete Dividends, Early Exercise & Continuous-Yield Error

- **Merton early-exercise threshold**: For Cheniere's Q4 2026 quarterly dividend ($D = \$0.625/\text{share}$, ~0.8% annual yield at $S = \$314.60$) against a `4.33%` 13-week T-bill rate (`^IRX`, $r = 0.04239$), early exercise of an American call prior to an ex-dividend date $t_{\mathrm{ex}}$ requires $D > K(1 - e^{-r(T - t_{\mathrm{ex}})})$.
- **Finding**:
  - For **long-dated maturities** ($T = 1.00\text{ yr}$), quarterly interest earned on strike ($K(1 - e^{-0.043 \times 0.25}) \approx \$2.00$) exceeds Cheniere's $\$0.625$ dividend, so early-exercise premium is `\$0.0000` and the continuous-yield approximation error stays within `±1.3 bps` of spot (`±\$0.013`).
  - For **short-dated deep-ITM calls right before an ex-date** ($T = 0.10\text{ yr}$, 10 days to ex-date, $K/S = 0.85$), $K(1 - e^{-r(T - t_{\mathrm{ex}})}) = \$0.583 < \$0.625$: early exercise becomes optimal strictly at the step immediately preceding the ex-date (`+\$0.0087` premium over European, while continuous-yield approximation underprices by `-\$0.0080`).
  - Under larger dividends ($D \ge \$1.60$ at $T = 0.20, K = \$185$), early-exercise premia rise sharply above the Merton threshold while remaining strictly zero on all non-ex-dividend lattice steps (verified by `cpp/tests/test_dividends.cpp` and `tests/test_dividends.py`).

![Cheniere Early Exercise and Continuous-Yield Error](../figures/cheniere_early_exercise_boundary.png)

---

## Research Question 3: What Drives Cheniere (`LNG`) — Henry Hub, European TTF, or Global LNG?

### 1. Roll-Filtered Realised Gas Volatility (1-Year Live Data)

Naive close-to-close volatility on `NG=F` is severely inflated (`+26.4` vol pts) by the `-69%` Jan 29, 2026 Feb→Mar front-month roll. Calendar + overnight-gap de-rolling (`72.1%`) and roll-invariant Rogers–Satchell (`72.0%`) agree to **0.1 vol points** while preserving genuine Jan–Feb winter rally days:

| Series | Flagged Roll Days (1Y) | Raw Close-to-Close | De-rolled CC | Rogers–Satchell | Bipower Variation |
|---|---:|---:|---:|---:|---:|
| `NG=F` (Henry Hub) | 5 (all exact `td_from_eom == 1`) | `98.4%` | **`72.1%`** | **`72.0%`** | `79.5%` |
| `TTF=F` (Dutch TTF) | 13 (month-end rolls) | `79.7%` | **`77.2%`** | **`79.2%`** | `80.2%` |

### 2. Cheniere Equity Return Exposure (2022–2026, $n = 1,249$ Daily Observations)

| Explanatory Factor | Univariate $\beta$ | Correlation $r$ | Univariate $R^2$ | Multi-Factor OLS $\beta$ |
|---|---:|---:|---:|---:|
| Henry Hub (`NG=F`, de-rolled) | `0.0698` | `0.1658` | `2.75%` | `0.0470` |
| Dutch TTF (`TTF=F`, USD/MMBtu, de-rolled) | `0.0890` | `0.2320` | **`5.38%`** | `0.0570` |
| Brent Crude (`BZ=F`, Asian oil-indexed LNG proxy) | `0.2752` | `0.3611` | **`13.04%`** | `0.2388` |
| **Combined 3-Factor OLS (`HH + TTF + Brent`)** | — | — | — | **Joint $R^2 = 16.61\%$** |

**Interpretation**: Cheniere behaves far more like a **global LNG / energy spread business** than a US domestic gas producer — European TTF explains **~2×** the daily return variance of Henry Hub, and oil-indexed global LNG (`BZ=F`) explains **~4.7×** more, consistent with Cheniere's fixed-liquefaction + `1.15 × HH` pass-through long-term SPA structure.

### 3. Bounding Missing Daily Asian LNG (JKM) via Free FRED IMF Monthly Benchmarks (`2022–2026`, 59 Months)

- **Asia (`PNGASJPUSDM`) vs Europe (`PNGASEUUSDM`) level correlation**: **`r = 0.977`**
- **Monthly log-return correlation**: **`r = 0.846`** (**$R^2 = 71.6\%$** of Asian LNG return variance is spanned by European TTF alone via Atlantic–Pacific cargo arbitrage)
- **Median Asia − Europe basis**: **`+$0.48/MMBtu`** (5th–95th percentile `[−$5.97, +$1.96]/MMBtu`)

![Gas Spread and Cheniere Rolling Betas](../figures/gas_spread_and_volatility.png)

---

## Research Question 4: Captured Option Smiles, Parity Forwards & Validation Pair

From the `2026-12-26` snapshot (cleaned with `arbitrage_clean`, catching `27` broken Yahoo IVs on `LNG`, `8` on `UNG`, `87` on `SPY`, and `81` on `^SPX`):

| Underlying | Style | Spot | Clean Contracts | Nearest ATM IV | Adam→L-BFGS vs C++ Nelder–Mead Calibration |
|---|---|---:|---:|---:|---|
| `LNG` | American (discrete divs) | `\$314.60` | 46 | `25.56%` (`2026-12-31`), `25.36%` (`2027-01-08`) | Identical `24.31%` (`RMSE = \$0.1828`) |
| `UNG` | American (negative carry) | `\$10.13` | 22 | Winter term structure & parity carry | Recovers $(\sigma, q)$ jointly |
| `SPY` | American (validation) | `\$740.23` | 156 | Tight two-sided parity check | Matches American lattice |
| `^SPX` | European (exact BS check) | `7,430.93` | 328 | `9.49%` (`2026-12-29`), parity fwd `7,428.49` | Cross-checks exact Black–Scholes |

![Captured Option Smiles and SVI Fits](../figures/option_smiles_and_carry.png)

---

## Research Question 5: Engineering Benchmarks (Convergence, Throughput, AAD vs FD & GPU VRAM)

### 1. Convergence ($\sigma = 0.30$, vs Exact Black–Scholes)

| Steps $N$ | CRR Abs Error (\$) | Leisen–Reimer Abs Error (\$) | LR Accuracy Gain |
|---:|---:|---:|---:|
| 25 | `0.174411` | `0.001960` | `89×` |
| 101 | `0.011047` | `0.000126` | `88×` |
| 201 | `0.025441` | `0.000032` | `795×` |
| 801 | `0.007493` | `0.000002` | `3,747×` |
| 1601 | `0.004120` | `0.000001` | `4,120×` |

![CRR vs Leisen-Reimer Convergence](../figures/convergence_crr_vs_lr.png)

### 2. Cross-Backend Pricing Latency ($N = 200$ CRR American Discrete-Dividend)

| Backend | Batch = 64 (µs/opt) | Batch = 1,024 (µs/opt) | Batch = 4,096 (µs/opt) | Batch = 16,384 (µs/opt) | Peak Throughput |
|---|---:|---:|---:|---:|---:|
| Pure Python loop | `3,543.4` | — | — | — | `282 opts/s` |
| Vectorized NumPy | `364.6` | `612.0` | `757.5` | — | `2,948 opts/s` |
| PyTorch CPU (`fp64`) | `624.1` | `224.7` | `236.2` | — | `4,450 opts/s` |
| PyTorch CUDA RTX 3060 (`fp64`) | `1,547.2` | `106.8` | `25.26` | `20.63` | `48,482 opts/s` |
| PyTorch CUDA RTX 3060 (`fp32`) | `1,552.5` | `115.9` | `23.57` | **`9.13`** | **`109,545 opts/s`** |
| C++ 1-thread (`fp64`) | `36.02` | `38.01` | `36.77` | `36.90` | `27,763 opts/s` |
| **C++ OpenMP 12T (`fp64`)** | **`16.50`** | **`8.62`** | **`7.56`** | **`5.79`** | **`172,812 opts/s`** |

**Crossover analysis**: PyTorch CUDA (`fp32`) beats single-threaded C++ above `B ≈ 2,000` options and eliminates its ~`96 ms` Python-loop dispatch floor as batch size grows past `16,384`. Against 12-thread OpenMP C++, eager Python-loop PyTorch stays dispatch-bound below `B ≈ 32,000`, illustrating why a single-launch fused CUDA kernel (`cpp/cuda/tree_kernel.cu`) is the decisive step for small-to-medium GPU batches.

### 3. Hand-Written C++ AAD vs Finite Differences vs PyTorch Autodiff ($N = 200$, `B = 4,096`)

| Differentiation Method | Median Wall Time (ms) | µs / Option | Speedup vs C++ FD |
|---|---:|---:|---:|
| **C++ Hand-Written AAD (OpenMP 12T)** | **`74.21`** | **`18.12`** | **`3.35×`** |
| C++ Central Finite Differences (OpenMP 12T) | `248.45` | `60.66` | `1.00×` |
| PyTorch Autodiff CUDA (`fp32`) | `420.04` | `102.55` | `0.59×` |
| PyTorch Autodiff CUDA (`fp64`) | `428.89` | `104.71` | `0.58×` |

![Backend Throughput and Greeks Scaling](../figures/backend_throughput_scaling.png)

### 4. GPU Peak VRAM: Standard Autodiff vs $\sqrt{N}$ Checkpointing (RTX 3060 `fp32`, `B = 4,096`)

| Steps $N$ | Standard VRAM (MB) | Checkpointed VRAM (MB) | Memory Saved | Wall-Time Overhead |
|---:|---:|---:|---:|---:|
| 100 | `327.21` | `74.17` | **`4.41×`** | `1.79×` |
| 200 | `1,285.15` | `195.81` | **`6.56×`** | `1.59×` |
| 400 | **`5,073.94`** | **`541.04`** | **`9.38×`** | **`1.36×`** |

![GPU Peak Memory Checkpointing](../figures/gpu_memory_checkpointing.png)
