# Empirical & Engineering Results

All measurements below were produced on the hardware recorded in [HARDWARE.md](../HARDWARE.md) (**Intel Core i5-10400F 6C/12T + NVIDIA GeForce RTX 3060 12 GB GDDR6, CUDA 12.8, PyTorch 2.11.0+cu128, GCC 16.2.0 OpenMP**), using 10 years of daily price history (`2016–2026`, TTF overlap `2017-10-23` to `2026-12-24`) and an initial holiday option snapshot captured `2026-12-26` (Christmas Eve half-day quotes).

> **Data transparency note:** Because `2026-12-26` fell on a Saturday following the Christmas Eve half-day session, only `27` of `544` `LNG` contracts survived strict same-day liquidity filtering. Multi-year equity and futures return regressions (`2022–2026`, `n = 1,248` days / `249` non-overlapping weeks) carry the statistical weight for gas exposure, while normal January trading sessions will strengthen the option-surface estimates.

---

## Table 1 (Day 3) — Greeks: Adjoint vs Autodiff vs Finite Differences (Accuracy & 10,000-Option Cost)

PyTorch hard-max autodiff (`float64`, CPU and CUDA) matches hand-written bit-packed C++ AAD to **`< 1e-10`** across price, delta, vega, rho, and dividend sensitivity; both match central finite differences to **`< 1e-6`**. On **10,000 American discrete-dividend options** (`N = 200`), C++ AAD obeys the textbook `< 4×` Griewank–Walther cheap-gradient bound (`3.47×` single pricing) and beats central FD (`10.23×`) by **`2.95×`**.

| Method (10,000 American discrete-div options, `N = 200`) | Median Time (ms) | µs / Option | Ratio vs 1 Pricing |
|---|---:|---:|---:|
| C++ OpenMP Single Pricing (`price_batch`, zero-copy) | `62.06` | `6.21` | **`1.00×`** |
| **C++ OpenMP Hand-Written AAD (`price_adjoint`, bit-packed)** | **`215.05`** | **`21.51`** | **`3.47×`** |
| C++ OpenMP Central Finite Differences (`greeks_fd`) | `635.22` | `63.52` | `10.23×` |
| PyTorch CUDA Autodiff (`float64`, chunk=2048) | `2,703.56` | `270.36` | `43.56×` |
| PyTorch CUDA Autodiff (`float32`, chunk=2048) | `3,067.53` | `306.75` | `49.42×` |

**What surprised us:** Investigating a `1.3e-6` ATM residual in Leisen–Reimer sensitivities uncovered catastrophic cancellation in `1 - exp(-c z²)` inside the Peizer–Pratt inversion near `z = 0`; switching to `-expm1(-c z²)` restored full 16-digit `float64` precision immediately.

![Gamma Near Exercise Boundary: Hard vs Smooth Max](../figures/gamma_smooth_max.png)

![Cheniere Dividend Sensitivity vs Days to Ex-Date](../figures/dividend_sensitivity.png)

---

## Table 2 (Day 4) — Speed Crossover, `float32` vs `float64` Error, Compiler Flags & 12 GB VRAM Capacity

Timed with 3 discarded warm-ups, median of 10 timed runs, explicit `OMP_NUM_THREADS` / `torch.set_num_threads`, and `torch.cuda.Event` synchronization (`benchmarks/results/speed.csv`, `precision.csv`, `compiler_flags.csv`, `memory_vram_limit.csv`):

| Metric / Sweep (`N = 500`, American CRR + 3 Discrete Dividends) | Measurement |
|---|---|
| **C++ OpenMP (12T) vs Naive Python loop** (`B = 100`) | `13,248` vs `49.5 opts/s` (**`268×`**) |
| **C++ OpenMP (12T) vs Vectorised NumPy** (`B = 10,000`) | `37,630` vs `228.0 opts/s` (**`165×`**; **`189×`** with `-O3 -march=native`) |
| **PyTorch CUDA `fp32` vs C++ 1-thread crossover** | **`B ≈ 1,814` options** (`19,879` vs `5,409 opts/s` at `B = 100,000`, **`3.68×`**) |
| **PyTorch CUDA `fp32` vs C++ OpenMP (12T) up to `B = 100,000`** | C++ 12T leads **`37,873` vs `19,879 opts/s`** (`1.91×`) — no eager-GPU crossover |
| **Compiler flags (`B = 10,000, N = 500`, OpenMP 12T)** | `-O2`: `32,647 opts/s` → **`-O3 -march=native`: `43,203 opts/s` (`+32.3%`)** |
| **PyTorch CUDA `float32` vs `float64` (`B = 100,000, N = 500`)** | **`2.37×` speed-up**, max error **`1.29¢`** (`p99 = 0.71¢`, `mean = 0.18¢`) |
| **RTX 3060 12 GB VRAM autodiff limit (`N = 500, fp32`)** | No ckpt: **`5,760` (`2.88M` cells)** → Checkpointed: **`62,464` (`31.23M` cells, `10.84×`)** |

**What surprised us:** Plain 12-thread C++ beat eager PyTorch on an RTX 3060 at every batch size up to `100,000` options. Each CPU thread keeps its entire 501-element array (`4 KB`) inside its `32 KB` L1 data cache with zero main-memory traffic across all 500 backward steps, whereas eager PyTorch issues 500 separate global-GDDR6 kernel sweeps (~`60 GB` of VRAM traffic). That is why a single-launch shared-memory CUDA kernel (`cpp/cuda/tree_kernel.cu`, currently an uncompiled prototype pending `nvcc`) is the decisive architectural next step.

![Plain 12-Thread C++ Beats Eager PyTorch GPU Up to 100,000 Options](../figures/speed_batch.png)

![GPU Memory With and Without Checkpointing](../figures/memory_checkpoint.png)

![American Put Convergence at 15%, 35%, and 75% Volatility](../figures/convergence_vol.png)

---

## Table 3 (Day 5) — Snapshot Filter Counts, Implied-Vol Convergence & `^SPX` European Check

On the `2026-12-26` holiday snapshot (`notebooks/04_lng_market.ipynb`), the GPU Newton + bisection solver (`[1%, 300%]`, tol `$0.0005`, max 50 iters) converged on **100.0%** of cleaned quotes on all four tickers, matched C++ `implied_vol_cpp` to `0.00000` vol points across up to 200 random contracts per ticker, and matched Black–Scholes on `^SPX` to **`0.00056` vol points** (`178×` tighter than the `0.10` vol-pt target):

| Ticker | Raw Quotes | Cleaned Quotes | IV Converged | Median IV | Max GPU vs C++ Diff | `^SPX` Max \|Tree − BS\| | Parity Forward Check |
|---|---:|---:|---:|---:|---:|---:|---|
| `LNG` | `544` | `27` | **`100.0%`** | `27.11%` | `0.00000` vol pts | — | `+$0.059` (`+1.9 bps` vs `S − PV(D)`) |
| `UNG` | `404` | `80` | **`100.0%`** | `74.99%` | `0.00000` vol pts | — | Implied carry `q` median `+1.42%` |
| `SPY` | `8,853` | `2,552` | **`100.0%`** | `17.16%` | `0.00000` vol pts | — | `+$0.920` (`+12.4 bps`) |
| `^SPX` | `19,950` | `948` | **`100.0%`** | `14.92%` | `0.00000` vol pts | **`0.00056` vol pts** | Implied yield `q` median `+0.78%` |

![Henry Hub, TTF USD and Export Spread Since 2016](../figures/gas_prices_spread.png)

![Rolling 1-Year Betas of Cheniere to Henry Hub, TTF and Spread](../figures/lng_betas.png)

---

## Table 4 (Day 6) — SVI Calibration Fit Errors & GPU Gradient vs C++ Nelder–Mead

Direct SVI-through-tree calibration minimizes dimensionless vega-normalized squared price errors `mean(((V_model - V_mkt) / vega)^2)` plus Gatheral butterfly penalties (`benchmarks/results/calibration_gpu_vs_nm.csv`):

| Ticker (Expiry, Quotes) | Torch GPU Adam→L-BFGS (ms) | GPU Price RMSE ($) | GPU Weighted Loss | C++ Nelder–Mead (ms) | NM Price RMSE ($) | NM Weighted Loss |
|---|---:|---:|---:|---:|---:|---:|
| `LNG` (`2027-03-19`, 17) | `59,717.6` | `$0.1372` | `0.000007` | **`509.6`** | **`$0.1319`** | `0.000007` |
| `UNG` (`2027-04-16`, 10) | `70,950.4` | **`$0.0197`** | **`0.000134`** | **`232.1`** | `$0.0234` | `0.000199` |
| `SPY` (`2027-03-31`, 40) | `70,976.0` | **`$0.8311`** | **`0.000232`** | **`616.0`** | `$1.0094` | `0.000352` |
| `^SPX` (`2027-03-19`, 40) | `17,121.3` | `$7.6623` (`0.10%` spot) | `0.000117` | **`360.1`** | **`$4.4946`** (`0.06%` spot) | **`0.000048`** |

**Honest engineering takeaway:** Once the loss is normalized to dimensionless implied-vol units (`1 / vega²`), GPU Adam→L-BFGS converges cleanly on every ticker (beating Nelder–Mead on `UNG` and `SPY` weighted loss and keeping strictly arbitrage-free butterfly density `min g > 0`). However, **C++ OpenMP Nelder–Mead wins decisively on wall time (`47×–305×` faster, `0.23–0.62 s` vs `17–71 s`)** because tiny 10–40 quote slices cannot saturate a GPU while paying 250× Python autograd dispatch overhead.

---

## Table 5 (Days 4 & 6) — Result 1 & Result 2: Cheniere Early Exercise & Discrete-vs-Continuous Mispricing

On the `2026-12-26` Cheniere chain (`S = $314.60`, `r = 4.3%`, next projected ex-date `2027-02-09`, quarterly cash dividend `D = $0.625`, `benchmarks/results/result2_discrete_vs_continuous.csv`):

| Expiry | Dividends Before `T` | Max \|Discrete − Continuous\| ($/contract) | Max IV Error (vol pts) | Median Bid–Ask ($/contract) | Max % of Bid–Ask |
|---|---:|---:|---:|---:|---:|
| `2027-01-08` – `2027-01-29` | 0 | `$0.00` | `0.000` | `$110–$200` | `0.0%` |
| `2027-02-19` *(10d post ex-date)* | 1 | `$4.61` | `0.098` | `$90` | `2.7%` |
| `2027-03-19` | 1 | `$4.98` | `0.086` | `$160` | `2.8%` |
| `2027-06-17` | 2 | `$1.78` | `0.028` | `$150` | `1.0%` |
| `2028-01-21` | 4 | `$3.10` | `0.033` | `$255` | `1.6%` |
| `2029-01-19` | 8 | **`$27.85`** | **`0.162`** | `$370` | **`6.7%`** |

Because Cheniere trades at `$314.60` (`~0.8%` dividend yield) against `4.3%` T-bill rates, Merton's threshold `D > K(1 − exp(-r(T − t_ex)))` suppresses early exercise on long-dated expiries — yet activates sharply on `2027-02-19` (10 days after the Feb 9 ex-date), producing **`$18–$29` per contract** of early-exercise value on deep ITM calls (`S* = $303.93` for `K = $283`).

![Exercising Early Pays Only for February Options](../figures/lng_exercise_premium.png)

![Exercise Before Feb 9 Whenever Stock Sits Above S*](../figures/lng_exercise_boundary.png)

---

## Table 6 — Result 3: SPY-Controlled Multi-Day Gas Regressions (`2022–2026`)

Because European TTF settles around 11:00 EST (five hours before Cheniere closes in New York), same-day (`1`-day) return regressions suffer from nonsynchronous attenuation. Controlling for the broad equity market (`SPY`) and aggregating to non-overlapping **2-day and 5-day (weekly)** returns (`benchmarks/results/gas_regressions_spy_controlled.csv`) isolates Cheniere's true gas exposure cleanly:

| Horizon | Observations | Regression Model (`2022–2026`) | `β_SPY` | `β_Factor` | `t`-stat (Factor) | Total `R²` | Incremental `ΔR²` Above `SPY` |
|---:|---:|---|---:|---:|---:|---:|---:|
| `1`-day | `1,248` | `SPY` only (market baseline) | `0.432` | — | — | `6.12%` | `0.00%` |
| `1`-day | `1,248` | `SPY` + Henry Hub (`NG=F`) | `0.414` | `+0.063` | `5.49` | `8.33%` | `+2.22%` |
| `1`-day | `1,248` | `SPY` + Dutch TTF (`TTF=F` USD) | `0.475` | `+0.099` | `9.69` | `12.70%` | **`+6.59%`** |
| `2`-day | `624` | `SPY` + Henry Hub (`NG=F`) | `0.368` | `+0.090` | `5.37` | `8.92%` | `+4.22%` |
| `2`-day | `624` | `SPY` + Dutch TTF (`TTF=F` USD) | `0.465` | `+0.117` | `7.98` | `13.56%` | **`+8.86%`** |
| `5`-day (wk) | `249` | `SPY` only (market baseline) | `0.436` | — | — | `6.00%` | `0.00%` |
| `5`-day (wk) | `249` | `SPY` + Henry Hub (`NG=F`) | `0.420` | `+0.087` | `3.61` | `10.73%` | `+4.72%` |
| `5`-day (wk) | `249` | **`SPY` + Dutch TTF (`TTF=F` USD)** | `0.550` | **`+0.155`** | **`6.79`** | **`20.82%`** | **`+14.82%`** |
| `5`-day (wk) | `249` | `SPY` + Export Spread change | `0.465` | `+0.0042` | `5.59` | `16.59%` | **`+10.59%`** |
| `5`-day (wk) | `249` | Joint: `SPY` + `HH` + `TTF` | `0.530` | `+0.143` (TTF) | `6.24` | **`22.97%`** | **`+16.96%`** |

**Interpretation:** Even after controlling for `SPY` and removing the Europe–US close timezone lag with non-overlapping weekly returns, European Dutch TTF explains **`+14.8%`** of Cheniere's return variance above the stock market (`t = 6.79`), more than `3×` the incremental explanatory power of US Henry Hub (`+4.7%`, `t = 3.61`). Note that this is an equity-return finding (`2022–2026`), whereas our options-implied volatility snapshot (`LNG` 30d ATM IV `24.8%` vs `LNG` 20d RV `29.1%` and `UNG` 30d IV `80.0%`) reflects a single holiday day and requires normal January snapshots to test IV co-movement directly.

![Cheniere Moves With European Gas, Not US Gas](../figures/vol_tracking.png)

---

## Result 4 (UNG Winter Risk) & Validation Pair (`SPY` vs `^SPX`)

`UNG` exhibits a textbook winter-gas inverted term structure (`83.6%` ATM IV in Jan 2027 dropping to `53.1%` in Jul 2027) and **positive upside call skew** versus `SPY`'s negative downside put skew. For parity-implied carry `q`, expiries with `DTE < 7` days (`2026-12-30` and `2026-12-31`, `T <= 0.014`) are excluded from economic interpretation because dividing bid–ask noise by `T = 0.014` amplifies quote noise by `73×` (`benchmarks/results/result4_ung_carry_table.csv`):

| UNG Expiry (`DTE >= 7d`) | `T` (yr) | Spot ($) | Parity Forward ($) | Implied Carry `q` (%/yr) | ATM IV (%) |
|---|---:|---:|---:|---:|---:|
| `2027-01-08` | `0.036` | `$10.13` | `$10.14` | `+0.44%` | **`83.56%`** |
| `2027-01-15` | `0.055` | `$10.13` | `$10.16` | `-1.71%` | `78.55%` |
| `2027-02-19` | `0.151` | `$10.13` | `$10.17` | `+1.55%` | `68.01%` |
| `2027-04-16` | `0.304` | `$10.13` | `$10.22` | `+1.47%` | `58.75%` |
| `2027-07-16` | `0.553` | `$10.13` | `$10.23` | `+2.40%` | **`53.14%`** |
| `2028-01-21` | `1.071` | `$10.13` | `$10.55` | `+0.47%` | `56.15%` |
| `2029-01-19` | `2.068` | `$10.13` | `$10.81` | `+1.10%` | `58.69%` |

![UNG Term Structure and Normalised Smile vs SPY](../figures/ung_term_smile.png)

![SPY American vs SPX European Validation](../figures/spy_spx_validation.png)

---

## Extension — Ex-Dividend Delta-Hedging Backtest (`Tree AAD` vs `Black–Scholes`)

Selling a 90%-moneyness Cheniere call and delta-hedging daily across an ex-dividend window (`python/pricer/hedging.py`, `benchmarks/results/hedging_backtest_historical.csv` & `hedging_backtest_mc.csv`):

- **12 real historical quarterly ex-dividend windows (`2024-02` to `2026-11`)**: Early exercise triggered optimally in `6` of `12` quarters. On those early-exercise episodes, discrete-dividend tree deltas tracked the pre-ex jump to `Δ = 1.00` tightly (e.g. `2026-02-06`: Tree P&L `-$0.01`/contract vs BS `-$6.58`/contract; `2024-11-08`: Tree `+$3.06` vs BS `-$4.86`).
- **150 Monte Carlo Feb-2027 paths (`K = $280`, `D = $0.625`, `65.3%` early exercise)**: Tree AAD reduced hedging RMSE slightly from `$114.79` (BS) to **`$113.26` per contract**. Honestly, discrete daily-rebalancing gamma variance (`~$113`/contract) dominates single-path P&L noise relative to a `$0.625` dividend, while the discrete-dividend tree eliminates the systematic `$18–$29`/contract initial mispricing and ex-day delta error.

![Delta-Hedging Short Cheniere Calls Through Ex-Dates](../figures/hedging_backtest.png)

---

## Risk Mitigations, ±10% Dividend Sensitivity & Sources

- **TTF overlap window:** Yahoo Finance `TTF=F` history starts `2017-10-23` (`2,308` overlapping trading days through `2026-12-24`).
- **Projected dividend `±10%` sensitivity (`LNG` `2027-02-19` call, `S = $314.60`, `σ = 26.42%`, ex-date `2027-02-09`)**:

| Strike `K` | Dividend Scenario | American Call ($) | European Call ($) | Early-Exercise Premium ($/contract) |
|---:|---|---:|---:|---:|
| `$280` (ITM) | `-10%` (`$0.5625`) | `$37.7525` | `$37.6114` | `$14.12` |
| `$280` (ITM) | **Base (`$0.6250`)** | **`$37.7386`** | **`$37.5556`** | **`$18.30`** |
| `$280` (ITM) | `+10%` (`$0.6875`) | `$37.7267` | `$37.4999` | `$22.69` |
| `$315` (ATM) | `-10%` (`$0.5625`) | `$13.4001` | `$13.3712` | `$2.89` |
| `$315` (ATM) | **Base (`$0.6250`)** | **`$13.3792`** | **`$13.3385`** | **`$4.07`** |
| `$315` (ATM) | `+10%` (`$0.6875`) | `$13.3600` | `$13.3058` | `$5.43` |

### Sources
- [Cheniere Energy Q3 2026 Earnings & Dividend Declaration (Form 8-K Exhibit 99.1, October 2026)](https://www.sec.gov/Archives/edgar/data/0000003570/000000357026000040/cei20263rdqtrerex991.htm) (`$0.625` quarterly cash dividend, up `>12%` from `$0.555`, payable November 17, 2026).
- [Dutch TTF Natural Gas Futures (`TTF=F`), Yahoo Finance](https://finance.yahoo.com/quote/TTF%3DF) (`2017-10-23` overlap start and `EUR/MWh` quotation).
