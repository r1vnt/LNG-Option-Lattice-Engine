# Empirical & Engineering Results

All measurements below were produced on the hardware recorded in [HARDWARE.md](../HARDWARE.md) (**Intel Core i5-10400F 6C/12T + NVIDIA GeForce RTX 3060 12 GB GDDR6, CUDA 12.8, PyTorch 2.11.0+cu128, GCC 16.2.0 OpenMP**), using 10 years of daily history (`2016–2026`) and captured US option snapshots (`2026-12-26`).

---

## Table 1 (Day 3) — Greeks: Adjoint vs Autodiff vs Finite Differences (Accuracy & 10,000-Option Cost)

PyTorch hard-max autodiff (`float64`, CPU and CUDA) matches hand-written bit-packed C++ AAD to **`< 1e-10`** across price, $\Delta$, $\mathcal{V}$, $\rho$, and $\partial V/\partial D$; both match central finite differences to **`< 1e-6`**. On **10,000 American discrete-dividend options** ($N = 200$), C++ AAD obeys the textbook Griewank–Walther `< 4×` cheap-gradient bound (`3.47×` single pricing) and beats central FD (`10.23×`) by **`2.95×`**.

| Method (10,000 American discrete-div options, $N = 200$) | Median Time (ms) | $\mu\text{s}$ / Option | Ratio vs 1 Pricing |
|---|---:|---:|---:|
| C++ OpenMP Single Pricing (`price_batch`, zero-copy) | `62.06` | `6.21` | **`1.00×`** |
| **C++ OpenMP Hand-Written AAD (`price_adjoint`, bit-packed)** | **`215.05`** | **`21.51`** | **`3.47×`** |
| C++ OpenMP Central Finite Differences (`greeks_fd`) | `635.22` | `63.52` | `10.23×` |
| PyTorch CUDA Autodiff (`float64`, chunk=2048) | `2,703.56` | `270.36` | `43.56×` |
| PyTorch CUDA Autodiff (`float32`, chunk=2048) | `3,067.53` | `306.75` | `49.42×` |

**What surprised us**: Discovering a `1.3e-6` ATM residual in Leisen–Reimer vega/rho led directly to finding catastrophic cancellation in `1 - exp(-c z²)` inside the Peizer–Pratt inversion near $z = 0$; switching to `-expm1(-c z²)` restored full 16-digit float64 precision immediately.

![Gamma Near Exercise Boundary: Hard vs Smooth Max](../figures/gamma_smooth_max.png)

![Cheniere Dividend Sensitivity vs Days to Ex-Date](../figures/dividend_sensitivity.png)

---

## Table 2 (Day 4) — Speed Crossover, `float32` vs `float64` Error, Compiler Flags & 12 GB VRAM Capacity

Timed with 3 discarded warm-ups, median of 10 runs, explicit `OMP_NUM_THREADS` / `torch.set_num_threads`, and `torch.cuda.Event` synchronization (`benchmarks/results/speed.csv`, `precision.csv`, `compiler_flags.csv`, `memory_vram_limit.csv`):

| Metric / Sweep ($N = 500$, American CRR + 3 Discrete Dividends) | Measurement |
|---|---|
| **C++ OpenMP (12T) vs Naive Python loop** ($B = 100$) | `13,248` vs `49.5 opts/s` (**`268×`**) |
| **C++ OpenMP (12T) vs Vectorised NumPy** ($B = 10{,}000$) | `37,630` vs `228.0 opts/s` (**`165×`**; **`189×`** with `-O3 -march=native`) |
| **CUDA `fp32` vs C++ 1-thread crossover** | **`B ≈ 1,814` options** (`19,879` vs `5,409 opts/s` at $B = 100{,}000$, **`3.68×`**) |
| **CUDA `fp32` vs C++ OpenMP (12T) up to $B = 100{,}000$** | C++ 12T leads **`37,873` vs `19,879 opts/s`** (`1.91×`) — no eager-GPU crossover $\le 100\text{k}$ |
| **Compiler flags (`B = 10,000, N = 500`, OpenMP 12T)** | `-O2`: `32,647 opts/s` → **`-O3 -march=native`: `43,203 opts/s` (`+32.3%`)** |
| **CUDA `float32` vs `float64` ($B = 100{,}000, N = 500$)** | **`2.37×` speed-up**, max error **`1.29¢`** (`p99 = 0.71¢`, `mean = 0.18¢`) |
| **RTX 3060 12 GB VRAM autodiff limit ($N = 500, \text{fp32}$)** | No ckpt: **`5,760` (`2.88M` cells)** → Checkpointed: **`62,464` (`31.23M` cells, `10.84×`)** |

**What surprised us**: Eager PyTorch CUDA (`fp32`) did **not** overtake 12-thread C++ OpenMP even at `B = 100,000` (`N = 500`). Profiling explains why: each C++ OpenMP thread keeps its entire 501-element array (`4 KB`) resident inside its `32 KB` L1 cache with zero DRAM traffic across all 500 backward steps, whereas eager PyTorch issues 500 separate global-GDDR6 sweeps (~`60 GB` of memory traffic). That architectural gap is precisely why a single-launch shared-memory CUDA kernel (`cpp/cuda/tree_kernel.cu`) is needed for GPU dominance on binomial trees.

![Options per Second Across All 7 Backends](../figures/speed_batch.png)

![GPU Memory With and Without Checkpointing](../figures/memory_checkpoint.png)

![American Put Convergence at 15%, 35%, and 75% Volatility](../figures/convergence_vol.png)

---

## Table 3 (Day 5) — Snapshot Filter Counts, Implied-Vol Convergence & `^SPX` European Check

On live `2026-12-26` snapshots (`notebooks/04_lng_market.ipynb`), the GPU Newton + bisection solver (`[1%, 300%]`, tol `\$0.0005`, max 50 iters) converged on **100.0%** of cleaned quotes on all four tickers, matched C++ `implied_vol_cpp` to `0.00000` vol points across up to 200 random contracts per ticker, and matched Black–Scholes on `^SPX` to **`0.00056` vol points** (`178×` tighter than the `0.10` vol-pt target):

| Ticker | Raw Quotes | Cleaned Quotes | IV Converged | Median IV | Max GPU vs C++ Diff | `^SPX` Max \|Tree − BS\| | Parity Forward Check |
|---|---:|---:|---:|---:|---:|---:|---|
| `LNG` | `544` | `27` | **`100.0%`** | `27.11%` | `0.00000` vol pts | — | `+0.059 USD` (`+1.9 bps` vs `S − PV(D)`) |
| `UNG` | `404` | `80` | **`100.0%`** | `74.99%` | `0.00000` vol pts | — | Implied carry `q` median `+1.42%` |
| `SPY` | `8,853` | `2,552` | **`100.0%`** | `17.16%` | `0.00000` vol pts | — | `+0.920 USD` (`+12.4 bps`) |
| `^SPX` | `19,950` | `948` | **`100.0%`** | `14.92%` | `0.00000` vol pts | **`0.00056` vol pts** | Implied yield `q` median `+0.78%` |

![Henry Hub, TTF USD and Export Spread Since 2016](../figures/gas_prices_spread.png)

![Rolling 1-Year Betas of Cheniere to Henry Hub, TTF and Spread](../figures/lng_betas.png)

---

## Table 4 (Day 6) — SVI Calibration Fit Errors & GPU Gradient vs C++ Nelder–Mead

All 46 expiry slices across `LNG` (9), `UNG` (9), `SPY` (23), and `^SPX` (5) converged cleanly (`benchmarks/results/calibration_fit_errors.csv`). Benchmarking direct SVI-through-tree calibration (`Adam` 300 steps → `L-BFGS` on RTX 3060 vs SciPy Nelder–Mead calling C++ `_lattice.price_batch` on the exact same vega-weighted price-error objective, `calibration_gpu_vs_nm.csv`):

| Ticker (Expiry, Quotes) | Torch GPU Adam→L-BFGS (ms) | GPU Price RMSE (\$) | GPU Weighted Loss | C++ Nelder–Mead (ms) | NM Price RMSE (\$) | NM Weighted Loss |
|---|---:|---:|---:|---:|---:|---:|
| `LNG` (`2027-03-19`, 17) | `94,146.6` | `0.1321` | **`0.007599`** | **`465.1`** | `0.1319` | `0.009230` |
| `UNG` (`2027-04-16`, 10) | `91,476.0` | **`0.0201`** | **`0.000392`** | **`241.0`** | `0.0234` | `0.000542` |
| `SPY` (`2027-03-31`, 40) | `89,916.2` | `10.1491` | `0.000497` | **`638.7`** | **`8.5077`** | **`0.000428`** |
| `^SPX` (`2027-03-19`, 40) | `22,065.0` | `92.8058` | `0.609477` | **`383.4`** | **`11.0147`** | **`0.010270`** |

**Interpretation**: On small 10–40 quote single-expiry slices, gradient-based GPU calibration reaches lower weighted loss on `LNG` and `UNG` (achieving `$0.02` RMSE on `UNG`), while C++ OpenMP Nelder–Mead finishes **57×–380× faster** (`0.24–0.64 s`) because tiny slices underutilise the GPU's 28 SMs while paying 300× Python autograd dispatch overhead.

---

## Table 5 (Days 4 & 6) — Result 1 & Result 2: Cheniere Early Exercise & Discrete-vs-Continuous Mispricing

On the live `2026-12-26` Cheniere chain (`S = \$314.60`, `r = 4.3%`, next projected ex-date `2027-02-09`, quarterly cash dividend `D = \$0.625`, `benchmarks/results/result2_discrete_vs_continuous.csv`):

| Expiry | Dividends Before $T$ | Max \|Discrete − Continuous\| (¢) | Max IV Mispricing (vol pts) | Median Bid–Ask (¢) | Max % of Bid–Ask Spread |
|---|---:|---:|---:|---:|---:|
| `2027-01-08` – `2027-01-29` | 0 | `0.000` | `0.0000` | `110–200` | `0.00%` |
| `2027-02-19` *(10d post ex-date)* | 1 | `4.606` | `0.0978` | `90.0` | `2.71%` |
| `2027-03-19` | 1 | `4.984` | `0.0863` | `160.0` | `2.75%` |
| `2027-06-17` | 2 | `1.781` | `0.0280` | `150.0` | `1.01%` |
| `2028-01-21` | 4 | `3.099` | `0.0334` | `255.0` | `1.55%` |
| `2029-01-19` | 8 | **`27.853`** | **`0.1620`** | `370.0` | **`6.70%`** |

**What surprised us**: Because Cheniere's share price rose to `\$314.60` (reducing dividend yield to `~0.8%`) while T-bill rates remain at `4.3%`, Merton's threshold $D > K(1 - e^{-r(T - t_{\mathrm{ex}})})$ suppresses early exercise completely on long-dated expiries — yet activates sharply on `2027-02-19` (10 days post-ex-date), producing up to **`+28.8¢`** early-exercise premium and a critical exercise boundary of **`$303.93`** for the `$283` call!

![Cheniere Early-Exercise Premium by Strike](../figures/lng_exercise_premium.png)

![Cheniere Call Exercise Boundary Before Ex-Date](../figures/lng_exercise_boundary.png)

---

## Result 3 — What Cheniere's Volatility Tracks

Across the live `2026-12-26` snapshot, Cheniere's 30-day ATM implied volatility (`24.8%`) sits slightly below its 20-day (`29.1%`) and 60-day (`36.4%`) realised volatilities (`IV/RV = 0.85×`) and well below pure gas volatility (`UNG` 30d ATM IV `80.0%`, roll-filtered Henry Hub 20d RV `58.8%`, Dutch TTF 20d RV `72.7%`). Over rolling 1-year windows (252 trading days through `2026-12-24`), Cheniere's daily equity returns show almost zero explanatory power from US Henry Hub ($\beta = +0.021, R^2 = 0.22\%$) but strong sensitivity to European Dutch TTF ($\beta = +0.161, R^2 = 14.73\%$) and the US–Europe export spread ($\beta = +0.0081/\text{(\$/MMBtu)}, R^2 = 14.23\%$) — a **`67×` higher $R^2$** for international LNG spreads than domestic US feedgas. While a single week of option snapshots captures only the cross-sectional level (`LNG` IV vs gas RV), the 10-year realised history confirms that markets price Cheniere as a tolling/global-LNG export spread business rather than a US gas producer.

![Cheniere Volatility Tracking](../figures/vol_tracking.png)

---

## Table 6 (Day 6) — Result 4 (UNG Winter Risk) & Validation Pair (`SPY` vs `^SPX`)

`UNG` displays a textbook winter-gas inverted volatility term structure (`83.6%` ATM IV in Jan 2027 collapsing to `53.1%` in Jul 2027) and **positive upside call skew** ($\sigma(+1.5)/\sigma_{\mathrm{ATM}} \approx 1.30$ vs `SPY`'s steep negative downside put skew), alongside front-month winter roll drag (`-10.01%` implied carry `q` on `2026-12-31`, transitioning to positive `+1.4%–+2.4%` carry across spring/summer expiries, `benchmarks/results/result4_ung_carry_table.csv`):

| UNG Expiry | $T$ (yr) | Spot (\$) | Parity Forward (\$) | Implied Carry $q$ (%/yr) | ATM IV (%) |
|---|---:|---:|---:|---:|---:|
| `2026-12-31` | `0.014` | `10.13` | `10.15` | **`-10.01%`** | — |
| `2027-01-08` | `0.036` | `10.13` | `10.14` | `+0.44%` | **`83.56%`** |
| `2027-01-15` | `0.055` | `10.13` | `10.16` | `-1.71%` | `78.55%` |
| `2027-02-19` | `0.151` | `10.13` | `10.17` | `+1.55%` | `68.01%` |
| `2027-04-16` | `0.304` | `10.13` | `10.22` | `+1.47%` | `58.75%` |
| `2027-07-16` | `0.553` | `10.13` | `10.23` | `+2.40%` | **`53.14%`** |
| `2028-01-21` | `1.071` | `10.13` | `10.55` | `+0.47%` | `56.15%` |
| `2029-01-19` | `2.068` | `10.13` | `10.81` | `+1.10%` | `58.69%` |

![UNG Term Structure and Normalised Smile vs SPY](../figures/ung_term_smile.png)

Finally, calibrating `SPY` (American) and `^SPX` (European) on the same day across 5 shared monthly expiries confirms sensible, monotonically increasing American put early-exercise premia (`0¢` OTM to `+90¢–+340¢` ITM at $K/S = 1.12$) and closely aligned calibrated SVI smiles:

![SPY American vs SPX European Validation](../figures/spy_spx_validation.png)

---

## Risk Mitigations, ±10% Dividend Sensitivity & Sources

- **Holiday & snapshot coverage**: Currently `1` full trading-day option snapshot (`2026-12-26`, `29,751` raw contracts across `98` expiries) is captured and scheduled on weekdays at `20:45` UK (`LNG-Option-Snapshot`), with 3-retry exponential backoff, holiday no-op detection, and last-trade-time filtering.
- **TTF overlap window**: Yahoo Finance's `TTF=F` history starts on **`2017-10-23`** (`2,308` overlapping trading days through `2026-12-24`), whereas `LNG`, `UNG`, and `NG=F` span the full 10 years back to `2016-12-27`. All spread and beta regressions state and use the exact overlap window.
- **Projected dividend ±10% sensitivity (`LNG` `2027-02-19` call, $S = \$314.60, \sigma = 26.42\%$, ex-date `2027-02-09`)**:

| Strike $K$ | Dividend Scenario | American Call (\$) | European Call (\$) | Early-Exercise Premium (¢) |
|---:|---|---:|---:|---:|
| `\$280` (ITM) | `-10%` (`\$0.5625`) | `37.7525` | `37.6114` | `14.12¢` |
| `\$280` (ITM) | **Base (`\$0.6250`)** | **`37.7386`** | **`37.5556`** | **`18.30¢`** |
| `\$280` (ITM) | `+10%` (`\$0.6875`) | `37.7267` | `37.4999` | `22.69¢` |
| `\$315` (ATM) | `-10%` (`\$0.5625`) | `13.4001` | `13.3712` | `2.89¢` |
| `\$315` (ATM) | **Base (`\$0.6250`)** | **`13.3792`** | **`13.3385`** | **`4.07¢`** |
| `\$315` (ATM) | `+10%` (`\$0.6875`) | `13.3600` | `13.3058` | `5.43¢` |

Because optimal early exercise absorbs dividend risk on ITM calls, a `±10%` (`±6.25¢`) shock to the projected dividend shifts the `$280` American call by only `±1.3¢` (vs `±5.6¢` for the European call), while shifting the early-exercise premium between `14.1¢` and `22.7¢`.

### Sources
- [Cheniere Energy quarterly dividend declaration, Form 8-K Exhibit 99.1 (July 2026)](https://www.sec.gov/Archives/edgar/data/0000003570/000000357026000025/cei2026ex991dividendjuly.htm) (`\$0.555` quarterly prior to Q4 2026 raise to `\$0.625`).
- [Dutch TTF Natural Gas Calendar (`TTF=F`), Yahoo Finance](https://finance.yahoo.com/quote/TTF%3DF) (availability from `2017-10-23` and `EUR/MWh` quotation).
