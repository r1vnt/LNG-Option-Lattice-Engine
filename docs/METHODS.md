# Methodology: Binomial Lattice Engine, Discrete Dividends, Adjoint Greeks & Calibration

This document details every numerical, financial, and software method implemented in the **LNG Option Lattice Engine** across C++20/OpenMP, CUDA, and PyTorch.

---

## 1. Binomial Lattice Schemes (`cpp/src/tree.cpp`, `python/pricer/torch_tree.py`)

Let $S > 0$ be spot, $K > 0$ strike, $T > 0$ time to expiry (ACT/365), $r$ the continuously compounded risk-free rate (from `^IRX`, fallback FRED `DGS3MO`, held constant per expiry), $q$ the continuous carry or dividend yield (negative for contango commodity ETFs such as `UNG`), and $\sigma > 0$ annualised volatility. For $N$ steps with $\Delta t = T/N$, $\mathrm{disc} = e^{-r\Delta t}$, and $g = e^{(r-q)\Delta t}$:

### 1.1 Cox–Ross–Rubinstein (CRR, 1979)

$$u = e^{\sigma\sqrt{\Delta t}}, \qquad d = u^{-1} = e^{-\sigma\sqrt{\Delta t}}, \qquad p = \frac{g - d}{u - d}$$

No-arbitrage requires $0 < p < 1$, equivalent to $\sigma > |r - q|\sqrt{\Delta t}$. Both `cpp/src/tree.cpp` (raising `std::domain_error`) and `pricer/implied_vol.py` (enforcing a lower bracket floor $\sigma_{\min} = 1.05 |r - q|\sqrt{\Delta t} + 10^{-3}$) guard this condition explicitly — critical when pricing negative-carry `UNG` options ($q < -10\%$).

### 1.2 Leisen–Reimer (1996)

Leisen–Reimer forces $N$ to be **odd** (even inputs are promoted to $N + 1$) so the central lattice node sits directly at the strike $K$, eliminating CRR's even–odd sawtooth oscillation and improving European convergence from $O(N^{-1})$ to $O(N^{-2})$. Using Peizer–Pratt Method 2 inversion:

$$h^{-1}(z; N) = \frac{1}{2} + \frac{\operatorname{sgn}(z)}{2}\sqrt{-\operatorname{expm1}\!\left[-\left(\frac{z}{N + \frac{1}{3} + \frac{0.1}{N+1}}\right)^2\left(N + \frac{1}{6}\right)\right]}$$

evaluated at $d_1, d_2$ computed on the escrowed spot $S^*$:

$$p = h^{-1}(d_2; N), \qquad p' = h^{-1}(d_1; N), \qquad u = g\,\frac{p'}{p}, \qquad d = g\,\frac{1 - p'}{1 - p}$$

Using $-\operatorname{expm1}(-c z^2)$ instead of $1 - \exp(-c z^2)$ eliminates catastrophic cancellation near $z = 0$ (ATM options), preserving full 16-digit float64 precision in both prices and Leisen–Reimer adjoint sensitivities.

---

## 2. Escrowed Discrete-Dividend Model & Its Known Bias (`cpp/src/dividends.cpp`)

For discrete cash dividends $\{(t_m, D_m)\}$ with $0 < t_m \le T$:

$$\mathrm{PV}_0 = \sum_{0 < t_m \le T} D_m e^{-r t_m}, \qquad S^*_0 = \max(S_0 - \mathrm{PV}_0, 0)$$

At time step $k$ ($t_k = k\Delta t$), the remaining present value of dividends yet to be paid is precomputed once per step (not per node):

$$P_k = \mathrm{PV}_{\mathrm{rem}}(t_k) = \sum_{t_k < t_m \le T} D_m e^{-r(t_m - t_k)}$$

Notice the strict inequality $t_k < t_m$: before an ex-date ($t_k < t_m$) the stock is **cum-dividend**, carrying $S_{k,j} = S^*_0 u^j d^{k-j} + P_k$; on or after the ex-date ($t_k \ge t_m$) the dividend drops out.

- **Exact European identity**: At expiry $t_N = T$, $P_N = 0$, so European discrete-dividend tree values converge identically to Black–Scholes evaluated at $S^*_0 = S_0 - \mathrm{PV}_0$.
- **American early-exercise check**: Backward induction runs in a single reused 1D `std::vector<double>` (and thread-local `TreeScratch` in OpenMP batch loops):
  $$V_{k,j} = \max\!\Big(\phi(S_{k,j} - K),\; \mathrm{disc}\cdot\big[p V_{k+1,j+1} + (1 - p)V_{k+1,j}\big]\Big)$$
  By Merton's theorem, an American call with $q = 0$ can only be exercised early at the step immediately preceding an ex-date $t_m$ where $D_m > K\big(1 - e^{-r(t_{\mathrm{next}} - t_m)}\big)$.
- **Known bias of the escrowed model**: The tree applies volatility $\sigma$ to the stochastic component $S^*$ net of discounted dividends rather than to the total stock price $S = S^* + P_k$. Consequently, the effective return volatility of $S$ is slightly lower than $\sigma$ before dividends are paid ($\sigma_{\text{eff}} \approx \sigma S^* / S$). For Cheniere Energy (`LNG`), whose annual cash dividend yield is $\sim 0.8\%\text{–}1.0\%$ ($\mathrm{PV}_0 / S \approx 0.008$ at $T = 1\text{ yr}$), this bias is under 1% relative volatility, whereas for high-dividend utilities ($> 5\%$) a non-recombining tree or PDE jump condition is preferred.

---

## 3. Smooth Max & Differentiable PyTorch Engine (`python/pricer/torch_tree.py`, `greeks.py`)

Hard $\max(c, e)$ is continuous but non-smooth at the exercise boundary (zero second derivative everywhere else, causing second-order autograd $\Gamma = \partial^2 V/\partial S^2$ to vanish away from lattice kinks). For smooth calibration (`Adam -> L-BFGS`) and second-order autograd gamma, we support a numerically stable LogSumExp smooth maximum parameterized by temperature $\tau > 0$ (`config/model.yaml`):

$$\operatorname{smax}_\tau(c, e) = m + \tau \ln\!\left(e^{(c - m)/\tau} + e^{(e - m)/\tau}\right), \qquad m = \max(c, e)$$

Each smooth-max node adds an upward bias bounded by $\tau \ln 2$, which peaks along the early-exercise boundary where $c \approx e$. In `pricer/greeks.py`, `autodiff_greeks` exposes both:
- `gamma_mode="autograd"`: true second-order `torch.autograd.grad(delta.sum(), (s,))` with `create_graph=True` (revealing the bias-vs-smoothness trade-off across $\tau \in \{0, 0.01, 0.05, 0.1\}$);
- `gamma_mode="fd_delta"`: scale-invariant central difference of autograd $\Delta$ with $h = 0.01 S$ for zero price bias across underlyings from `UNG` (\$10) to `^SPX` (7,400).

For memory-constrained GPU autodiff, `benchmarks/bench_memory.py` wraps $\lceil\sqrt{N}\rceil$-step segments in `torch.utils.checkpoint`, reducing peak activation VRAM from $O(B N^2)$ to $O(B N \sqrt{N})$ (10.8× larger batches in 12 GB VRAM at $N = 500$).

---

## 4. Hand-Written C++ Reverse-Mode Adjoint (AAD) Derivation (`cpp/src/adjoint.cpp`)

### 4.1 Forward Pass & Bit-Packed Tape
During the forward backward-induction sweep ($k = N \to 0$), we store continuation values $V_{k,j}$ in a thread-local triangular workspace and record one exercise bit $e_{k,j} \in \{0, 1\}$ per node in a packed `std::vector<std::uint64_t>` bitset of $(N+1)(N+2)/2$ bits ($\approx 62\text{ KB}$ per option at $N = 1{,}000$).

### 4.2 Reverse Sweep ($k = 0 \to N$)
Seed $\bar{V}_{0,0} = 1$ in a 1D layer buffer `adj_cur`, zero parameter adjoints $(\bar{S}^*, \bar{u}, \bar{d}, \bar{p}, \overline{\mathrm{disc}}, \{\bar{P}_k\})$, and walk forward in time $k = 0 \dots N-1$. For every node $(k, j)$ with $w = \bar{V}_{k,j} \neq 0$:

- **Exercised ($e_{k,j} = 1$)**: $V_{k,j} = \phi(S^*_0 M_{k,j} + P_k - K)$ where $M_{k,j} = u^j d^{k-j}$:
  $$\bar{S}^* \mathrel{+}= w\phi M_{k,j}, \quad \bar{P}_k \mathrel{+}= w\phi, \quad \bar{u} \mathrel{+}= w\phi S^*_0 j\frac{M_{k,j}}{u}, \quad \bar{d} \mathrel{+}= w\phi S^*_0 (k-j)\frac{M_{k,j}}{d}$$
- **Continued ($e_{k,j} = 0$)**: $V_{k,j} = \mathrm{disc}\cdot\big(p V_{k+1,j+1} + (1 - p) V_{k+1,j}\big)$:
  $$\overline{\mathrm{disc}} \mathrel{+}= w\big(p V_{k+1,j+1} + (1 - p) V_{k+1,j}\big), \qquad \bar{p} \mathrel{+}= w\,\mathrm{disc}\,\big(V_{k+1,j+1} - V_{k+1,j}\big)$$
  $$\bar{V}_{k+1,j+1} \mathrel{+}= w\,\mathrm{disc}\,p, \qquad \bar{V}_{k+1,j} \mathrel{+}= w\,\mathrm{disc}\,(1 - p)$$

At the terminal layer $k = N$, every in-the-money node ($e_{N,j} = 1$) contributes identically to $\bar{S}^*$, $\bar{u}$, and $\bar{d}$.

### 4.3 Parameter Chain Rule & C++ Gamma
Let $\bar{S}^*_{\mathrm{tot}} = \bar{S}^* + \bar{u}\frac{\partial u}{\partial S^*} + \bar{d}\frac{\partial d}{\partial S^*} + \bar{p}\frac{\partial p}{\partial S^*}$ (for CRR the latter three partials vanish; for Leisen–Reimer they come from $\frac{dh^{-1}}{dz}$). Then:

$$\Delta = \bar{S}^*_{\mathrm{tot}}, \qquad \mathcal{V} = \bar{u}\frac{\partial u}{\partial \sigma} + \bar{d}\frac{\partial d}{\partial \sigma} + \bar{p}\frac{\partial p}{\partial \sigma}$$

$$\frac{\partial V}{\partial D_m} = -\bar{S}^*_{\mathrm{tot}} e^{-r t_m} + \sum_{k:\, t_k < t_m} \bar{P}_k e^{-r(t_m - t_k)}$$

$$\rho = \overline{\mathrm{disc}}\frac{\partial\mathrm{disc}}{\partial r} + \bar{u}\frac{\partial u}{\partial r} + \bar{d}\frac{\partial d}{\partial r} + \bar{p}\frac{\partial p}{\partial r} + \sum_m \!\left(\bar{S}^*_{\mathrm{tot}} t_m D_m e^{-r t_m} - \sum_{k:\, t_k < t_m} \bar{P}_k (t_m - t_k) D_m e^{-r(t_m - t_k)}\right)$$

By Danskin's envelope theorem, first-order derivatives are continuous across the optimal American exercise boundary, yielding `< 1e-10` agreement with PyTorch autodiff and `< 1e-6` agreement with central finite differences in a single reverse pass. Second-order C++ gamma (`adjoint_gamma`) uses a central difference of two adjoint delta passes (explicitly documented as two extra passes).

---

## 5. Implied Volatility Solver & SVI Surface Calibration (`implied_vol.py`, `surface.py`, `calibrate.py`)

- **Safeguarded Newton–Bisection IV solver**: Starts at $\sigma_0 = 30\%$ on bracket $[1\%, 300\%]$ (raised dynamically above the CRR stability floor for negative-$q$ `UNG` options). Each iteration updates $\sigma \leftarrow \sigma - (V(\sigma) - V_{\text{mkt}}) / \mathcal{V}$ using GPU autodiff vega (or C++ AAD vega), falling back to bisection whenever $\mathcal{V} < 10^{-6}$ or the Newton step leaves the bracket. Stops at $|V(\sigma) - V_{\text{mkt}}| < \$0.0005$ or 50 iterations, flagging non-converged contracts.
- **Raw SVI parameterization**: Per expiry slice $T$, total implied variance $w(k) = \sigma_{\mathrm{IV}}(k)^2 T$ against log-forward moneyness $k = \ln(K / F)$ is modeled as:
  $$w(k) = a + b\Big(\rho(k - m) + \sqrt{(k - m)^2 + s^2}\Big)$$
  subject to positivity ($a + bs\sqrt{1-\rho^2} > 0$), Roger Lee wing bounds ($b(1+|\rho|) \le 4$), **Gatheral butterfly no-arbitrage** ($g(k) = (1 - \frac{k w'}{2w})^2 - \frac{(w')^2}{4}(\frac{1}{w} + \frac{1}{4}) + \frac{1}{2}w'' \ge 0$), and **calendar-spread no-arbitrage** ($w(k, T_2) \ge w(k, T_1)$).
- **Direct tree calibration**: `calibrate_svi_slice_torch` minimises vega-weighted squared price errors directly through the differentiable binomial tree (`Adam` for 300 steps followed by `L-BFGS` with strong Wolfe line search), benchmarked against SciPy Nelder–Mead calling C++ `_lattice.price_batch` on the identical objective (`calibrate_svi_slice_nelder_mead_cpp`).

---

## 6. Gas Spread Construction & Data Hygiene (`gas.py`, `data.py`, `forward.py`)

- **Unit conversion & export spread proxy**: Converting Dutch TTF (`EUR/MWh`) to `USD/MMBtu` via $1\text{ MWh} = 3.412\text{ MMBtu}$:
  $$\mathrm{TTF}_{\$/\mathrm{MMBtu}, t} = \frac{\mathrm{TTF}_{\text{€}/\mathrm{MWh}, t} \times \mathrm{EURUSD}_t}{3.412}, \qquad \mathrm{Spread}_t = \mathrm{TTF}_{\$/\mathrm{MMBtu}, t} - m \times \mathrm{HH}_t \quad (m = 1.15)$$
- **Roll-jump filtering**: Combines deterministic first-of-month `> 4σ` outlier removal (`filter_first_of_month_roll_jumps`), exchange-calendar + overnight-gap de-rolling (`detect_futures_roll_days`), roll-invariant Rogers–Satchell (1991) range volatility, and jump-robust Bipower Variation (Barndorff-Nielsen & Shephard, 2004).
- **Put–call parity forwards**: Regresses $C(K) - P(K) = a + b K$ across near-ATM matched pairs to extract implied discount factor $D(T) = -b$ and forward $F(T) = -a/b$, cross-checked against fixed-rate median parity and theoretical $(S - \mathrm{PV}(D)) e^{rT}$ for `LNG` and `SPY`.
