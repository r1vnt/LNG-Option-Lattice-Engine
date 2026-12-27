# Methodology: Lattice Pricing, Discrete Dividends, Smooth Max & Adjoint Greeks

## 1. Binomial Tree Schemes

Let $S > 0$ be spot, $K > 0$ strike, $T > 0$ time to expiry, $r$ the continuously compounded risk-free rate, $q$ the continuous carry/dividend yield (negative for contango commodity ETFs such as `UNG`), and $\sigma > 0$ annualised volatility. For $N$ steps with $\Delta t = T/N$, $\mathrm{disc} = e^{-r\Delta t}$, and $g = e^{(r-q)\Delta t}$:

### 1.1 Cox–Ross–Rubinstein (CRR, 1979)

$$u = e^{\sigma\sqrt{\Delta t}}, \qquad d = u^{-1} = e^{-\sigma\sqrt{\Delta t}}, \qquad p = \frac{g - d}{u - d}$$

No-arbitrage requires $0 < p < 1$, equivalent to $\sigma > |r - q|\sqrt{\Delta t}$ — enforced explicitly as a lower bracket floor inside `pricer.implied_vol`.

### 1.2 Leisen–Reimer (1996)

With odd $N$ (even inputs are promoted to $N+1$) and Peizer–Pratt Method 2 inversion:

$$h^{-1}(z; N) = \frac{1}{2} + \frac{\operatorname{sgn}(z)}{2}\sqrt{1 - \exp\!\left[-\left(\frac{z}{N + \frac{1}{3} + \frac{0.1}{N+1}}\right)^2\left(N + \frac{1}{6}\right)\right]}$$

evaluated at $d_1, d_2$ computed from the escrowed spot $S^*$:

$$p = h^{-1}(d_2; N), \qquad p' = h^{-1}(d_1; N), \qquad u = g\,\frac{p'}{p}, \qquad d = g\,\frac{1-p'}{1-p}$$

Leisen–Reimer centers the lattice on strike $K$ and eliminates CRR's even–odd sawtooth oscillation, improving convergence from $O(N^{-1})$ to $O(N^{-2})$.

---

## 2. Escrowed Discrete-Dividend Model

For cash dividends $\{(t_m, D_m)\}$ with $0 < t_m \le T$:

$$\mathrm{PV}_0 = \sum_{0 < t_m \le T} D_m e^{-r t_m}, \qquad S^* = \max(S - \mathrm{PV}_0, 0)$$

At time step $k$ ($t_k = k\Delta t$), the remaining dividend present value is:

$$\mathrm{PV}_{\mathrm{rem}}(t_k) = \sum_{t_k < t_m \le T} D_m e^{-r(t_m - t_k)}$$

Notice the strict inequality $t_k < t_m$: at $t_k < t_m$ the equity is still **cum-dividend**, carrying $S_{k,j} = S^* u^j d^{k-j} + \mathrm{PV}_{\mathrm{rem}}(t_k)$; at $t_k \ge t_m$ the share is **ex-dividend** and $D_m$ drops out.

- **European identity**: At maturity $t_N = T$, $\mathrm{PV}_{\mathrm{rem}}(T) = 0$, so European discrete-dividend options converge identically to Black–Scholes on $S^* = S - \mathrm{PV}_0$.
- **American early exercise**: Backward induction evaluates $V_{k,j} = \max\bigl(\phi(S_{k,j} - K),\, \mathrm{disc}\cdot[p V_{k+1,j+1} + (1-p)V_{k+1,j}]\bigr)$ with $\phi = +1$ (call) or $-1$ (put), in a **single reused 1D `std::vector<double>`** (`cpp/src/tree.cpp`). By Merton's theorem, an American call with $q = 0$ can exercise early **only** immediately prior to an ex-dividend date $t_m$ where $D_m > K(1 - e^{-r(t_{\mathrm{next}} - t_m)})$.

---

## 3. Smooth Max & Differentiable Autograd (`torch_tree.py`, `greeks.py`)

Hard $\max(a, b)$ has a subgradient discontinuity at the exercise boundary and zero second derivative everywhere else. For gradient-based calibration (`Adam -> L-BFGS` through the tree), we provide a numerically stable $C^\infty$ LogSumExp smooth maximum with temperature $\tau > 0$ (`config/model.yaml`, default `1e-3`):

$$\operatorname{smax}_\tau(a, b) = m + \tau \ln\!\left(e^{(a-m)/\tau} + e^{(b-m)/\tau}\right), \qquad m = \max(a, b)$$

To keep $\Gamma = \partial^2 V / \partial S^2$ scale-invariant across underlyings ranging from `UNG` (\$14) to `^SPX` (\$7,400) without blurring prices with large $\tau$, `pricer.greeks.autodiff_greeks` computes first-order $(\Delta, \mathcal{V}, \rho, \partial V/\partial D)$ in a single reverse-mode pass and evaluates $\Gamma = \frac{\Delta(S+h) - \Delta(S-h)}{2h}$ with $h = 0.01 S$.

For large GPU autodiff batches, `benchmarks/bench_memory.py` segments the $N$ backward steps into $\lceil\sqrt{N}\rceil$ `torch.utils.checkpoint` blocks, cutting peak activation VRAM from $O(BN^2)$ to $O(BN\sqrt{N})$.

---

## 4. Hand-Written C++ Reverse-Mode Adjoint (AAD) Derivation (`cpp/src/adjoint.cpp`)

### Forward Pass
Compute $(u, d, p, \mathrm{disc}, S^*, \{P_k\})$ and store the triangular node values $V_{k,j}$ and 1-byte exercise flags $e_{k,j} \in \{0, 1\}$ in a thread-local `AdjointWorkspace` (zero heap allocations inside OpenMP batch loops).

### Reverse Sweep ($k = 0 \to N$)
Initialize $\bar{V}_{0,0} = 1$ in a 1D buffer `adj_cur`, and zero accumulators $(\bar{S}^*, \bar{u}, \bar{d}, \bar{p}, \overline{\mathrm{disc}}, \{\bar{P}_k\})$. For each node $(k, j)$ with weight $w = \bar{V}_{k,j} \neq 0$:

- **If exercised ($e_{k,j} = 1$)**: $V_{k,j} = \phi(S^* M_{k,j} + P_k - K)$ where $M_{k,j} = u^j d^{k-j}$, giving:
  $$\bar{S}^* \mathrel{+}= w\phi M_{k,j}, \quad \bar{P}_k \mathrel{+}= w\phi, \quad \bar{u} \mathrel{+}= w\phi S^* j \frac{M_{k,j}}{u}, \quad \bar{d} \mathrel{+}= w\phi S^* (k-j) \frac{M_{k,j}}{d}$$
- **If continued ($e_{k,j} = 0$)**: $V_{k,j} = \mathrm{disc}\cdot(p V_{k+1,j+1} + (1-p)V_{k+1,j})$, giving:
  $$\overline{\mathrm{disc}} \mathrel{+}= w\,(p V_{k+1,j+1} + (1-p)V_{k+1,j}), \qquad \bar{p} \mathrel{+}= w\,\mathrm{disc}\,(V_{k+1,j+1} - V_{k+1,j})$$
  $$\bar{V}_{k+1,j+1} \mathrel{+}= w\,\mathrm{disc}\,p, \qquad \bar{V}_{k+1,j} \mathrel{+}= w\,\mathrm{disc}\,(1-p)$$

### Parameter Chain Rule (Including Dividend Discounting in $\rho$)
Let $\bar{S}^*_{\mathrm{tot}} = \bar{S}^* + \bar{u}\frac{\partial u}{\partial S^*} + \bar{d}\frac{\partial d}{\partial S^*} + \bar{p}\frac{\partial p}{\partial S^*}$ (for CRR the last three partials vanish; for Leisen–Reimer they are computed analytically from $\frac{dh^{-1}}{dz}$). Then:

$$\Delta = \bar{S}^*_{\mathrm{tot}}, \qquad \mathcal{V} = \bar{u}\frac{\partial u}{\partial \sigma} + \bar{d}\frac{\partial d}{\partial \sigma} + \bar{p}\frac{\partial p}{\partial \sigma}$$

$$\frac{\partial V}{\partial D_m} = -\bar{S}^*_{\mathrm{tot}} e^{-r t_m} + \sum_{k:\, t_k < t_m} \bar{P}_k e^{-r(t_m - t_k)}$$

$$\rho = \overline{\mathrm{disc}}\frac{\partial\mathrm{disc}}{\partial r} + \bar{u}\frac{\partial u}{\partial r} + \bar{d}\frac{\partial d}{\partial r} + \bar{p}\frac{\partial p}{\partial r} + \sum_{m} \left(\bar{S}^*_{\mathrm{tot}} t_m D_m e^{-r t_m} - \sum_{k:\,t_k < t_m} \bar{P}_k (t_m - t_k) D_m e^{-r(t_m - t_k)}\right)$$

By Danskin's envelope theorem, first-order sensitivities across the optimal American exercise boundary are continuous, so hard exercise flags match central finite differences in a single reverse sweep.

---

## 5. Market Data Hygiene & Surface Calibration

- **TTF conversion & export spread proxy**: $\mathrm{TTF}_{\$/\mathrm{MMBtu}} = \frac{\mathrm{TTF}_{\text{€}/\mathrm{MWh}} \times \mathrm{EURUSD}}{3.412}$ and $\mathrm{Spread}_t = \mathrm{TTF}_{\$/\mathrm{MMBtu},t} - m \times \mathrm{HH}_t$ ($m = 1.15$).
- **Futures roll-day volatility**: Combines deterministic exchange expiry windows (`NG=F` `td_from_eom == 1`, `TTF=F` month-end) + overnight-gap-to-intraday-range ratios to replace roll-day gaps with variance-scaled intraday returns $\sqrt{\kappa} r_t^{\mathrm{oc}}$, cross-checked against roll-invariant Rogers–Satchell (1991) range vol and jump-robust Bipower Variation (Barndorff-Nielsen & Shephard, 2004).
- **Option quote hygiene**: Spot-drift bracketing (`spot_before` / `spot_after`), Merton bounds, strike monotonicity on bounds-passing quotes, European/American put–call parity box checks, independent Black-76 IV inversion, and tiered freshness (`tier_1_fresh`, `tier_2_live_nbbo`, `tier_3_stale_or_invalid`).
- **SVI surface**: Raw SVI $w(k) = a + b(\rho(k-m) + \sqrt{(k-m)^2 + \sigma^2})$ fitted per expiry with positivity, Roger Lee wing ($b(1+|\rho|) \le 4$), Gatheral butterfly ($g(k) \ge 0$), and calendar-spread ($w(k, T_2) \ge w(k, T_1)$) penalties.
