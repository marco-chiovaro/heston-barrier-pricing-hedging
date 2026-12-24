# High-Performance Barrier Option Pricing & Dynamic Hedging Engine (C++17 / Python)

A hybrid **C++17 / Python** quantitative finance engine built to price path-dependent **Down-and-In Put Options** (the core building block of *Cash Collect* and *Bonus Cap* Investment Certificates) and simulate **Out-of-Sample Dynamic Delta Hedging** on real Borsa Italiana equities.

The pricing core is written in multi-threaded **C++17** using **OpenMP**, **Xoshiro256\*\*** PRNG, **Antithetic Variates**, and **Common Random Numbers (CRN)**, exposed seamlessly to **Python** via **pybind11** through a unified pipeline (`main.py`) handling market data ingestion, Term Sheet structuring, dynamic hedging, and risk visualization.

---

## Key Features & Desk Workflow

1. **Polymorphic Stochastic Engine (`C++17`):**
   * Supports both **Black-Scholes (Geometric Brownian Motion)** and **Heston Stochastic Volatility** (discretized via the *Full Truncation Euler* scheme with correlated Brownian shocks ρ < 0 to capture equity volatility skew).
   * Thread-safe parallel Monte Carlo simulation via **OpenMP** with deterministic seed management per thread.
2. **Low-Variance Greeks Engine (*Pathwise Bump & Revalue*):**
   * Computes **Price, Delta, Gamma, Vega, and Theta** in a single pass using central finite differences and **Common Random Numbers (CRN)** to eliminate Monte Carlo noise around barrier discontinuities.
3. **End-to-End Market Data, Calibration & Hedging Pipeline (`python/main.py`):**
   * **Market Ingestion & Calibration:** Automatically downloads historical Borsa Italiana equity data via Yahoo Finance (`yfinance`), solves for implied volatility via `scipy.optimize.brentq`, and calibrates model parameters on historical data (`2023–2024`) with zero look-ahead bias.
   * **Term Sheet Structuring:** Prices the contract at issuance (`Jan 2025`) and computes the **Bank Offer Price** (*Theoretical Fair Value + Hedging Cost Reserve + Structuring Margin*).
4. **Daily Re-Pricing & Dynamic Delta Hedging (`2025–2026`):**
   * Re-runs the C++ Monte Carlo pricing and Greeks engine **sequentially day by day ($t, t+1, \dots, T$)** using only observed historical market prices up to day $t$ (zero look-ahead bias), updated time-to-maturity $\tau$, and path-dependent barrier state (*Inactive Barrier* $\rightarrow$ *Irreversible Knock-In* $\rightarrow$ *Active Vanilla Put*).
   * Enforces a **Delta Band** (`0.025`) to contain bid-ask transaction costs, exports the daily execution blotter (`.csv`), and tracks cumulative desk **Net P&L**.

## Mathematical Framework

### Heston Stochastic Volatility Model ($\mathbb{Q}$-Measure)
Under the risk-neutral measure $\mathbb{Q}$, the underlying asset price $S_t$ and its instantaneous variance $v_t$ evolve according to the coupled stochastic differential equations:

$$dS_t = (r - q) S_t \, dt + \sqrt{v_t} \, S_t \, dW_t^S$$

$$dv_t = \kappa (\theta - v_t) \, dt + \xi \sqrt{v_t} \, dW_t^v$$

$$\mathbb{E}\left[dW_t^S \, dW_t^v\right] = \rho \, dt$$

where:
* **$r - q$**: Risk-neutral drift rate (risk-free rate minus continuous dividend yield).
* **$\kappa$**: Mean-reversion speed of the variance process.
* **$\theta$**: Long-run average variance.
* **$\xi$**: Volatility of volatility (*vol-of-vol*).
* **$\rho < 0$**: Instantaneous correlation between spot and variance shocks, capturing the empirical **equity volatility skew** and downside tail risk.


---

## Project Architecture

```text
Progetto_Certificati/
├── include/
│   ├── process.hpp         # Polymorphic StochasticProcess, GBM & HestonProcess
│   ├── payoff.hpp          # CallPayoff & PutPayoff definitions
│   ├── option.hpp          # EuropeanOption, AsianOption & DownAndInPutOption
│   ├── montecarlo.hpp      # MonteCarloPricer, RiskMetrics & RiskSurface structs
│   └── xoshiro256.hpp      # Fast 256-bit PRNG for parallel Monte Carlo paths
├── src/
│   ├── montecarlo.cpp      # OpenMP multi-threaded pricing & CRN Greeks engine
│   └── bindings.cpp        # pybind11 C++/Python interface
├── python/
│   ├── main.py             # Unified pipeline: market data download, Greeks & hedging backtest
|   ├── static_profile.py 
|   ├── live_trader_greeks.py 
│   ├── *.csv               # Exported daily trading blotter (Greeks, orders, Net P&L)
│   └── *.png               # Generated risk profiles & hedging reports
├── compile.sh              # Build script for the shared C++ extension (.so)
├── requirements.txt        # Python dependencies
└── README.md
```

---

## Quantitative Results & Risk Analysis

### 1. Static Risk Profile & Barrier Discontinuity
Evaluating a 2-year **Down-and-In Put** on UniCredit at issuance ($S_0 = K = 34.16€$, Knock-In Barrier $B = 25.62€$) across a hypothetical spot ladder ($\pm 45\%$) under Heston Stochastic Volatility highlights the structural risk challenges faced by an Equity Derivatives desk before any market path unfolds:
* **Gamma Spike:** As the underlying approaches the $25.62€$ barrier from above, Delta drops sharply toward $-0.95$, generating a pronounced **Gamma spike** just above the barrier.
* **Vega Profile:** Volatility sensitivity peaks in the intermediate region ($27€–32€$) where barrier breach uncertainty is highest, directly determining the coupon budget available to the Structuring desk.

![Static Greeks Profile](python/static_greeks_profile.png)

---

### 2. Out-of-Sample Contract Lifecycle: UniCredit (`UCG.MI`, `2025–2026`)
* **Calibration Window:** `2023-01-01` to `2024-12-31` (Zero look-ahead bias)
* **Contract Horizon:** `2025-01-01` to `2026-12-20` (~2 years, standard Italian Certificate maturity)
* **Model:** Heston Stochastic Volatility ($\rho = -0.75, \xi = 0.45, \kappa = 2.0$)

#### Underlying Spot, Delta & Gamma Evolution
As `UCG.MI` rallies steadily away from the $75\%$ Knock-In barrier ($25.62€$), the probability of barrier activation decays toward zero. Consequently, the **Delta hedge ratio** smoothly unwinds from $-0.31$ back to $0.00$, and **Gamma** flattens completely, eliminating rebalancing risk.

![Spot Delta Gamma](python/spot_delta_gamma_heston.png)

#### Vega & Theta Decay
As the option moves deep Out-of-the-Money over time, sensitivity to volatility (**Vega**) drops from ~18 down to $0$, while daily time decay (**Theta**) converges smoothly to $0$ as remaining extrinsic value approaches zero.

![Vega Theta](python/vega_theta_heston.png)

#### Cumulative Dynamic Delta Hedging Net P&L
Accounting for realistic bid-ask transaction costs (`10 bps`), discrete daily rebalancing with a `0.025` Delta Band, and risk-free cash accrual, the desk's cumulative **Net P&L** remains consistently positive throughout the 2-year lifecycle, locking in the expected structuring margin (`+0.88€` $\rightarrow$ `+1.16€`) at expiry.

![Hedging PnL](python/hedging_pnl_heston.png)


### 3. Real-Time Intraday Desk Monitor (`live_trader_greeks.py`)
To replicate a live trading desk workflow, `live_trader_greeks.py` ingests live intraday market quotes and computes instantaneous Fair Value, portfolio Greeks, and Delta-hedging execution signals in **under 0.9 seconds** (`100,000` Heston paths via C++17/OpenMP):

```text
LIVE DESK RISK & HEDGING MONITOR | UCG.MI | Spot: 81.90 € (2026-12-23 16:23)
Option Fair Value : 7.9693 €   (Total Book MtM: 79,692.71 €)
Book Greeks (€)   : Delta = -3,357 sh. | Cash Delta = -274,918 €
=> ACTION SIGNAL  : SELL 1,857 shares of UCG.MI @ ~81.90 €
C++ Engine Time   : 889.9 ms (100,000 Heston paths via C++17/OpenMP)
```


---

## Build & Run Instructions

### Prerequisites
* `g++` with **C++17** and **OpenMP** support (`-O3 -fopenmp -shared -fPIC`)
* Python 3.11+ (install dependencies via `pip install -r requirements.txt`)

### 1. Compile the C++ Engine
```bash
bash compile.sh
```

### 2. Run the Full End-to-End Pipeline
Downloads market data, calibrates parameters, computes static Greeks, runs the 2-year dynamic hedging backtest, and saves all reports and charts inside `python/`:
```bash
python3 python/main.py
```

---

## Author
**Marco Chiovaro** — B.Sc Computer Engineering | M.Sc. Financial Risk and Data Analysis  

