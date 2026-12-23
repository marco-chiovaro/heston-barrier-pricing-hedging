# High-Performance Barrier Option Pricing & Dynamic Hedging Engine (C++17 / Python)

[![C++17](https://shields.io)](https://isocpp.org)
[![OpenMP](https://shields.io)](https://openmp.org)
[![Python](https://shields.io)](https://python.org)
[![pybind11](https://shields.io)](https://github.com)

A hybrid **C++17 / Python** quantitative finance engine built to price path-dependent **Down-and-In Put Options** (the core building block of *Cash Collect* and *Bonus Cap* Investment Certificates) and simulate **Out-of-Sample Dynamic Delta Hedging** on real Borsa Italiana equities.

The pricing core is written in multi-threaded **C++17** using **OpenMP**, **Xoshiro256\*\*** PRNG, **Antithetic Variates**, and **Common Random Numbers (CRN)**, exposed seamlessly to **Python** via **pybind11** for market data ingestion, Term Sheet structuring, and risk visualization.

---

## Key Features & Desk Workflow

1. **Polymorphic Stochastic Engine (`C++17`):**
   * Supports both **Black-Scholes (Geometric Brownian Motion)** and **Heston Stochastic Volatility** (discretized via the *Full Truncation Euler* scheme with correlated Brownian shocks ρ < 0 to capture equity volatility skew).
   * Thread-safe parallel Monte Carlo simulation via **OpenMP** with deterministic seed management per thread.
2. **Low-Variance Greeks Engine (*Pathwise Bump & Revalue*):**
   * Computes **Price, Delta, Gamma, Vega, and Theta** in a single pass using central finite differences and **Common Random Numbers (CRN)** to eliminate Monte Carlo noise around barrier discontinuities.
3. **Market Calibration & Term Sheet Structuring (`Python`):**
   * Extracts real market implied volatility via `scipy.optimize.brentq` inversion on live option chains (`market_data.py`).
   * Implements a strict **Out-of-Sample Walk-Forward Pipeline**: calibrates model parameters on historical data (`2023–2024`) with zero look-ahead bias, prices the contract at issuance (`Jan 2025`), and computes the **Bank Offer Price** (*Theoretical Fair Value + Hedging Cost Reserve + Structuring Margin*).
4. **Dynamic Delta Hedging & Trading Blotter (`2025–2026`):**
   * Tracks daily state transitions (*Inactive Barrier* → *Irreversible Knock-In* → *Active Vanilla Put*), enforces a **Delta Band** (`0.025`) to contain bid-ask transaction costs, logs daily `BUY`/`SELL`/`HOLD` execution orders, and tracks cumulative desk **Net P&L**.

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
│   ├── market_data.py      # Yahoo Finance historical data & brentq Implied Vol solver
│   ├── static_profile.py   # Static risk profile (Price, Delta, Gamma, Vega vs. Spot)
│   ├── contract_lifecycle.py # Full Out-of-Sample contract issuance & hedging backtest
│   └── *.png               # Generated risk profiles & hedging reports
├── compile.sh              # Build script for the shared C++ extension (.so)
└── README.md
```

---

## Quantitative Results & Risk Analysis

### 1. Static Risk Profile & Barrier Discontinuity (`static_profile.py`)
Evaluating a 1-year **Down-and-In Put** ($K = 100€$, Knock-In Barrier $B = 75€$) across a spot grid highlights the structural risk challenges faced by an Equity Derivatives desk:
* **Gamma Spike (*Pin Risk*):** As the underlying approaches the $75€$ barrier from above, Delta drops sharply from $-0.15$ toward $-0.95$, generating a pronounced **Gamma spike** just above the barrier.
* **Vega Profile:** Volatility sensitivity peaks in the intermediate region ($80€–95€$) where barrier breach uncertainty is highest, directly determining the coupon budget available to the Structuring desk.

![Static Greeks Profile](python/static_greeks_profile.png)

---

### 2. Out-of-Sample Contract Lifecycle: UniCredit (`UCG.MI`, `2025–2026`)
* **Calibration Window:** `2023-01-01` to `2024-12-31` (Zero look-ahead bias)
* **Contract Horizon:** `2025-01-01` to `2026-12-20` (~2 years, standard Italian Certificate maturity)
* **Model:** Heston Stochastic Volatility ($\rho = -0.75, \xi = 0.45, \kappa = 2.0$)

#### Underlying Spot, Delta & Gamma Evolution
As `UCG.MI` rallies steadily away from the $75\%$ Knock-In barrier, the probability of barrier activation decays toward zero. Consequently, the **Delta hedge ratio** smoothly unwinds from $-0.31$ back to $0.00$, and **Gamma** flattens completely, eliminating rebalancing risk.

![Spot Delta Gamma](python/1_spot_delta_gamma_heston.png)

#### Vega & Theta Decay
As the option moves deep Out-of-the-Money over time, sensitivity to volatility (**Vega**) drops from ~18 down to $0$, while daily time decay (**Theta**) converges smoothly to $0$ as remaining extrinsic value approaches zero.

![Vega Theta](python/2_vega_theta_heston.png)

#### Cumulative Dynamic Delta Hedging Net P&L
Accounting for realistic bid-ask transaction costs (`10 bps`), discrete daily rebalancing with a `0.025` Delta Band, and risk-free cash accrual, the desk's cumulative **Net P&L** remains consistently positive throughout the 2-year lifecycle, locking in the expected structuring margin at expiry.

![Hedging PnL](python/3_hedging_pnl_heston.png)

---

## Build & Run Instructions

### Prerequisites
* `g++` with **C++17** and **OpenMP** support (`-O3 -fopenmp -shared -fPIC`)
* Python 3.11+ with `pybind11`, `numpy`, `pandas`, `scipy`, `matplotlib`, `yfinance`

### 1. Compile the C++ Engine
```bash
bash compile.sh
```

### 2. Generate Static Risk & Greeks Profiles
```bash
python3 python/static_profile.py
```

### 3. Run the Full Out-of-Sample Contract Lifecycle & Hedging Simulation
```bash
python3 python/contract_lifecycle.py
```

---

## Author
**Marco** — M.Sc. Engineering / Quantitative Finance  
*Focus Areas: Derivatives Pricing, Equity Structuring, Dynamic Hedging, C++ / Python Quantitative Development*
