import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib.pyplot as plt
import montecarlo_cpp as mc
from market_data import get_historical_prices


def generate_static_greeks_profile(
    ticker: str = "UCG.MI",
    calib_start: str = "2023-01-01",
    calib_end: str = "2024-12-31",
    issuance_start: str = "2025-01-01",
    issuance_end: str = "2025-01-10",
    barrier_pct: float = 0.75,
    r: float = 0.032,
    T: float = 2.0,
    n_sims: int = 100_000,
):
    # Calibrate historical volatility on pre-issuance window (zero look-ahead bias)
    print(f"[Static Profile] Calibrating {ticker} on {calib_start} -> {calib_end}...")
    hist_calib = get_historical_prices(ticker, calib_start, calib_end)
    log_rets = np.log(hist_calib / hist_calib.shift(1)).dropna()
    sigma_entry = float(log_rets.std() * np.sqrt(252))

    # Fetch issuance spot price at t=0
    issuance_prices = get_historical_prices(ticker, issuance_start, issuance_end)
    S0 = float(issuance_prices.iloc[0])
    issuance_date = issuance_prices.index[0].strftime("%Y-%m-%d")

    K = S0
    B = S0 * barrier_pct
    steps = int(round(T * 252))

    heston = mc.HestonProcess(
        drift=r,
        v0=sigma_entry**2,
        kappa=2.0,
        theta=sigma_entry**2,
        xi=0.45,
        rho=-0.75,
    )
    put_payoff = mc.PutPayoff(K)
    di_put = mc.DownAndInPutOption(put_payoff, B)

    # Hypothetical spot grid around issuance price (-45% to +45%)
    spot_grid = np.linspace(S0 * 0.55, S0 * 1.45, 50)
    maturities = np.full_like(spot_grid, T)

    print(f"[Static Profile] Computing static Greeks surface at t=0 ({issuance_date}, S0={S0:.2f} €)...")
    pricer = mc.MonteCarloPricer(n_sims, steps, T)
    surface = pricer.calculate_all_risks_batch(spot_grid, maturities, r, heston, di_put)

    # Plot 2x2 static sensitivity grid
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    fig.suptitle(
        f"{ticker} Static Risk Profile at Issuance ({issuance_date}) — Heston Down-and-In Put (K={K:.2f} €, B={B:.2f} €)",
        fontsize=12,
        fontweight="bold",
    )

    panels = [
        (axes[0, 0], surface["prices"], "Option Fair Value (€)", "#1f77b4"),
        (axes[0, 1], surface["deltas"], "Delta", "orange"),
        (axes[1, 0], surface["gammas"], "Gamma", "purple"),
        (axes[1, 1], surface["vegas"], "Vega", "green"),
    ]

    for ax, values, ylabel, color in panels:
        ax.plot(spot_grid, values, color=color, lw=2.0)
        ax.axvline(B, color="red", linestyle="--", lw=1.4, label=f"Knock-In Barrier ({B:.2f} €)")
        ax.axvline(S0, color="black", linestyle=":", lw=1.3, label=f"Issuance Spot S0 ({S0:.2f} €)")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=8.5)

    axes[1, 0].set_xlabel("Hypothetical Underlying Spot Price (€)")
    axes[1, 1].set_xlabel("Hypothetical Underlying Spot Price (€)")

    plt.tight_layout()
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static_greeks_profile.png")
    plt.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[Static Profile] Saved chart to {out_path}")


if __name__ == "__main__":
    generate_static_greeks_profile(ticker="UCG.MI")
