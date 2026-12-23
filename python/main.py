import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import montecarlo_cpp as mc
from market_data import get_historical_prices

def run_full_contract_lifecycle(
    ticker: str = "UCG.MI",
    use_heston: bool = True,
    calib_start: str = "2023-01-01",
    calib_end: str = "2024-12-31",
    contract_start: str = "2025-01-01",
    contract_end: str = "2026-12-20",
    barrier_pct: float = 0.75,
    r: float = 0.032,
    tx_cost_bps: float = 0.0010,
    hedging_reserve_pct: float = 0.08,
    bank_margin_pct: float = 0.12,
    sims_init: int = 100_000,
    sims_step: int = 15_000,
):
    # =========================================================================
    # PHASE 1: PRE-CONTRACT CALIBRATION (2023 -> 2024, zero look-ahead bias)
    # =========================================================================
    print(f"[1/4] Calibrating parameters on historical window ({calib_start} -> {calib_end})...")
    hist_calib = get_historical_prices(ticker, calib_start, calib_end)
    log_rets_calib = np.log(hist_calib / hist_calib.shift(1)).dropna()
    sigma_entry = float(log_rets_calib.std() * np.sqrt(252))

    # =========================================================================
    # PHASE 2: CONTRACT ISSUANCE & INITIAL PRICING (January 2025)
    # =========================================================================
    print(f"[2/4] Issuing contract and running initial pricing ({contract_start} -> {contract_end})...")
    prices = get_historical_prices(ticker, contract_start, contract_end)
    dates = prices.index
    n_days = len(prices)
    T_total = n_days / 252.0

    S0 = float(prices.iloc[0])
    K = S0                      # ATM Strike (100%)
    B = S0 * barrier_pct        # Knock-In Barrier at 75%

    if use_heston:
        model = mc.HestonProcess(
            drift=r,
            v0=sigma_entry**2,
            kappa=2.0,
            theta=sigma_entry**2,
            xi=0.45,
            rho=-0.75,
        )
        model_name = "Heston Stochastic Volatility"
    else:
        model = mc.GeometricBrownianMotion(r, volatility=sigma_entry)
        model_name = "Black-Scholes (GBM)"

    put_payoff = mc.PutPayoff(K)
    di_put = mc.DownAndInPutOption(put_payoff, B)

    pricer_init = mc.MonteCarloPricer(sims_init, n_days, T_total)
    init_risk = pricer_init.calculate_all_risks(S0, r, model, di_put)

    # Bank Offer Price Calculation (Structuring Desk)
    fair_value = init_risk.price
    hedging_reserve = fair_value * hedging_reserve_pct
    bank_margin = fair_value * bank_margin_pct
    bank_offer_price = fair_value + hedging_reserve + bank_margin

    print("\n" + "=" * 75)
    print(f"  TERM SHEET & ISSUANCE PRICING ({dates[0].strftime('%Y-%m-%d')}) - {ticker} [{model_name}]")
    print("=" * 75)
    print(f"  Initial Spot Price (S0):      {S0:.2f} €")
    print(f"  Strike Price (K - 100%):      {K:.2f} €")
    print(f"  Knock-In Barrier (B - {barrier_pct:.0%}):   {B:.2f} €")
    print(f"  Contract Maturity:            {n_days} trading days (~{T_total:.2f} years)")
    print(f"  Calibrated Vol (2023-2024):   {sigma_entry:.2%}")
    print("-" * 75)
    print(f"  Theoretical Fair Value (MC):  {fair_value:.2f} €")
    print(f"  + Hedging Cost Reserve:       +{hedging_reserve:.2f} €")
    print(f"  + Structuring Desk Margin:    +{bank_margin:.2f} €")
    print(f"  => BANK OFFER PRICE:          {bank_offer_price:.2f} €")
    print("-" * 75)
    print(f"  INITIAL GREEKS (t=0): Delta={init_risk.delta:.3f} | Gamma={init_risk.gamma:.4f} | "
          f"Vega={init_risk.vega:.2f} | Theta={init_risk.theta:.2f}")
    print("=" * 75 + "\n")

    # =========================================================================
    # PHASE 3: DAILY MONITORING & DYNAMIC HEDGING ORDERS (2025 -> 2026)
    # =========================================================================
    print("[3/4] Running daily monitoring and dynamic hedging simulation on market data...")
    cash_account = bank_offer_price
    shares_held = 0.0
    barrier_breached = False
    breach_date = None

    records = []

    for t_idx in range(n_days):
        S_curr = float(prices.iloc[t_idx])
        days_rem = max(n_days - t_idx, 1)
        tau = days_rem / 252.0

        just_breached = False
        if not barrier_breached and S_curr <= B:
            barrier_breached = True
            breach_date = dates[t_idx]
            just_breached = True

        if t_idx == n_days - 1:
            final_payoff = max(K - S_curr, 0.0) if barrier_breached else 0.0
            close_shares = -shares_held
            tx_cost = abs(close_shares * S_curr) * tx_cost_bps
            cash_account -= (close_shares * S_curr + tx_cost)
            shares_held = 0.0
            final_pnl = cash_account - final_payoff

            records.append({
                "Date": dates[t_idx],
                "Spot": S_curr,
                "Status": "EXPIRY",
                "Delta": 0.0,
                "Gamma": 0.0,
                "Vega": 0.0,
                "Theta": 0.0,
                "Target_Shares": 0.0,
                "Order_Shares": close_shares,
                "Action": "CLOSE ALL (Expiry)",
                "Option_MtM": final_payoff,
                "Tx_Cost": tx_cost,
                "Net_PnL": final_pnl,
            })
            break

        active_opt = mc.EuropeanOption(put_payoff) if barrier_breached else di_put
        pricer_step = mc.MonteCarloPricer(sims_step, days_rem, tau)
        risks = pricer_step.calculate_all_risks(S_curr, r, model, active_opt)

        target_shares = risks.delta
        order_shares = target_shares - shares_held

        # Delta Band (0.025) to avoid micro-trades and reduce transaction costs
        if abs(order_shares) < 0.025:
            order_shares = 0.0
            action = "HOLD (Delta Band)"
        elif order_shares < 0:
            action = f"SELL {abs(order_shares):.3f} sh."
        else:
            action = f"BUY {order_shares:.3f} sh."

        tx_cost = abs(order_shares * S_curr) * tx_cost_bps
        cash_account -= (order_shares * S_curr + tx_cost)
        shares_held += order_shares
        cash_account *= np.exp(r * (1.0 / 252.0))

        net_pnl = cash_account + (shares_held * S_curr) - risks.price

        records.append({
            "Date": dates[t_idx],
            "Spot": S_curr,
            "Status": "KNOCK-IN!" if just_breached else ("ACTIVE (Put)" if barrier_breached else "INACTIVE (Barrier)"),
            "Delta": risks.delta,
            "Gamma": risks.gamma,
            "Vega": risks.vega,
            "Theta": risks.theta,
            "Target_Shares": target_shares,
            "Order_Shares": order_shares,
            "Action": action,
            "Option_MtM": risks.price,
            "Tx_Cost": tx_cost,
            "Net_PnL": net_pnl,
        })

    df = pd.DataFrame(records).set_index("Date")

    # =========================================================================
    # PHASE 4: TRADING BLOTTER TABLE & VISUAL REPORTS (3 SEPARATE CHARTS)
    # =========================================================================
    sample_indices = np.linspace(0, len(df) - 1, 12, dtype=int).tolist()
    if breach_date is not None:
        breach_pos = df.index.get_loc(breach_date)
        if breach_pos not in sample_indices:
            sample_indices.append(breach_pos)
            sample_indices.sort()

    table_cols = ["Spot", "Status", "Delta", "Gamma", "Vega", "Action", "Option_MtM", "Net_PnL"]
    print(f"--- TRADING BLOTTER [{model_name}]: GREEKS EVOLUTION & HEDGING ORDERS ---")
    print(df.iloc[sample_indices][table_cols].to_string(
        formatters={
            "Spot": "{:.2f} €".format,
            "Delta": "{:+.3f}".format,
            "Gamma": "{:.4f}".format,
            "Vega": "{:.2f}".format,
            "Option_MtM": "{:.2f} €".format,
            "Net_PnL": "{:+.2f} €".format,
        }
    ))

    print("\n--- FINAL EXPIRY SUMMARY ---")
    print(f"Pricing Model Used:                     {model_name}")
    print(f"Expected Margin + Reserve at Issuance:  +{hedging_reserve + bank_margin:.2f} €")
    print(f"Total Transaction Costs Paid:           -{df['Tx_Cost'].sum():.2f} €")
    print(f"Final Realized Desk Net P&L:            {df['Net_PnL'].iloc[-1]:+.2f} €")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    tag = "heston" if use_heston else "bs"
    csv_path = os.path.join(base_dir, f"contract_daily_log_{tag}.csv")
    df.to_csv(csv_path)

    # CHART 1: SPOT, DELTA AND GAMMA
    fig1, axes1 = plt.subplots(3, 1, figsize=(12, 9), sharex=True)
    axes1[0].plot(df.index, df["Spot"], label=f"{ticker} Market Spot", color="#1f77b4", lw=1.8)
    axes1[0].axhline(B, color="red", linestyle="--", label=f"Knock-In Barrier ({B:.2f} €)")
    axes1[0].set_ylabel("Price (€)")
    axes1[0].set_title(f"{ticker} [{model_name}]: Underlying Spot, Delta & Gamma")

    axes1[1].plot(df.index, df["Delta"], label="Delta", color="orange", lw=1.8)
    axes1[1].set_ylabel("Delta")

    axes1[2].plot(df.index, df["Gamma"], label="Gamma", color="purple", lw=1.8)
    axes1[2].set_ylabel("Gamma")
    axes1[2].set_xlabel("Date")

    for ax in axes1:
        if breach_date is not None:
            ax.axvline(breach_date, color="black", linestyle=":", alpha=0.85, label="Knock-In Event")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left")

    plt.tight_layout()
    png1_path = os.path.join(base_dir, f"spot_delta_gamma_{tag}.png")
    plt.savefig(png1_path, dpi=200)
    plt.close(fig1)

    # CHART 2: VEGA AND THETA
    fig2, axes2 = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True)
    axes2[0].plot(df.index, df["Vega"], label="Vega", color="green", lw=1.8)
    axes2[0].set_ylabel("Vega")
    axes2[0].set_title(f"{ticker} [{model_name}]: Vega & Theta Evolution")

    axes2[1].plot(df.index, df["Theta"], label="Theta", color="brown", lw=1.8)
    axes2[1].set_ylabel("Theta")
    axes2[1].set_xlabel("Date")

    for ax in axes2:
        if breach_date is not None:
            ax.axvline(breach_date, color="black", linestyle=":", alpha=0.85, label="Knock-In Event")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left")

    plt.tight_layout()
    png2_path = os.path.join(base_dir, f"vega_theta_{tag}.png")
    plt.savefig(png2_path, dpi=200)
    plt.close(fig2)

    # CHART 3: CUMULATIVE HEDGING P&L
    fig3, ax3 = plt.subplots(figsize=(12, 4.5))
    ax3.plot(df.index, df["Net_PnL"], label=f"Cumulative Net P&L ({model_name})", color="teal", lw=2.0)
    ax3.axhline(hedging_reserve + bank_margin, color="gray", linestyle="--", label="Expected Issuance Margin")
    ax3.axhline(0, color="black", linestyle=":", alpha=0.7)
    if breach_date is not None:
        ax3.axvline(breach_date, color="black", linestyle=":", alpha=0.85, label="Knock-In Event")
    ax3.set_title(f"{ticker} [{model_name}]: Dynamic Delta Hedging Net P&L")
    ax3.set_ylabel("Net P&L (€)")
    ax3.set_xlabel("Date")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="upper left")

    plt.tight_layout()
    png3_path = os.path.join(base_dir, f"hedging_pnl_{tag}.png")
    plt.savefig(png3_path, dpi=200)
    plt.close(fig3)

    print(f"\nFiles saved for [{model_name}]:")
    print(f" - CSV: {csv_path}")
    print(f" - PNG: {png1_path}, {png2_path}, {png3_path}")

if __name__ == "__main__":
    run_full_contract_lifecycle(
        ticker="UCG.MI",
        use_heston=True,
        sims_init=250_000,
        sims_step=50_000,
    )