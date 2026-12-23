import os
import sys
import time
import math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import yfinance as yf
import montecarlo_cpp as mc


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def bs_implied_vol(price: float, S: float, K: float, T: float, r: float, is_call: bool = True) -> float:
  
    if price <= 0.0 or T <= 0.0 or S <= 0.0 or K <= 0.0:
        return np.nan
    sigma = 0.30
    for _ in range(50):
        d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
        d2 = d1 - sigma * math.sqrt(T)
        if is_call:
            model_px = S * _norm_cdf(d1) - K * math.exp(-r * T) * _norm_cdf(d2)
        else:
            model_px = K * math.exp(-r * T) * _norm_cdf(-d2) - S * _norm_cdf(-d1)
        vega = S * _norm_pdf(d1) * math.sqrt(T)
        if vega < 1e-8:
            break
        diff = model_px - price
        if abs(diff) < 1e-6:
            return sigma
        sigma = max(1e-4, min(5.0, sigma - diff / vega))
    return sigma


def fetch_live_market_snapshot(ticker: str, r: float = 0.032):
  
    tk = yf.Ticker(ticker)

    intraday = tk.history(period="5d", interval="1m")
    if not intraday.empty:
        spot_live = float(intraday["Close"].iloc[-1])
        last_ts = intraday.index[-1].strftime("%Y-%m-%d %H:%M")
    else:
        daily = tk.history(period="5d", interval="1d")
        spot_live = float(daily["Close"].iloc[-1])
        last_ts = daily.index[-1].strftime("%Y-%m-%d EOD")

    try:
        expiries = tk.options
        if not expiries:
            raise ValueError("No option expiries available")

        target_expiry = expiries[min(1, len(expiries) - 1)]
        chain = tk.option_chain(target_expiry).calls
        chain = chain[(chain["lastPrice"] > 0) & (chain["strike"] > 0)].copy()
        if chain.empty:
            raise ValueError("Empty option chain")

        atm_row = chain.iloc[(chain["strike"] - spot_live).abs().argsort()[:1]].iloc[0]
        K_atm = float(atm_row["strike"])
        px_atm = float(atm_row["lastPrice"])
        days_exp = max((np.datetime64(target_expiry) - np.datetime64("today")).astype(int), 7)
        T_exp = days_exp / 365.0

        sigma_live = bs_implied_vol(px_atm, spot_live, K_atm, T_exp, r, is_call=True)
        if np.isnan(sigma_live) or not (0.05 <= sigma_live <= 2.0):
            raise ValueError("Implied vol out of bounds")
        vol_source = f"Live Option Chain IV (Expiry {target_expiry})"
    except Exception:
        hist_1y = tk.history(period="1y", interval="1d")["Close"].dropna()
        log_rets = np.log(hist_1y / hist_1y.shift(1)).dropna()
        sigma_live = float(log_rets.std() * np.sqrt(252))
        vol_source = "1Y Realized Rolling Volatility "

    return spot_live, last_ts, sigma_live, vol_source


def run_live_desk_monitor(
    ticker: str = "UCG.MI",
    barrier_pct: float = 0.75,
    barrier_already_hit: bool = False,
    days_to_maturity: int = 252,
    notional_certificates: int = 10_000,
    current_stock_inventory: int = -1_500,
    delta_band: float = 0.025,
    r: float = 0.032,
    n_sims: int = 100_000,
):
    t_start = time.perf_counter()

    spot_live, last_ts, sigma_live, vol_source = fetch_live_market_snapshot(ticker, r)

    strike = spot_live
    barrier = spot_live * barrier_pct
    T = max(days_to_maturity / 252.0, 1e-4)
    steps = max(days_to_maturity, 1)

    heston = mc.HestonProcess(
        drift=r,
        v0=sigma_live**2,
        kappa=2.0,
        theta=sigma_live**2,
        xi=0.45,
        rho=-0.75,
    )
    put_payoff = mc.PutPayoff(strike)

    if barrier_already_hit or spot_live <= barrier:
        option = mc.EuropeanOption(put_payoff)
        status = "ACTIVE (Knock-In Triggered -> Vanilla Put)"
    else:
        option = mc.DownAndInPutOption(put_payoff, barrier)
        status = f"INACTIVE (Buffer to Barrier: {(spot_live / barrier - 1):.2%})"

    t_cpp_start = time.perf_counter()
    pricer = mc.MonteCarloPricer(n_sims, steps, T)
    metrics = pricer.calculate_all_risks(spot_live, r, heston, option)
    cpp_ms = (time.perf_counter() - t_cpp_start) * 1000.0

    target_inventory = int(round(metrics.delta * notional_certificates))
    hedge_diff = target_inventory - current_stock_inventory
    band_threshold = int(round(delta_band * notional_certificates))

    if abs(hedge_diff) > band_threshold:
        side = "BUY" if hedge_diff > 0 else "SELL"
        order_str = f"{side} {abs(hedge_diff):,} shares of {ticker} @ ~{spot_live:.2f} €"
    else:
        order_str = f"HOLD (Within +/- {band_threshold:,} sh. Delta Band)"

    total_ms = (time.perf_counter() - t_start) * 1000.0

    print("-" * 80)
    print(f" LIVE DESK RISK & HEDGING MONITOR | {ticker} | Spot: {spot_live:.2f} € ({last_ts})")
    print("-" * 80)
    print(f" Volatility Source : {vol_source} -> {sigma_live:.2%}")
    print(f" Contract Status   : {status}")
    print(f" Auto-Set Terms    : ATM Strike K = {strike:.2f} € | 75% Barrier B = {barrier:.2f} € | TTM = {days_to_maturity}d")
    print(f" Book Size         : Short {notional_certificates:,} Certificates (1:1 multiplier)")
    print("-" * 80)
    print(f" Option Fair Value : {metrics.price:.4f} €   (Total Book MtM: {metrics.price * notional_certificates:,.2f} €)")
    print(f" Unit Greeks       : Delta = {metrics.delta:+.4f} | Gamma = {metrics.gamma:+.4f} | Vega = {metrics.vega:+.2f} | Theta = {metrics.theta:+.2f}")
    print(f" Book Greeks (€)   : Delta = {metrics.delta * notional_certificates:+,.0f} sh. | Cash Delta = {metrics.delta * notional_certificates * spot_live:+,.0f} €")
    print("-" * 80)
    print(f" Current Inventory : {current_stock_inventory:+,} shares")
    print(f" Target Inventory  : {target_inventory:+,} shares")
    print(f" => ACTION SIGNAL  : {order_str}")
    print(f" C++ Engine Time   : {cpp_ms:.1f} ms ({n_sims:,} Heston paths via C++17/OpenMP)")
    print(f" Total Latency     : {total_ms:.1f} ms (including live market data fetch)")
    print("-" * 80)


if __name__ == "__main__":
    run_live_desk_monitor(ticker="UCG.MI")
