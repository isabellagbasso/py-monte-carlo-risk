import os
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
from src.risk_engine.simulator import simulate_portfolio_gbm, calculate_var_cvar

def run_portfolio_risk_analysis(
    tickers: list[str] = ["SPY", "QQQ", "TLT", "GLD"],
    weights: list[float] = [0.40, 0.25, 0.25, 0.10],
    initial_value: float = 100_000.0,
    days: int = 252,
    n_sims: int = 10_000,
    save_path: str = "data/risk_dashboard.png",
):
    """Calibrate GBM parameters from historical ETF data and plot VaR/CVaR dashboard."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    w = np.array(weights, dtype=float)
    assert np.isclose(w.sum(), 1.0), "Portfolio weights must sum to 1.0"

    # 1. Fetch 3 years of historical adjusted close prices
    raw = yf.download(tickers, period="3y", auto_adjust=True, progress=False)["Close"]
    raw = raw[tickers].dropna()

    # 2. Compute annualized log-return mean vector and covariance matrix
    log_returns = np.log(raw / raw.shift(1)).dropna()
    mean_returns = log_returns.mean().to_numpy() * 252.0
    cov_matrix = log_returns.cov().to_numpy() * 252.0

    # 3. Run correlated Monte Carlo simulation
    paths = simulate_portfolio_gbm(
        weights=w,
        mean_returns=mean_returns,
        cov_matrix=cov_matrix,
        initial_value=initial_value,
        days=days,
        n_sims=n_sims,
    )

    var_95 = calculate_var_cvar(paths, confidence_level=0.95)
    var_99 = calculate_var_cvar(paths, confidence_level=0.99)

    print(f"--- 1-Year Portfolio Risk Summary (${initial_value:,.0f} Initial) ---")
    print(f"Expected Terminal Value: ${var_95['expected_terminal_value']:,.2f}")
    print(f"95% VaR:  ${var_95['var']:,.2f} | 95% CVaR: ${var_95['cvar']:,.2f}")
    print(f"99% VaR:  ${var_99['var']:,.2f} | 99% CVaR: ${var_99['cvar']:,.2f}")

    # 4. Build 2-panel risk dashboard
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # Left panel: Simulation paths & percentile confidence bands
    t_axis = np.arange(days + 1)
    ax1.plot(t_axis, paths[:100].T, color="steelblue", alpha=0.08, linewidth=0.8)
    p5, p50, p95 = np.percentile(paths, [5, 50, 95], axis=0)
    ax1.plot(t_axis, p50, color="navy", linewidth=2.2, label="Median Path (50th)")
    ax1.fill_between(t_axis, p5, p95, color="royalblue", alpha=0.2, label="5th–95th Percentile Band")
    ax1.axhline(initial_value, color="black", linestyle="--", linewidth=1, label="Initial Capital")
    ax1.set_title("Monte Carlo Portfolio Paths (10,000 Sims)", fontsize=12)
    ax1.set_xlabel("Trading Days")
    ax1.set_ylabel("Portfolio Value ($)")
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.25)

    # Right panel: Terminal P&L distribution with VaR & CVaR cutoffs
    pnl = paths[:, -1] - initial_value
    ax2.hist(pnl, bins=75, color="slategray", alpha=0.75, density=True, edgecolor="none")
    ax2.axvline(-var_95["var"], color="darkorange", linestyle="--", linewidth=2, label=f"95% VaR (-${var_95['var']:,.0f})")
    ax2.axvline(-var_95["cvar"], color="red", linestyle="-", linewidth=2, label=f"95% CVaR (-${var_95['cvar']:,.0f})")
    ax2.axvline(-var_99["var"], color="darkred", linestyle=":", linewidth=2, label=f"99% VaR (-${var_99['var']:,.0f})")
    ax2.set_title("1-Year Terminal P&L Distribution & Tail Risk", fontsize=12)
    ax2.set_xlabel("Profit / Loss ($)")
    ax2.set_ylabel("Probability Density")
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Saved risk dashboard to {save_path}")

if __name__ == "__main__":
    run_portfolio_risk_analysis()
