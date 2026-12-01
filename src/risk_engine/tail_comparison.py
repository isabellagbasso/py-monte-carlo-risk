import os
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from src.risk_engine.simulator import (
    simulate_portfolio_gbm,
    simulate_portfolio_student_t,
    calculate_var_cvar,
)

def compare_gaussian_vs_student_t(
    tickers: list[str] = ["SPY", "QQQ", "TLT", "GLD"],
    weights: list[float] = [0.40, 0.25, 0.25, 0.10],
    df: float = 4.0,
    initial_value: float = 100_000.0,
    days: int = 252,
    n_sims: int = 20_000,
    save_path: str = "data/tail_comparison.png",
):
    """Compare Gaussian GBM vs. Fat-Tailed Student-t (df=4) terminal loss distributions."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    w = np.array(weights, dtype=float)

    raw = yf.download(tickers, period="3y", auto_adjust=True, progress=False)["Close"][tickers].dropna()
    log_returns = np.log(raw / raw.shift(1)).dropna()
    mean_returns = log_returns.mean().to_numpy() * 252.0
    cov_matrix = log_returns.cov().to_numpy() * 252.0

    gbm_paths = simulate_portfolio_gbm(w, mean_returns, cov_matrix, initial_value, days, n_sims)
    t_paths = simulate_portfolio_student_t(w, mean_returns, cov_matrix, df, initial_value, days, n_sims)

    gbm_99 = calculate_var_cvar(gbm_paths, 0.99)
    t_99 = calculate_var_cvar(t_paths, 0.99)

    print(f"Gaussian GBM 99% VaR: ${gbm_99['var']:,.2f} | 99% CVaR: ${gbm_99['cvar']:,.2f}")
    print(f"Student-t    99% VaR: ${t_99['var']:,.2f} | 99% CVaR: ${t_99['cvar']:,.2f}")
    print(f"Tail Risk Underestimation (CVaR Diff): +${t_99['cvar'] - gbm_99['cvar']:,.2f}")

    gbm_pnl = gbm_paths[:, -1] - initial_value
    t_pnl = t_paths[:, -1] - initial_value

    plt.figure(figsize=(10, 5.5))
    bins = np.linspace(min(t_pnl.min(), gbm_pnl.min()), max(t_pnl.max(), gbm_pnl.max()), 90)
    plt.hist(gbm_pnl, bins=bins, density=True, alpha=0.55, color="steelblue", label="Gaussian GBM")
    plt.hist(t_pnl, bins=bins, density=True, alpha=0.50, color="crimson", label=f"Student-t (df={df:.0f}) Fat Tails")

    plt.axvline(-gbm_99["cvar"], color="navy", linestyle="--", linewidth=2, label=f"GBM 99% CVaR (-${gbm_99['cvar']:,.0f})")
    plt.axvline(-t_99["cvar"], color="darkred", linestyle="-", linewidth=2, label=f"Student-t 99% CVaR (-${t_99['cvar']:,.0f})")

    plt.title("Model Risk: Gaussian GBM vs. Fat-Tailed Student-t 1-Year P&L", fontsize=12)
    plt.xlabel("Terminal Profit / Loss ($)")
    plt.ylabel("Probability Density")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Saved tail comparison chart to {save_path}")

if __name__ == "__main__":
    compare_gaussian_vs_student_t()
