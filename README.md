# py-monte-carlo-risk

A multi-asset Monte Carlo portfolio risk engine built from scratch in Python using **Cholesky-correlated Geometric Brownian Motion** to quantify **Value at Risk (VaR)** and **Conditional Value at Risk (CVaR / Expected Shortfall)**.

![Monte Carlo Risk Dashboard](data/risk_dashboard.png)

## Key Features
* **Correlated Asset Simulation (`simulator.py`):** Decomposes empirical asset covariance matrices via Cholesky factorization ($L L^T = \Sigma$) to preserve cross-asset correlations across 10,000+ simulated paths.
* **Coherent Tail-Risk Metrics (`simulator.py`):** Computes parametric/empirical **VaR** and **CVaR (Expected Shortfall)** at 95% and 99% confidence levels.
* **Historical ETF Calibration (`visualize.py`):** Pulls 3-year historical daily returns via `yfinance` for a diversified multi-asset portfolio (`40% SPY`, `25% QQQ`, `25% TLT`, `10% GLD`) and renders fan charts alongside terminal P&L tail distributions.
* **Unit Tests (`tests/`):** Automated `pytest` suite verifying matrix shapes and coherent risk axioms ($\text{CVaR} \ge \text{VaR}$).

## Quickstart
```bash
pip install -r requirements.txt
python -m pytest
python -m src.risk_engine.visualize
```
