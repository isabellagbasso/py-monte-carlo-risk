import numpy as np

def simulate_portfolio_gbm(
    weights: np.ndarray,
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    initial_value: float = 100_000.0,
    days: int = 252,
    n_sims: int = 10_000,
    seed: int = 42,
) -> np.ndarray:
    """
    Simulate correlated multi-asset portfolio paths using Geometric Brownian Motion
    and Cholesky decomposition.

    Returns an array of shape (n_sims, days + 1) representing portfolio values.
    """
    rng = np.random.default_rng(seed)
    n_assets = len(weights)

    # Cholesky decomposition to correlate independent standard normal draws
    chol = np.linalg.cholesky(cov_matrix)

    # Generate independent standard normal shocks: shape (n_sims, days, n_assets)
    z = rng.standard_normal((n_sims, days, n_assets))

    # Apply correlation structure: correlated_z = z @ chol.T
    correlated_z = z @ chol.T

    # Daily drift and diffusion under GBM
    dt = 1.0 / 252.0
    variances = np.diag(cov_matrix)
    drift = (mean_returns - 0.5 * variances) * dt
    diffusion = correlated_z * np.sqrt(dt)

    # Simulated daily asset log-returns -> simple returns
    daily_asset_returns = np.exp(drift + diffusion) - 1.0

    # Weighted portfolio daily returns: shape (n_sims, days)
    portfolio_daily_returns = daily_asset_returns @ weights

    # Compound returns into portfolio value paths
    portfolio_paths = np.zeros((n_sims, days + 1))
    portfolio_paths[:, 0] = initial_value
    portfolio_paths[:, 1:] = initial_value * np.cumprod(1.0 + portfolio_daily_returns, axis=1)

    return portfolio_paths

def calculate_var_cvar(
    portfolio_paths: np.ndarray,
    confidence_level: float = 0.95,
) -> dict[str, float]:
    """
    Calculate terminal Value at Risk (VaR) and Conditional VaR (Expected Shortfall)
    as positive dollar losses relative to initial portfolio value.
    """
    initial_value = portfolio_paths[:, 0]
    terminal_values = portfolio_paths[:, -1]
    losses = initial_value - terminal_values

    alpha = 1.0 - confidence_level
    var = float(np.quantile(losses, 1.0 - alpha))
    cvar = float(losses[losses >= var].mean())

    return {
        "confidence": confidence_level,
        "var": var,
        "cvar": cvar,
        "expected_terminal_value": float(terminal_values.mean()),
    }
