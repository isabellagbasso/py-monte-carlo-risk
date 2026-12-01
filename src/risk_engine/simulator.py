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
    """
    rng = np.random.default_rng(seed)
    n_assets = len(weights)

    chol = np.linalg.cholesky(cov_matrix)
    z = rng.standard_normal((n_sims, days, n_assets))
    correlated_z = z @ chol.T

    dt = 1.0 / 252.0
    variances = np.diag(cov_matrix)
    drift = (mean_returns - 0.5 * variances) * dt
    diffusion = correlated_z * np.sqrt(dt)

    daily_asset_returns = np.exp(drift + diffusion) - 1.0
    portfolio_daily_returns = daily_asset_returns @ weights

    portfolio_paths = np.zeros((n_sims, days + 1))
    portfolio_paths[:, 0] = initial_value
    portfolio_paths[:, 1:] = initial_value * np.cumprod(1.0 + portfolio_daily_returns, axis=1)

    return portfolio_paths

def simulate_portfolio_student_t(
    weights: np.ndarray,
    mean_returns: np.ndarray,
    cov_matrix: np.ndarray,
    df: float = 4.0,
    initial_value: float = 100_000.0,
    days: int = 252,
    n_sims: int = 10_000,
    seed: int = 42,
) -> np.ndarray:
    """
    Simulate correlated fat-tailed portfolio paths using a Multivariate Student-t
    distribution (scale-mixture of normals) to capture tail risk and crash clustering.
    """
    if df <= 2.0:
        raise ValueError("Degrees of freedom (df) must be > 2 for finite variance.")

    rng = np.random.default_rng(seed)
    n_assets = len(weights)

    scale_matrix = cov_matrix * ((df - 2.0) / df)
    chol = np.linalg.cholesky(scale_matrix)

    z = rng.standard_normal((n_sims, days, n_assets)) @ chol.T
    chi2_draws = rng.chisquare(df, size=(n_sims, days, 1)) / df
    t_shocks = z / np.sqrt(chi2_draws)

    dt = 1.0 / 252.0
    variances = np.diag(cov_matrix)
    drift = (mean_returns - 0.5 * variances) * dt
    diffusion = t_shocks * np.sqrt(dt)

    daily_asset_returns = np.exp(drift + diffusion) - 1.0
    portfolio_daily_returns = daily_asset_returns @ weights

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
