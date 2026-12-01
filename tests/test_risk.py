import numpy as np
from src.risk_engine.simulator import simulate_portfolio_gbm, calculate_var_cvar

def test_cvar_exceeds_var():
    weights = np.array([0.6, 0.4])
    means = np.array([0.08, 0.04])
    cov = np.array([
        [0.04, 0.01],
        [0.01, 0.01],
    ])
    paths = simulate_portfolio_gbm(weights, means, cov, initial_value=100_000, days=21, n_sims=5_000)
    metrics = calculate_var_cvar(paths, confidence_level=0.95)
    assert metrics["cvar"] >= metrics["var"]
    assert paths.shape == (5_000, 22)
