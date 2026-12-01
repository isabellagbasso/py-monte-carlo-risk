import numpy as np
from src.risk_engine.simulator import (
    simulate_portfolio_gbm,
    simulate_portfolio_student_t,
    calculate_var_cvar,
)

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

def test_student_t_heavier_tail_than_gaussian():
    weights = np.array([0.6, 0.4])
    means = np.array([0.08, 0.04])
    cov = np.array([
        [0.04, 0.015],
        [0.015, 0.01],
    ])
    gbm_paths = simulate_portfolio_gbm(weights, means, cov, days=252, n_sims=15_000, seed=7)
    t_paths = simulate_portfolio_student_t(weights, means, cov, df=4.0, days=252, n_sims=15_000, seed=7)

    gbm_99 = calculate_var_cvar(gbm_paths, confidence_level=0.99)
    t_99 = calculate_var_cvar(t_paths, confidence_level=0.99)

    assert t_99["cvar"] > gbm_99["cvar"]
