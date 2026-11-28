"""Monte Carlo helpers: correlation repair, Cholesky draws, copulas and variance reduction."""
import numpy as np
import pytest
from scipy import stats

from bec.inference.montecarlo import (antithetic_normals, control_variate, correlated_normals, gaussian_copula,
                                      importance_weights, mc_mean, mc_probability, nearest_correlation,
                                      pearson_to_spearman, spearman_to_pearson)


def test_nearest_correlation_repairs_invalid_matrix():
    bad = np.array([[1.0, 0.9, -0.6], [0.9, 1.0, 0.9], [-0.6, 0.9, 1.0]])
    assert np.linalg.eigvalsh(bad).min() < 0
    fixed = nearest_correlation(bad)
    assert np.linalg.eigvalsh(fixed).min() > -1e-10
    np.testing.assert_allclose(np.diag(fixed), 1.0, atol=1e-10)
    good = np.array([[1.0, 0.3], [0.3, 1.0]])
    np.testing.assert_allclose(nearest_correlation(good), good, atol=1e-10)


def test_correlated_normals_and_copula():
    rng = np.random.default_rng(0)
    R = np.array([[1.0, 0.6, -0.3], [0.6, 1.0, 0.2], [-0.3, 0.2, 1.0]])
    z = correlated_normals(200_000, R, rng)
    np.testing.assert_allclose(np.corrcoef(z.T), R, atol=0.01)
    margs = [stats.lognorm(0.4, scale=100.0), stats.beta(20, 30), stats.t(4, loc=0.02, scale=0.01)]
    X, U = gaussian_copula(100_000, R, margs, rng)
    for j, m in enumerate(margs):
        assert stats.kstest(X[:, j], m.cdf).statistic < 0.01
    rho_s = stats.spearmanr(X).statistic
    np.testing.assert_allclose(rho_s, pearson_to_spearman(R), atol=0.01)
    np.testing.assert_allclose(spearman_to_pearson(pearson_to_spearman(0.55)), 0.55)


def test_t_copula_has_more_joint_tail_events():
    rng = np.random.default_rng(1)
    R = np.array([[1.0, 0.5], [0.5, 1.0]])
    m = [stats.norm(), stats.norm()]
    Xg, _ = gaussian_copula(200_000, R, m, rng)
    Xt, _ = gaussian_copula(200_000, R, m, rng, copula="t", df=3)
    q = stats.norm.ppf(0.01)
    joint_g = np.mean((Xg[:, 0] < q) & (Xg[:, 1] < q))
    joint_t = np.mean((Xt[:, 0] < q) & (Xt[:, 1] < q))
    assert joint_t > 1.5 * joint_g


def test_variance_reduction():
    rng = np.random.default_rng(2)
    z = antithetic_normals(10_000, 1, rng)[:, 0]
    assert abs(z.mean()) < 1e-12                      # odd function: antithetic pairs cancel exactly
    u = rng.uniform(size=20_000)
    f = np.exp(u)                                     # E = e - 1
    plain = mc_mean(f)
    cv, beta = control_variate(f, u, 0.5)
    assert cv.se < plain.se / 4
    assert cv.mean == pytest.approx(np.e - 1, abs=4 * cv.se)
    p = mc_probability(u < 0.3)
    assert p.ci()[0] < 0.3 < p.ci()[1]
    x = rng.normal(0, 2, size=50_000)                 # importance sampling N(0,1) from N(0,2)
    w, ess = importance_weights(stats.norm.logpdf(x), stats.norm.logpdf(x, 0, 2))
    assert np.sum(w * x ** 2) == pytest.approx(1.0, abs=0.03)
    assert 0.3 * x.size < ess < x.size
