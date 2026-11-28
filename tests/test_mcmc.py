"""MCMC samplers on targets with known answers."""
import numpy as np
import pytest
from scipy import integrate, stats

from bec.inference import diagnostics as dg
from bec.inference import models
from bec.inference.gibbs import gibbs_hierarchical_normal, gibbs_normal, gibbs_t_regression
from bec.inference.hierarchical import normal_grid_posterior
from bec.inference.hmc import check_gradient, ebfmi, hmc, leapfrog, run_hmc_chains
from bec.inference.mh import random_walk_metropolis, run_chains

EIGHT_Y = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
EIGHT_S = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])


def test_random_walk_metropolis_correlated_gaussian():
    mean = np.array([1.0, -2.0])
    cov = np.array([[2.0, 1.2], [1.2, 1.0]])
    lp = models.gaussian(mean, cov)
    draws, res = run_chains(random_walk_metropolis, 4, np.zeros(2), seed=11, logp=lambda x: lp(x)[0],
                            n_draws=4000, n_warmup=2000)
    flat = draws.reshape(-1, 2)
    assert 0.15 < np.mean([r.accept_rate for r in res]) < 0.40
    np.testing.assert_allclose(flat.mean(axis=0), mean, atol=0.12)
    np.testing.assert_allclose(np.cov(flat.T), cov, atol=0.2)
    assert dg.rhat(draws[:, :, 0]) < 1.02


def test_gibbs_normal_matches_grid():
    rng = np.random.default_rng(5)
    x = rng.normal(2.0, 1.5, size=20)
    res = gibbs_normal(x, m0=0.0, s0=3.0, a0=2.0, b0=2.0, n_draws=20_000, rng=rng)
    mu = np.linspace(-3, 7, 501)
    s2 = np.linspace(0.05, 12, 600)
    M, S2 = np.meshgrid(mu, s2, indexing="ij")
    lp = (stats.norm.logpdf(M, 0, 3) + stats.invgamma.logpdf(S2, 2.0, scale=2.0)
          + stats.norm.logpdf(x[None, None, :], M[..., None], np.sqrt(S2)[..., None]).sum(-1))
    w = np.exp(lp - lp.max())
    w /= w.sum()
    assert res.draws["mu"].mean() == pytest.approx((w * M).sum(), abs=0.03)
    assert res.draws["sigma2"].mean() == pytest.approx((w * S2).sum(), rel=0.03)


def test_gibbs_t_regression_recovers_coefficients_under_heavy_tails():
    rng = np.random.default_rng(6)
    n = 1500
    X = np.column_stack([np.ones(n), rng.normal(size=n), rng.normal(size=n)])
    beta = np.array([0.5, 1.0, -2.0])
    y = X @ beta + 0.5 * rng.standard_t(3, size=n)
    res = gibbs_t_regression(X, y, n_draws=1500, rng=rng, n_warmup=500)
    np.testing.assert_allclose(res.draws["beta"].mean(axis=0), beta, atol=0.06)
    assert 2.0 <= np.median(res.draws["nu"]) <= 6.0


def test_gradients_match_finite_differences():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(50, 3))
    y = (rng.uniform(size=50) < 0.5).astype(float)
    g = rng.integers(0, 6, size=50)
    cases = [
        (models.logistic_regression(X, y), rng.normal(size=3)),
        (models.hierarchical_normal_nc(EIGHT_Y, EIGHT_S, tau_prior="halfcauchy"), rng.normal(size=10)),
        (models.hierarchical_normal_centered(EIGHT_Y, EIGHT_S, mu_prior=(0, 10)), rng.normal(size=10)),
        (models.hierarchical_logistic_nc(X, y, g, 6), rng.normal(size=3 + 2 + 6) * 0.5),
        (models.banana(), rng.normal(size=2)),
        (models.funnel(), rng.normal(size=10) * 0.5),
    ]
    for f, x in cases:
        assert check_gradient(f, x) < 1e-5


def test_leapfrog_is_reversible_and_second_order():
    f = models.gaussian(np.zeros(3), np.diag([1.0, 4.0, 0.25]))
    th0 = np.array([0.5, -1.0, 0.2])
    p0 = np.array([0.3, 0.8, -0.5])
    lp0, g0 = f(th0)
    inv_m = np.ones(3)
    th1, p1, lp1, g1, _, ok = leapfrog(th0, p0, g0, 0.1, 20, f, inv_m)
    th2, p2, *_ = leapfrog(th1, -p1, g1, 0.1, 20, f, inv_m)
    np.testing.assert_allclose(th2, th0, atol=1e-10)
    np.testing.assert_allclose(-p2, p0, atol=1e-10)
    errs = []
    for eps in (0.2, 0.1, 0.05):
        n = int(round(2.0 / eps))
        t, p, lp, *_ = leapfrog(th0, p0, g0, eps, n, f, inv_m)
        errs.append(abs((-lp + 0.5 * p @ p) - (-lp0 + 0.5 * p0 @ p0)))
    assert 3.0 < errs[0] / errs[1] < 5.0 and 3.0 < errs[1] / errs[2] < 5.0   # O(eps^2)


def test_hmc_badly_scaled_gaussian():
    sds = np.array([0.01, 0.1, 1.0, 10.0, 100.0])
    f = models.gaussian(np.arange(5.0), np.diag(sds ** 2))
    draws, res = run_hmc_chains(f, np.zeros(5), n_chains=4, seed=3, n_draws=1000, n_warmup=1000)
    flat = draws.reshape(-1, 5)
    assert np.all(np.abs(flat.mean(axis=0) - np.arange(5.0)) < 0.1 * sds)     # ~4 Monte Carlo SEs
    np.testing.assert_allclose(flat.std(axis=0), sds, rtol=0.1)
    np.testing.assert_allclose(res[0].inv_mass, sds ** 2, rtol=0.35)   # adapted mass ~ posterior variances
    for j in range(5):
        assert dg.ess_bulk(draws[:, :, j]) > 1000
    # dual averaging targets 0.8 during warm-up; the averaged final step is a bit smaller, so sampling accepts more
    assert 0.7 < np.mean([r.accept_prob.mean() for r in res]) < 0.97
    assert all(ebfmi(r.energy) > 0.3 for r in res)


def test_hmc_and_gibbs_match_exact_eight_schools():
    grid = normal_grid_posterior(EIGHT_Y, EIGHT_S, tau_prior="uniform", tau_max=150, n_grid=6000)
    exact = grid.sample(200_000, np.random.default_rng(0))
    f = models.hierarchical_normal_nc(EIGHT_Y, EIGHT_S, tau_prior="uniform")
    init = np.zeros(10)
    draws, res = run_hmc_chains(f, init, n_chains=4, seed=21, n_draws=1500, n_warmup=1000, target_accept=0.9)
    post = f.unpack(draws.reshape(-1, 10))
    assert post["mu"].mean() == pytest.approx(exact["mu"].mean(), abs=0.5)
    assert np.median(post["tau"]) == pytest.approx(np.median(exact["tau"]), abs=0.8)
    np.testing.assert_allclose(post["theta"].mean(axis=0), exact["theta"].mean(axis=0), atol=0.8)
    gib = gibbs_hierarchical_normal(EIGHT_Y, EIGHT_S, n_draws=40_000, rng=np.random.default_rng(4))
    assert gib.draws["mu"].mean() == pytest.approx(exact["mu"].mean(), abs=0.5)
    np.testing.assert_allclose(gib.draws["theta"].mean(axis=0), exact["theta"].mean(axis=0), atol=0.8)
    np.testing.assert_allclose(grid.posterior_mean_theta(), exact["theta"].mean(axis=0), atol=0.15)
