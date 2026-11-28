"""Conjugate models: closed forms vs SciPy, brute-force grids and the chain rule of predictive probabilities."""
import numpy as np
import pytest
from scipy import integrate, stats

from bec.inference.conjugate import (BetaBinomial, DirichletMultinomial, GammaPoisson, NormalInverseGamma,
                                     NormalKnownVariance)
from bec.inference.intervals import equal_tailed, hpd_from_samples, hpd_of_distribution
from bec.inference.regression import NIGRegression


def test_beta_binomial_posterior_matches_grid():
    prior = BetaBinomial(2.0, 3.0)
    post = prior.update(7, 10)
    assert (post.alpha, post.beta) == (9.0, 6.0)
    grid = np.linspace(1e-6, 1 - 1e-6, 20001)
    unnorm = stats.beta.pdf(grid, 2, 3) * grid ** 7 * (1 - grid) ** 3
    w = unnorm / integrate.trapezoid(unnorm, grid)
    assert integrate.trapezoid(grid * w, grid) == pytest.approx(post.mean, abs=1e-6)
    assert post.var == pytest.approx(stats.beta(9, 6).var())


def test_beta_binomial_predictive_and_evidence():
    post = BetaBinomial(1.5, 2.5).update(4, 9)
    k = np.arange(0, 6)
    np.testing.assert_allclose(post.predictive_pmf(k, 5), stats.betabinom.pmf(k, 5, post.alpha, post.beta))
    assert post.predictive_pmf(k, 5).sum() == pytest.approx(1.0)
    # evidence of a sequence = product of one-step-ahead predictive probabilities (chain rule)
    seq = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1]
    prior = BetaBinomial(1.5, 2.5)
    chain, cur = 0.0, prior
    for o in seq:
        p = cur.prob_success()
        chain += np.log(p if o else 1 - p)
        cur = cur.update(o, 1)
    assert prior.log_marginal_likelihood(sum(seq), len(seq), ordered=True) == pytest.approx(chain)
    assert prior.log_marginal_likelihood(7, 10) == pytest.approx(stats.betabinom.logpmf(7, 10, 1.5, 2.5))


def test_normal_known_variance_matches_mvn_evidence_and_grid():
    rng = np.random.default_rng(1)
    x = rng.normal(1.3, 2.0, size=12)
    prior = NormalKnownVariance(0.0, 1.5, sigma=2.0)
    post = prior.update(x)
    cov = 2.0 ** 2 * np.eye(12) + 1.5 ** 2 * np.ones((12, 12))
    assert prior.log_marginal_likelihood(x) == pytest.approx(stats.multivariate_normal(np.zeros(12), cov).logpdf(x))
    grid = np.linspace(-8, 8, 40001)
    lp = stats.norm.logpdf(grid, 0, 1.5) + stats.norm.logpdf(x[:, None], grid, 2.0).sum(axis=0)
    w = np.exp(lp - lp.max())
    w /= integrate.trapezoid(w, grid)
    assert integrate.trapezoid(grid * w, grid) == pytest.approx(post.mean, abs=1e-6)
    # sequential == batch
    seq = prior
    for xi in x:
        seq = seq.update([xi])
    assert seq.mean == pytest.approx(post.mean) and seq.sd == pytest.approx(post.sd)


def test_nig_equals_regression_with_intercept_only():
    rng = np.random.default_rng(2)
    x = rng.standard_t(5, size=30) * 0.7 + 0.2
    nig = NormalInverseGamma(m=0.1, kappa=0.5, a=2.0, b=1.5)
    reg = NIGRegression.prior(1, m0=0.1, v0=1 / 0.5, a0=2.0, b0=1.5)
    X = np.ones((30, 1))
    pn, pr = nig.update(x), reg.update(X, x)
    assert pn.m == pytest.approx(pr.m[0])
    assert pn.b == pytest.approx(pr.b)
    assert nig.log_marginal_likelihood(x) == pytest.approx(reg.log_marginal_likelihood(X, x))
    assert pn.predictive().std() == pytest.approx(float(pr.predictive(np.ones((1, 1))).std()[0]))
    assert pn.predictive().mean() == pytest.approx(float(pr.predictive(np.ones((1, 1))).mean()[0]))


def test_nig_posterior_vs_two_dimensional_grid():
    rng = np.random.default_rng(3)
    x = rng.normal(0.5, 1.2, size=15)
    prior = NormalInverseGamma(0.0, 1.0, 3.0, 2.0)
    post = prior.update(x)
    mu = np.linspace(-3, 4, 701)
    s2 = np.linspace(0.05, 8, 800)
    M, S2 = np.meshgrid(mu, s2, indexing="ij")
    lp = (stats.norm.logpdf(M, 0.0, np.sqrt(S2 / 1.0)) + stats.invgamma.logpdf(S2, 3.0, scale=2.0)
          + stats.norm.logpdf(x[None, None, :], M[..., None], np.sqrt(S2)[..., None]).sum(axis=-1))
    w = np.exp(lp - lp.max())
    w /= w.sum()
    assert (w * M).sum() == pytest.approx(post.m, abs=2e-3)
    assert (w * S2).sum() == pytest.approx(post.sigma2_mean, rel=1e-2)
    # evidence: integrate the same grid
    dmu, ds2 = mu[1] - mu[0], s2[1] - s2[0]
    log_ev_grid = np.log(np.exp(lp - lp.max()).sum() * dmu * ds2) + lp.max()
    assert log_ev_grid == pytest.approx(prior.log_marginal_likelihood(x), abs=2e-2)


def test_gamma_poisson_chain_rule_and_dirichlet():
    counts = [2, 0, 3, 1, 4, 2]
    prior = GammaPoisson(2.0, 1.0)
    cur, chain = prior, 0.0
    for c in counts:
        chain += cur.predictive().logpmf(c)
        cur = cur.update([c])
    assert prior.log_marginal_likelihood(counts) == pytest.approx(chain)
    dm = DirichletMultinomial((2.0, 1.0, 0.5))
    c = [5, 2, 1]
    assert dm.log_marginal_likelihood(c) == pytest.approx(stats.dirichlet_multinomial.logpmf(c, [2.0, 1.0, 0.5], 8))
    post = dm.update(c)
    np.testing.assert_allclose(post.mean, np.array([7, 3, 1.5]) / 11.5)


def test_intervals():
    d = stats.norm(1, 2)
    lo, hi = hpd_of_distribution(d, 0.9)
    np.testing.assert_allclose((lo, hi), d.ppf([0.05, 0.95]), atol=1e-6)
    b = stats.beta(2, 8)
    lo, hi = hpd_of_distribution(b, 0.9)
    elo, ehi = b.ppf([0.05, 0.95])
    assert b.cdf(hi) - b.cdf(lo) == pytest.approx(0.9, abs=1e-8)
    assert hi - lo < ehi - elo
    assert b.pdf(lo) == pytest.approx(b.pdf(hi), rel=1e-3)
    draws = b.rvs(size=200_000, random_state=0)
    slo, shi = hpd_from_samples(draws, 0.9)
    assert slo == pytest.approx(lo, abs=3e-3) and shi == pytest.approx(hi, abs=3e-3)
    np.testing.assert_allclose(equal_tailed(draws, 0.9), [elo, ehi], atol=3e-3)
