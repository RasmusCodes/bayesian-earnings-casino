"""Diagnostics, model comparison and regression: known answers plus ArviZ / scikit-learn cross-checks."""
import numpy as np
import pytest
from scipy import special, stats

from bec.inference import diagnostics as dg
from bec.inference.compare import compare_elpd, posterior_model_probs, psis_loo, waic
from bec.inference.conjugate import BetaBinomial, NormalKnownVariance
from bec.inference.hierarchical import (beta_binomial_empirical_bayes, beta_binomial_grid_posterior,
                                        normal_empirical_bayes, normal_grid_posterior)
from bec.inference.regression import NIGRegression, laplace_logistic


def ar1(n, rho, rng, chains=4):
    x = np.empty((chains, n))
    x[:, 0] = rng.normal(size=chains) / np.sqrt(1 - rho ** 2)
    for t in range(1, n):
        x[:, t] = rho * x[:, t - 1] + rng.normal(size=chains)
    return x


def test_ess_matches_ar1_theory_and_rhat_flags_bad_chains():
    rng = np.random.default_rng(0)
    rho = 0.8
    x = ar1(5000, rho, rng)
    theory = x.size * (1 - rho) / (1 + rho)
    assert dg.ess(x) == pytest.approx(theory, rel=0.2)
    iid = rng.normal(size=(4, 2000))
    assert dg.ess_bulk(iid) == pytest.approx(8000, rel=0.15)
    assert dg.rhat(iid) < 1.01
    shifted = iid + np.array([[0.0], [0.0], [0.0], [1.0]])
    assert dg.rhat(shifted) > 1.1
    s = dg.summarize(x[..., None], ["x"])
    assert s[0]["ess_bulk"] > 0 and s[0]["rhat"] < 1.02


@pytest.mark.compare
def test_diagnostics_agree_with_arviz():
    pytest.importorskip("arviz")
    from bec.inference.compare_libs import arviz_diagnostics
    rng = np.random.default_rng(1)
    x = ar1(1000, 0.6, rng) + rng.standard_t(3, size=(4, 1000)) * 0.1
    ref = arviz_diagnostics(x)
    assert dg.rhat(x) == pytest.approx(ref["rhat"], rel=1e-6)
    assert dg.ess_bulk(x) == pytest.approx(ref["ess_bulk"], rel=1e-6)
    assert dg.ess_tail(x) == pytest.approx(ref["ess_tail"], rel=1e-6)


def _normal_model_draws(x, sigma, prior, n_draws, rng):
    post = prior.update(x)
    mu = rng.normal(post.mean, post.sd, size=n_draws)
    return stats.norm.logpdf(x[None, :], mu[:, None], sigma)


def test_psis_loo_matches_exact_leave_one_out():
    rng = np.random.default_rng(2)
    sigma = 1.0
    x = rng.normal(0.4, sigma, size=40)
    prior = NormalKnownVariance(0.0, 2.0, sigma)
    ll = _normal_model_draws(x, sigma, prior, 8000, rng)
    loo = psis_loo(ll)
    exact = sum(prior.update(np.delete(x, i)).predictive().logpdf(x[i]) for i in range(x.size))
    assert loo.elpd == pytest.approx(exact, abs=0.15)
    assert loo.k_hat.max() < 0.7
    w = waic(ll)
    assert w.elpd == pytest.approx(exact, abs=0.3)
    assert 0.5 < loo.p_eff < 1.5                      # one parameter


@pytest.mark.compare
def test_psis_loo_agrees_with_arviz():
    pytest.importorskip("arviz")
    from bec.inference.compare_libs import arviz_loo
    rng = np.random.default_rng(3)
    x = rng.standard_t(3, size=60)
    ll = _normal_model_draws(x, 1.0, NormalKnownVariance(0.0, 1.0, 1.0), 4000, rng)
    ref = arviz_loo(ll)
    mine = psis_loo(ll)
    assert mine.elpd == pytest.approx(ref["elpd"], abs=1e-6)
    assert mine.k_hat.max() == pytest.approx(ref["k_max"], abs=1e-6)


def test_bayes_factor_prefers_true_model():
    rng = np.random.default_rng(4)
    # two groups with genuinely different beat rates: separate model should win
    a = (rng.uniform(size=80) < 0.8).astype(int)
    b = (rng.uniform(size=80) < 0.45).astype(int)
    prior = BetaBinomial(1, 1)
    pooled = prior.log_marginal_likelihood(a.sum() + b.sum(), 160, ordered=True)
    separate = prior.log_marginal_likelihood(a.sum(), 80, ordered=True) + prior.log_marginal_likelihood(b.sum(), 80, ordered=True)
    probs = posterior_model_probs([pooled, separate])
    assert probs[1] > 0.95


def test_nig_regression_vague_prior_equals_ols_and_predictive():
    rng = np.random.default_rng(5)
    X = np.column_stack([np.ones(200), rng.normal(size=(200, 2))])
    y = X @ np.array([1.0, 0.5, -0.3]) + rng.normal(0, 0.7, size=200)
    post = NIGRegression.prior(3, v0=1e8, a0=1e-3, b0=1e-3).update(X, y)
    np.testing.assert_allclose(post.m, np.linalg.lstsq(X, y, rcond=None)[0], atol=1e-6)
    beta, s2 = post.sample(100_000, rng)
    x_new = np.array([1.0, 2.0, -1.0])
    sims = beta @ x_new + rng.normal(size=s2.size) * np.sqrt(s2)
    pred = post.predictive(x_new[None, :])
    assert np.std(sims) == pytest.approx(float(pred.std()[0]), rel=0.02)


def test_laplace_logistic_matches_sklearn_map():
    sk = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(6)
    X = np.column_stack([np.ones(500), rng.normal(size=(500, 2))])
    y = (rng.uniform(size=500) < special.expit(X @ np.array([0.7, 1.0, -0.5]))).astype(float)
    lap = laplace_logistic(X, y, prior_sd=1.5)
    clf = sk.LogisticRegression(C=1.5 ** 2, fit_intercept=False, tol=1e-12, max_iter=10_000).fit(X, y)
    np.testing.assert_allclose(lap.mode, clf.coef_[0], atol=1e-5)
    # Laplace evidence vs brute-force 3-D grid around the mode
    g = [np.linspace(m - 6 * s, m + 6 * s, 61) for m, s in zip(lap.mode, np.sqrt(np.diag(lap.cov)))]
    B = np.stack(np.meshgrid(*g, indexing="ij"), axis=-1).reshape(-1, 3)
    eta = X @ B.T
    ll = (y[:, None] * eta - np.logaddexp(0, eta)).sum(0) + stats.norm.logpdf(B, 0, 1.5).sum(1)
    vol = np.prod([gi[1] - gi[0] for gi in g])
    assert lap.log_evidence == pytest.approx(special.logsumexp(ll) + np.log(vol), abs=0.05)


def test_hierarchical_grid_and_empirical_bayes():
    rng = np.random.default_rng(7)
    J, n = 60, 24
    p_true = rng.beta(14, 6, size=J)                 # population mean 0.7, concentration 20
    k = rng.binomial(n, p_true)
    grid = beta_binomial_grid_posterior(k, np.full(J, n))
    eb = beta_binomial_empirical_bayes(k, np.full(J, n))
    assert eb["mean"] == pytest.approx(0.7, abs=0.04)
    pred = grid.predictive_prob()
    raw = k / n
    # partial pooling beats raw frequencies on average (James-Stein effect)
    assert np.mean((pred - p_true) ** 2) < np.mean((raw - p_true) ** 2)
    new = grid.predictive_prob(0, 0)
    assert float(new[0]) == pytest.approx(k.sum() / (J * n), abs=0.02)
    y = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
    s = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])
    ebn = normal_empirical_bayes(y, s)
    assert ebn["tau"] == pytest.approx(0.0, abs=1e-3)        # classic result: the MLE of tau is 0
    gp = normal_grid_posterior(y, s, tau_max=100)
    assert np.all((gp.shrinkage() > 0.3) & (gp.shrinkage() < 1.0))


def test_elpd_comparison_detects_heavy_tails():
    rng = np.random.default_rng(8)
    x = rng.standard_t(2.5, size=300)
    # Normal model vs Student-t model, both with fixed scale/df, posterior over the location only (grid)
    mus = rng.normal(np.median(x), 0.08, size=4000)
    ll_norm = stats.norm.logpdf(x[None, :], mus[:, None], x.std())
    ll_t = stats.t.logpdf(x[None, :], 2.5, mus[:, None], 1.0)
    d = compare_elpd(psis_loo(ll_t), psis_loo(ll_norm))
    assert d["elpd_diff"] > 2 * d["se"]
