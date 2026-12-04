"""Guidance-revision maths (section I) against known answers: Dirichlet-multinomial evidence and empirical Bayes,
the ordered logit (likelihood, gradient, stability, recovery, NumPyro), point-in-time counts and the target."""
import numpy as np
import pandas as pd
import pytest
from scipy import optimize, special, stats

from bec.inference.hierarchical import (beta_binomial_empirical_bayes, dirichlet_multinomial_empirical_bayes,
                                        dirichlet_multinomial_log_marginal)
from bec.inference.hmc import check_gradient, run_hmc_chains
from bec.inference.models import ordered_logit
from bec.research import beat_models as BM
from bec.research import guidance_models as GM
from bec.research import metrics as M


def _ordered_data(n, beta, c1, c2, seed):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, len(beta)))
    eta = X @ np.asarray(beta)
    u = rng.uniform(size=n)
    y = np.where(u < special.expit(c1 - eta), 0, np.where(u < special.expit(c2 - eta), 1, 2))
    return X, y


def test_dirichlet_multinomial_evidence_matches_scipy():
    rng = np.random.default_rng(0)
    alpha = np.array([2.5, 4.0, 1.2])
    counts = np.array([rng.multinomial(rng.integers(1, 15), rng.dirichlet(alpha)) for _ in range(30)])
    ours = dirichlet_multinomial_log_marginal(counts, alpha)
    # scipy's pmf counts every ordering of the outcomes (multinomial coefficient); ours is one sequence
    n = counts.sum(axis=1)
    log_coef = special.gammaln(n + 1) - special.gammaln(counts + 1).sum(axis=1)
    ref = sum(stats.dirichlet_multinomial.logpmf(c, alpha, int(c.sum())) for c in counts) - log_coef.sum()
    assert ours == pytest.approx(ref, rel=1e-10)


def test_dirichlet_eb_reduces_to_beta_binomial_and_recovers_alpha():
    rng = np.random.default_rng(1)
    alpha = np.array([3.0, 4.0, 1.5])
    counts = np.array([rng.multinomial(rng.integers(3, 30), rng.dirichlet(alpha)) for _ in range(3000)], dtype=float)
    eb = dirichlet_multinomial_empirical_bayes(counts)
    assert np.allclose(eb["alpha"], alpha, rtol=0.15)
    assert eb["mean"].sum() == pytest.approx(1.0)
    # K = 2 is the beta-binomial
    k, n = counts[:400, 0], counts[:400, :2].sum(axis=1)
    bb = beta_binomial_empirical_bayes(k, n)
    dm = dirichlet_multinomial_empirical_bayes(np.column_stack([k, n - k]))
    assert dm["alpha"] == pytest.approx([bb["alpha"], bb["beta"]], rel=1e-3)


def test_ordered_logit_gradient_probabilities_and_stability():
    X, y = _ordered_data(500, [0.8, -0.5, 0.0], -0.7, 0.9, seed=2)
    f = ordered_logit(X, y)
    rng = np.random.default_rng(3)
    for _ in range(3):
        assert check_gradient(f, rng.normal(size=f.dim) * 0.5) < 1e-5
    P = f.probs(rng.normal(size=(20, f.dim)) * 0.3, X[:50])
    assert np.allclose(P.sum(axis=1), 1.0) and (P >= 0).all()
    # far in the tail both cumulative probabilities round to 1: the naive log(F2 - F1) is -inf, ours is exact
    Xe = np.array([[40.0]])
    fe = ordered_logit(Xe, np.array([1]), beta_sd=1e6, cut_sd=1e6)
    z = np.array([-1.0, 0.0, np.log(0.1)])                      # eta = -40, a1 = c1 - eta = 40, a2 = 40.1
    lp, _ = fe(z)
    a1, delta = 40.0, 0.1
    exact = -np.logaddexp(0, -a1) - np.logaddexp(0, a1 + delta) + np.log(np.expm1(delta))
    prior = -0.5 * (1.0 / 1e12 + np.log(0.1) ** 2)               # beta = -1 (sd 1e6), c1 = 0, u = log 0.1
    assert np.isfinite(lp) and lp == pytest.approx(exact + prior, rel=1e-9)
    assert np.log(max(special.expit(a1 + delta) - special.expit(a1), 1e-300)) < exact - 5


def test_ordered_logit_recovers_parameters():
    beta, c1, c2 = [0.8, -0.5, 0.0], -0.7, 0.9
    X, y = _ordered_data(6000, beta, c1, c2, seed=4)
    f = ordered_logit(X, y)
    r = optimize.minimize(lambda z: tuple(-v for v in f(z)), np.zeros(f.dim), jac=True, method="BFGS")
    assert np.allclose(r.x[:3], beta, atol=0.07)
    assert r.x[3] == pytest.approx(c1, abs=0.07) and r.x[3] + np.exp(r.x[4]) == pytest.approx(c2, abs=0.07)
    draws, res = run_hmc_chains(f, np.zeros(f.dim), n_chains=2, seed=5, n_draws=300, n_warmup=300, path_length=1.5)
    flat = draws.reshape(-1, f.dim)
    assert sum(x.n_divergent for x in res) == 0
    assert np.allclose(flat.mean(axis=0), r.x, atol=4 * flat.std(axis=0).max())


@pytest.mark.compare
def test_ordered_logit_matches_numpyro():
    pytest.importorskip("numpyro")
    from bec.inference.compare_libs import nuts_ordered_logit
    X, y = _ordered_data(800, [0.6, -0.4], -0.5, 1.0, seed=6)
    f = ordered_logit(X, y)
    draws, _ = run_hmc_chains(f, np.zeros(f.dim), n_chains=2, seed=7, n_draws=600, n_warmup=500, path_length=1.5)
    ours = draws.reshape(-1, f.dim)
    s, info = nuts_ordered_logit(X, y, n_warmup=500, n_draws=600, n_chains=1, seed=0)
    ref = np.column_stack([s["beta"].reshape(-1, 2), s["c1"].reshape(-1), s["u"].reshape(-1)])
    sd = ref.std(axis=0)
    assert np.all(np.abs(ours.mean(axis=0) - ref.mean(axis=0)) < 0.25 * sd)
    assert np.allclose(ours.std(axis=0), sd, rtol=0.2)


def _history(seed=8, n_tickers=6, n=80):
    rng = np.random.default_rng(seed)
    ann = pd.to_datetime("2010-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 3000, n)), unit="D")
    h = pd.DataFrame({"ticker": rng.choice([f"T{i}" for i in range(n_tickers)], n), "anndats": ann})
    h["origin"] = h.anndats - pd.Timedelta(days=3)
    h["y"] = rng.integers(0, 3, n)
    return h.sort_values(["anndats", "ticker"]).reset_index(drop=True)


def test_point_in_time_counts_brute_force_and_beat_model_equivalence():
    h = _history()
    Y = GM.one_hot(h.y)
    for hl in (None, 2.0):
        lam = 0.0 if hl is None else np.log(2) / hl
        c, raw = GM.pit_counts(h, Y, h, hl)
        for j in range(len(h)):
            prior = (h.ticker == h.ticker[j]) & (h.anndats < h.origin[j])
            age = (h.anndats[j] - h.anndats[prior]).dt.days.to_numpy() / 365.25
            assert c[j] == pytest.approx((np.exp(-lam * age)[:, None] * Y[prior.to_numpy()]).sum(axis=0), abs=1e-10)
            assert raw[j] == prior.sum()
    # binary special case = the beat models' company_counts
    hb = h.assign(y=(h.y == 2).astype(float))
    k, n, rawb = BM.company_counts(hb, 3.0)
    cb, rawp = GM.pit_counts(hb, np.column_stack([hb.y, 1 - hb.y]), hb, 3.0)
    assert np.allclose(cb[:, 0], k) and np.allclose(cb.sum(axis=1), n) and np.array_equal(rawb, rawp)


def test_revision_target_and_model_shapes():
    ev = pd.DataFrame({
        "ticker": ["A"] * 6, "pends": pd.date_range("2016-03-31", periods=6, freq="QE"),
        "fy_eps_guide_mid": [1.00, 1.004, 1.03, 1.00, 1.00, np.nan],
        "fy_eps_prev_guide_mid": [1.00, 1.00, 1.00, 1.03, np.nan, 1.0]})
    ev["anndats"] = ev.pends + pd.Timedelta(days=30)
    ev["origin"] = ev.anndats - pd.Timedelta(days=3)
    ev["sp500"] = True
    d = GM.revision_sample(ev)
    assert d.y.tolist() == [1, 1, 2, 0]                         # maintain, within half a cent, raise, lower
    c = GM.company_counts3(d, None)
    P2 = GM.predict_g2(c)
    assert np.allclose(P2[0], 1 / 3) and np.allclose(P2.sum(axis=1), 1)
    assert np.allclose(P2[3], [1 / 6, 3 / 6, 2 / 6])            # Dirichlet(1,1,1) + (0 lower, 2 maintain, 1 raise)
    assert np.allclose(GM.predict_g0(d).sum(axis=1), 1)


def test_multiclass_scores():
    P = np.array([[0.2, 0.3, 0.5], [0.6, 0.3, 0.1]])
    y = np.array([2, 0])
    assert M.log_loss_multi(y, P) == pytest.approx([-np.log(0.5), -np.log(0.6)])
    assert M.brier_multi(y, P) == pytest.approx([0.04 + 0.09 + 0.25, 0.16 + 0.09 + 0.01])
    s = M.summarize_multiclass(y, P, GM.CLASSES)
    assert s["accuracy"] == 1.0 and s["share_raise"] == 0.5 and s["mean_p_lower"] == pytest.approx(0.4)
