"""Sections E (how prices react) and F (do the forecasts improve decisions?) on synthetic panels with planted answers."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from bec.data.synthetic import synthetic_panel, true_surprise_quantiles
from bec.reaction.model import REACTION_FEATURES, ReactionModel, fit_reaction, reaction_features
from bec.research import decision as D
from bec.research import surprise_models as SM
from bec.research.demo import reaction_demo


def test_market_option_changes_only_what_the_return_reacts_to():
    a, truth = synthetic_panel(n_companies=40, n_quarters=20, seed=2)
    b, _ = synthetic_panel(n_companies=40, n_quarters=20, seed=2, market="priced")
    pd.testing.assert_frame_equal(a, synthetic_panel(n_companies=40, n_quarters=20, seed=2, market="naive")[0])
    for col in ("anndats", "eps_surp_price", "rev_surp_pct"):
        pd.testing.assert_series_equal(a[col], b[col])                       # the same events ...
    c0, bp, bn, br = truth["reaction"]
    mu = a.ticker.map(dict(zip(truth["tickers"], truth["mu_i"]))).to_numpy()
    e, s = a.eps_surp_price.to_numpy(), a.rev_surp_pct.to_numpy()

    def g(x, y):
        return c0 + bp * np.maximum(x, 0) + bn * np.minimum(x, 0) + br * y

    np.testing.assert_allclose(a.car_0_1 - g(e, s), b.car_0_1 - g(e - 0.25 * mu, s - mu), atol=1e-12)   # ... and noise
    with pytest.raises(ValueError):
        synthetic_panel(n_companies=5, n_quarters=4, market="clueless")


def test_true_predictive_quantiles_are_calibrated_and_carry_the_dependence():
    ev, truth = synthetic_panel(n_companies=150, n_quarters=40, seed=3, drift_per_year=0.004)
    L = np.asarray(SM.QF_LEVELS)
    q = true_surprise_quantiles(ev, truth, L, n_mc=200_000)
    pit = {}
    for key, col in (("rev", "rev_surp_pct"), ("eps", "eps_surp_price")):
        pit[key] = np.array([np.interp(v, row, L) for v, row in zip(ev[col].to_numpy(), q[key])])
        share = np.histogram(pit[key], bins=10, range=(0, 1))[0] / pit[key].size
        assert np.abs(share - 0.1).max() < 0.02, key                        # uniform PIT: calibrated, drift included
    # each PIT is a monotone transform of that event's surprise, so their rank correlation is the copula's
    assert stats.spearmanr(pit["eps"], pit["rev"]).statistic == pytest.approx(q["rank_corr"], abs=0.04)


@pytest.fixture(scope="module")
def light_tailed():
    """Light-tailed surprises (nu = 30): clipping the features at their 1st/99th percentiles then biases the slopes
    by much less than their posterior spread (tutorial chapter 11 measures the bias)."""
    ev, truth = synthetic_panel(n_companies=120, seed=4, nu=30.0)
    X, y = reaction_features(ev), ev.car_0_1.to_numpy()
    yr = ev.anndats.dt.year.to_numpy()
    return truth, X, y, yr <= 2018, yr >= 2019


def test_student_t_reaction_model_recovers_the_planted_response(light_tailed):
    truth, X, y, tr, te = light_tailed
    r2 = fit_reaction(X[tr], y[tr], kind="t", seed=1, n_draws=800, n_warmup=400)
    B = r2.draws["beta"]
    c0, bp, bn, br = truth["reaction"]
    for col, planted in (("eps_pos", bp), ("eps_neg", bn), ("rev_pos", br), ("rev_neg", br)):
        b = B[:, list(X.columns).index(col)]
        assert abs(b.mean() - planted) < 3 * b.std(), col
    assert 3.0 <= np.median(r2.draws["nu"]) <= 7.0                           # the return noise is 0.04 t(4)
    assert r2.residual_scale()[0] == pytest.approx(0.04, rel=0.15)
    r1 = fit_reaction(X[tr], y[tr], kind="normal")
    assert r2.logpdf(X[te], y[te]).mean() > r1.logpdf(X[te], y[te]).mean()   # t errors win out of sample (H6)
    sse = ((y[te] - r2.predict_mean(X[te])) ** 2).sum()
    assert sse < ((y[te] - y[tr].mean()) ** 2).sum()                         # positive out-of-sample R^2 (H7)


def _hand_model(beta: dict, scale: float = 0.01, nu: float = 10.0) -> ReactionModel:
    """A normal reaction model with chosen coefficients, no clipping, residual scale ``scale`` and ``nu`` dof."""
    cols = list(REACTION_FEATURES)
    post = SimpleNamespace(m=np.array([beta.get(c, 0.0) for c in cols]), a=nu / 2.0, b=nu / 2.0 * scale ** 2)
    return ReactionModel("normal", pd.Series(-np.inf, index=cols), pd.Series(np.inf, index=cols),
                         pd.Series(1.0, index=cols), posterior=post)


def test_expected_reaction_integrates_an_asymmetric_response():
    """For g(s) = b+ max(s, 0) + b- min(s, 0) and s ~ N(0, sd^2): E[g] = (b+ - b-) sd / sqrt(2 pi), while the plug-in
    g(E[s]) is zero. That Jensen gap is what separates F2 from F1."""
    bp, bn = 3.0, 1.0
    model = _hand_model({"eps_pos": bp, "eps_neg": bn})
    L = np.asarray(SM.QF_LEVELS)
    sd = np.array([0.002, 0.005, 0.01])
    nan = np.full((sd.size, L.size), np.nan)
    qf = {"eps": sd[:, None] * stats.norm.ppf(L)[None, :], "rev": nan, "gm": nan}
    base = pd.DataFrame(0.0, index=range(sd.size), columns=list(REACTION_FEATURES))
    sim = D.simulate_expected_reactions(base, qf, L, np.eye(3), ["eps", "rev", "gm"], model, np.random.default_rng(0),
                                        n=40_000)
    mean_g = (bp - bn) * sd / np.sqrt(2 * np.pi)
    np.testing.assert_allclose(sim.exp_ret, mean_g, rtol=0.06)
    np.testing.assert_allclose(sim.plugin_ret, 0.0, atol=1e-12)
    var_g = (bp ** 2 + bn ** 2) / 2 * sd ** 2 - mean_g ** 2
    np.testing.assert_allclose(sim.pred_var, var_g + 0.01 ** 2 * 10 / 8, rtol=0.06)   # + residual t variance


def test_positions_trade_only_past_costs_and_cap_the_kelly_fraction():
    sim = pd.DataFrame({"exp_ret": [0.010, -0.004, 0.0005, 0.03], "pred_var": [0.004, 0.004, 0.004, 0.001],
                        "plugin_ret": [0.008, -0.0001, 0.003, 0.02]})
    p = D.positions(sim, np.full(4, 0.002))
    np.testing.assert_array_equal(p["F0"], 1.0)
    np.testing.assert_array_equal(p["F1"], [1.0, 0.0, 1.0, 1.0])               # |plug-in| must beat the cost
    np.testing.assert_allclose(p["F2"], [0.625, -0.25, 0.0, 1.0])             # 0.25 E[r] / var, capped at one unit


def test_daily_book_averages_by_reaction_day_and_rolls_late_announcements():
    ev = pd.DataFrame({"anndats": pd.to_datetime(["2024-03-04", "2024-03-04", "2024-03-05", "2024-03-05"]),
                       "day0_offset": [0.0, 0.0, 0.0, 1.0]})
    pos, ret, cost = np.array([1.0, -0.5, 1.0, 1.0]), np.array([0.02, 0.01, -0.01, 0.03]), np.full(4, 0.001)
    book = D.daily_book(ev, pos, ret, cost, "2024-02-01", "2024-03-29")
    assert book[pd.Timestamp("2024-03-04")] == pytest.approx((0.019 - 0.0055) / 2)   # net returns, averaged per day
    assert book[pd.Timestamp("2024-03-05")] == pytest.approx(-0.011)
    assert book[pd.Timestamp("2024-03-06")] == pytest.approx(0.029)                  # after the close: next day
    assert book[pd.Timestamp("2024-03-07")] == 0.0 and len(book) == len(pd.bdate_range("2024-02-01", "2024-03-29"))
    st = D.strategy_stats(book, pos, pos * ret - np.abs(pos) * cost, pos * ret)
    assert st["n_trades"] == 4 and st["hit_rate"] == pytest.approx(0.5)


def test_decision_finds_an_edge_only_when_the_market_ignores_the_forecast():
    r = reaction_demo(companies=120, seed=5, n_draws=600, n_boot=400)
    naive, priced = r["markets"]["naive"]["decision"], r["markets"]["priced"]["decision"]
    s_n, s_p = naive["slope_realised_on_expected"], priced["slope_realised_on_expected"]
    assert 0.6 < s_n["estimate"] < 1.4 and s_n["lo"] > 0.3                    # expected returns come true
    assert naive["strategies"]["F2"]["nw_t"] > 2.0
    assert abs(s_p["estimate"]) < 0.5                                         # nothing to forecast once it is priced
    assert all(priced["strategies"][k]["nw_t"] < 2.0 for k in ("F0", "F1", "F2"))
    assert s_n["estimate"] - s_p["estimate"] > 0.5
