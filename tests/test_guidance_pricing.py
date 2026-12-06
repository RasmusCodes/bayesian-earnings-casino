"""Section J (is the predictable part of a guidance revision priced?): estimator and sample checks on known answers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bec.research import guidance_pricing as GP


def _synthetic(market: str, n: int = 6000, weeks: int = 300, seed: int = 0):
    """Calibrated three-outcome forecasts; the market either prices the predictable part or ignores it."""
    rng = np.random.default_rng(seed)
    P = rng.dirichlet([2.0, 3.0, 4.0], size=n)                 # columns: lower, maintain, raise
    d = np.array([rng.choice([-1, 0, 1], p=p) for p in P], dtype=float)
    ed = P[:, 2] - P[:, 0]
    u = d - ed
    news = u if market == "priced" else d
    car = 0.2 + 2.0 * news + 4.0 * rng.standard_t(5, size=n) / np.sqrt(5 / 3)
    blocks = rng.integers(0, weeks, size=n)
    return car, ed, u, d, P, blocks


def test_block_refit_from_week_sums_equals_regression_on_restacked_rows():
    rng = np.random.default_rng(1)
    n, k, nb = 240, 3, 20
    X = np.column_stack([np.ones(n), rng.normal(size=(n, k - 1))])
    y = X @ np.array([0.5, 1.0, -2.0]) + rng.normal(size=n)
    blocks = rng.integers(0, nb, size=n)
    XtX, Xty = GP.week_sums(X, y, blocks)
    counts = rng.integers(0, 3, size=nb).astype(float)
    counts[0] = 2.0                                            # make sure the resample is not empty
    rows = np.concatenate([np.repeat(np.flatnonzero(blocks == w), int(c)) for w, c in enumerate(counts)])
    ref = np.linalg.lstsq(X[rows], y[rows], rcond=None)[0]
    assert np.allclose(GP.ols_from_counts(XtX, Xty, counts), ref, atol=1e-10)
    # all-ones counts reproduce the full-sample fit
    assert np.allclose(GP.ols_from_counts(XtX, Xty, np.ones(nb)), GP.ols(X, y), atol=1e-10)


def test_pricing_test_recovers_a_priced_and_a_naive_market():
    car, ed, u, _, _, blocks = _synthetic("priced")
    r = GP.pricing_test(car, ed, u, blocks, n_boot=400, seed=3)
    assert abs(r["b_e"]["estimate"]) < 0.4 and r["b_e"]["lo"] < 0 < r["b_e"]["hi"]
    assert abs(r["b_u"]["estimate"] - 2.0) < 0.25
    assert r["diff"]["upper_95"] < 0                           # HJ2-type statement holds
    assert r["anticipated"]["lo"] < 1.0 < r["anticipated"]["hi"]
    car, ed, u, _, _, blocks = _synthetic("naive", seed=1)
    r = GP.pricing_test(car, ed, u, blocks, n_boot=400, seed=3)
    assert abs(r["b_e"]["estimate"] - 2.0) < 0.4 and r["b_e"]["p_two_sided"] < 0.01
    assert r["anticipated"]["lo"] < 0.0 < r["anticipated"]["hi"]


def test_split_test_separates_raises_and_cuts():
    rng = np.random.default_rng(4)
    n = 8000
    P = rng.dirichlet([2.0, 3.0, 4.0], size=n)
    d = np.array([rng.choice([-1, 0, 1], p=p) for p in P], dtype=float)
    car = 3.0 * ((d > 0) - P[:, 2]) - 2.0 * ((d < 0) - P[:, 0]) + 3.0 * rng.standard_normal(n)
    r = GP.split_test(car, P[:, 2], P[:, 0], d, rng.integers(0, 300, size=n), n_boot=300, seed=5)
    assert abs(r["b_raise"]["estimate"] - 3.0) < 0.3 and abs(r["b_lower"]["estimate"] + 2.0) < 0.3
    assert r["c_raise"]["lo"] < 0 < r["c_raise"]["hi"] and r["c_lower"]["lo"] < 0 < r["c_lower"]["hi"]


def test_period_difference_recovers_a_shift_and_refuses_shared_weeks():
    rng = np.random.default_rng(6)
    parts = []
    for j, b_e in enumerate((0.0, -1.0)):
        n = 6000
        P = rng.dirichlet([2.0, 3.0, 4.0], size=n)
        d = np.array([rng.choice([-1, 0, 1], p=p) for p in P], dtype=float)
        ed = P[:, 2] - P[:, 0]
        u = d - ed
        car = b_e * ed + 2.0 * u + 2.0 * rng.standard_normal(n)
        parts.append((car, ed, u, 1000 * j + rng.integers(0, 300, size=n)))
    r = GP.period_difference(parts[0], parts[1], n_boot=400, seed=7)
    assert abs(r["b_e"]["estimate"] - 1.0) < 0.5 and r["b_e"]["lo"] < 1.0 < r["b_e"]["hi"]
    assert r["b_u"]["lo"] < 0.0 < r["b_u"]["hi"]
    with pytest.raises(ValueError):
        GP.period_difference(parts[0], parts[1][:3] + (parts[0][3],))


def test_calibration_check_timid_forecast_in_a_market_that_prices_what_it_knows():
    """A forecast built from the market's own probabilities but shrunk toward the average (timid, slope 1/0.6):
    b_e comes out clearly negative although nothing is mispriced, and the calibration check says so."""
    rng = np.random.default_rng(8)
    n = 12000
    P = rng.dirichlet([2.0, 3.0, 4.0], size=n)                 # the market's probabilities
    d = np.array([rng.choice([-1, 0, 1], p=p) for p in P], dtype=float)
    Q = 0.6 * P + 0.4 * P.mean(axis=0)                         # timid forecast from the market's information
    ed = Q[:, 2] - Q[:, 0]
    u = d - ed
    car = 0.1 + 2.0 * (d - (P[:, 2] - P[:, 0])) + 1.5 * rng.standard_normal(n)
    r = GP.calibration_check(car, ed, u, d, rng.integers(0, 400, size=n), n_boot=400, seed=9)
    assert abs(r["slope"]["estimate"] - 1 / 0.6) < 0.12
    assert r["b_e"]["hi"] < 0
    assert r["gap"]["lo"] < 0 < r["gap"]["hi"]
    assert r["anticipated_minus_slope"]["lo"] < 0 < r["anticipated_minus_slope"]["hi"]
    # a calibrated forecast in the same market: slope near 1 and b_e near 0
    ed1 = P[:, 2] - P[:, 0]
    r1 = GP.calibration_check(car, ed1, d - ed1, d, rng.integers(0, 400, size=n), n_boot=400, seed=10)
    assert abs(r1["slope"]["estimate"] - 1.0) < 0.08 and r1["b_e"]["lo"] < 0 < r1["b_e"]["hi"]


def test_pricing_sample_join_directions_and_filters():
    keys = {"ticker": ["A", "B", "C", "D"], "pends": pd.to_datetime(["2020-03-31"] * 4)}
    preds = pd.DataFrame({**keys, "anndats": pd.to_datetime(["2020-04-20", "2020-04-21", "2020-04-22", "2020-04-23"]),
                          "sp500": [True, True, False, True], "y": [0, 2, 1, 1]})
    for m in GP.MODELS:
        preds[f"{m}_lower"], preds[f"{m}_maintain"], preds[f"{m}_raise"] = 0.2, 0.3, 0.5
    ev = pd.DataFrame({**keys, "car_0_1": [0.01, -0.02, 0.03, np.nan], "car_m1_1": 0.0, "car_post": 0.0,
                       "half_spread": 0.001, "day0_offset": 0, "eps_surp_price": 0.0, "split_flag": 0.0,
                       "rev_surp_pct": 0.0, "fy_eps_guide_rev": [0.004, 0.01, 0.0, 0.0],
                       "fy_eps_guide_surp": [0.001, 0.002, 0.0, 0.0]})
    s = GP.pricing_sample(ev, preds)
    assert list(s.ticker) == ["A", "B"]                        # C not a member, D has no return
    assert list(s.d) == [-1, 1]
    assert np.allclose(s.ed_G5, 0.3) and np.allclose(s.u_G5, [-1.3, 0.7])
    assert np.allclose(s.implied_rev, [0.003, 0.008])


def test_quintiles_and_trading_rule():
    cuts = GP.quintile_cutoffs(np.arange(100.0))
    q = GP.quintile_of([-5.0, 25.0, 50.0, 99.0, np.nan], cuts)
    assert list(q) == [0, 1, 2, 4, -1]
    assert list(GP.rule_positions(q)) == [-1.0, 0.0, 0.0, 1.0, 0.0]
    lo, hi = GP.winsor_bounds(np.r_[np.arange(1000.0), np.nan])
    assert lo == np.quantile(np.arange(1000.0), 0.01) and hi == np.quantile(np.arange(1000.0), 0.99)
