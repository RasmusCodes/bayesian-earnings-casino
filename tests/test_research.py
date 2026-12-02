"""Research layer on synthetic panels with known answers: scoring rules, beat models, surprise models, exports, API."""
import json

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from bec.data.synthetic import synthetic_panel
from bec.research import beat_models as BM
from bec.research import metrics as M
from bec.research import surprise_models as SM


def test_scoring_rules():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 50_000)
    y = (rng.uniform(size=p.size) < p).astype(float)
    m = M.murphy(y, p, 10)
    assert m["brier"] == pytest.approx(m["reliability"] - m["resolution"] + m["uncertainty"], abs=2e-3)
    cs = M.calibration_slope(y, p)
    assert cs["slope_lo"] < 1 < cs["slope_hi"]
    assert M.ece(y, p) < 0.02
    timid = 0.5 + 0.5 * (p - 0.5)
    assert M.calibration_slope(y, timid)["slope"] > 1.5          # timid forecasts -> slope above one
    assert M.auc(y, p) > 0.7 and M.auc(y, 1 - p) < 0.3
    assert np.isnan(M.calibration_slope(y, np.full(y.size, 0.5))["slope"])


def test_crps_closed_forms_match_sampling():
    rng = np.random.default_rng(1)
    for y in (-1.3, 0.2, 2.5):
        d = rng.normal(0.3, 1.7, 200_000)
        assert M.crps_normal(y, 0.3, 1.7) == pytest.approx(M.crps_sample(y, d), rel=0.01)
        t = 0.3 + 1.7 * rng.standard_t(4, 400_000)
        assert float(M.crps_t(y, 0.3, 1.7, 4.0)) == pytest.approx(M.crps_sample(y, t), rel=0.02)


def test_block_bootstrap_and_newey_west():
    rng = np.random.default_rng(2)
    d = rng.normal(-0.01, 0.1, 5000)
    blocks = np.repeat(np.arange(500), 10)
    b = M.block_bootstrap(d, blocks, n_boot=1000)
    assert b["lo"] < -0.01 < b["hi"] and b["upper_95"] < 0
    nw = M.newey_west_t(rng.normal(0.0, 1.0, 3000))
    assert abs(nw["t"]) < 3.5
    h = M.holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert h["a"]["reject"] and not h["c"]["reject"]


def test_company_counts_respect_origin_and_discounting():
    d = pd.DataFrame({"ticker": ["A"] * 4, "anndats": pd.to_datetime(["2020-01-30", "2020-04-30", "2020-07-30", "2020-10-30"]),
                      "y": [1.0, 0.0, 1.0, 1.0]})
    d["origin"] = d.anndats - pd.Timedelta(days=3)
    k, n, raw = BM.company_counts(d, None)
    np.testing.assert_allclose(k, [0, 1, 1, 2])
    np.testing.assert_allclose(n, [0, 1, 2, 3])
    k2, n2, _ = BM.company_counts(d, 0.25)                         # three-month half-life
    assert n2[1] == pytest.approx(0.5, abs=0.02) and n2[3] < n[3]


@pytest.fixture(scope="module")
def panel():
    return synthetic_panel(n_companies=160, n_quarters=72, seed=4)


def test_hierarchical_beat_model_beats_pooling_on_synthetic(panel):
    ev, truth = panel
    d = BM.target_sample(ev, "rev_beat")
    mem = d.sp500.to_numpy()
    counts = BM.company_counts(d, None)
    p1, p3 = BM.predict_b1(d, None, mem), BM.predict_b3(d, None, counts)
    test = (d.anndats >= "2018-01-01").to_numpy() & np.isfinite(p1) & np.isfinite(p3)
    ll1, ll3 = M.log_loss(d.y[test], p1[test]).mean(), M.log_loss(d.y[test], p3[test]).mean()
    pt = d.ticker.map(dict(zip(truth["tickers"], truth["p_beat_i"]))).to_numpy()
    ll_true = M.log_loss(d.y[test], pt[test]).mean()
    assert ll_true < ll3 < ll1
    assert ll3 - ll_true < 0.5 * (ll1 - ll_true)                    # most of the gap to the truth is closed


def test_hierarchical_t_surprise_model_on_synthetic(panel):
    ev, truth = panel
    d, info = SM.surprise_sample(ev, "rev")
    mem = d.sp500.to_numpy()
    yrs = [2018, 2019]
    s1 = SM.predict_s1(d, yrs, mem)
    s2 = SM.predict_s2(d, yrs, mem, seed=1, gibbs_draws=300, gibbs_warmup=200)
    sel = d.anndats.dt.year.isin(yrs).to_numpy() & np.isfinite(s1["crps"]) & np.isfinite(s2["crps"])
    assert np.mean(s2["crps"][sel]) < np.mean(s1["crps"][sel])
    cover = np.mean((d.y.to_numpy()[sel] >= s2["q10"][sel]) & (d.y.to_numpy()[sel] <= s2["q90"][sel]))
    assert 0.75 < cover < 0.85


def test_export_envelope_is_strict_json(tmp_path):
    from bec.export.writer import write_csv, write_json
    p = write_json(tmp_path / "x.json", "test", {"a": float("nan"), "b": np.float64(1.5), "c": np.arange(3)},
                   experiment_id="T-1", provenance=["synthetic"])
    doc = json.loads(p.read_text())
    for k in ("schema", "schema_version", "generated_at", "model_version", "experiment_id", "data_provenance", "payload"):
        assert k in doc
    assert doc["payload"]["a"] is None and doc["payload"]["c"] == [0, 1, 2]
    c = write_csv(tmp_path / "x.csv", "test_rows", [{"x": 1.0, "y": "a"}], experiment_id="T-2")
    assert json.loads(c.with_suffix(".meta.json").read_text())["rows"] == 1


def test_api_conjugate_endpoints():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from bec.api.app import app
    cl = TestClient(app)
    assert cl.get("/health").json()["status"] == "ok"
    r = cl.post("/conjugate/beta-binomial", json={"alpha": 2, "beta": 2, "successes": 7, "trials": 10}).json()
    assert r["posterior"] == {"alpha": 9.0, "beta": 5.0} and r["p_next"] == pytest.approx(9 / 14)
    r = cl.post("/conjugate/normal", json={"prior_mean": 100, "prior_sd": 10, "observation": 110, "noise_sd": 10}).json()
    assert r["posterior_mean"] == pytest.approx(105) and r["weight_on_observation"] == pytest.approx(0.5)
    assert cl.post("/conjugate/beta-binomial", json={"successes": 5, "trials": 2}).status_code == 422
