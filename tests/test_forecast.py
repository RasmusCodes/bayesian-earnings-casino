"""Forecasting layer: accounting identities, driver recovery on synthetic histories, scenarios, valuation,
SEC quarter recovery, CSV import."""
import json

import numpy as np
import pandas as pd
import pytest

from bec.data import sec
from bec.data.csv_provider import CSVSchemaError, load_events_csv, load_expectations_csv, load_history_csv
from bec.forecast.accounting import income_statement
from bec.forecast.drivers import DEFAULT_SPECS, fit_drivers, robust_clip
from bec.forecast.scenario import Expectation, ValuationDials, prepare_history, run, sensitivity, valuation


def test_income_statement_identities():
    d = {"revenue": np.array([100.0, 200.0]), "gross_margin": np.array([0.4, 0.5]), "opex": np.array([20.0, 50.0]),
         "da": np.array([5.0, 10.0]), "nonop": np.array([-2.0, 0.0]), "tax_rate": np.array([0.25, 0.25]),
         "shares": np.array([10.0, 20.0]), "capex": np.array([4.0, 8.0]), "other_cash": np.array([1.0, -1.0])}
    o = income_statement(d)
    np.testing.assert_allclose(o["ebit"], [20.0, 50.0])
    np.testing.assert_allclose(o["ebitda"], [25.0, 60.0])
    np.testing.assert_allclose(o["net_income"], [13.5, 37.5])
    np.testing.assert_allclose(o["eps_gaap"], [1.35, 1.875])
    np.testing.assert_allclose(o["fcf"], [13.5 + 5 + 1 - 4, 37.5 + 10 - 1 - 8])
    loss = income_statement({**d, "opex": np.array([60.0, 50.0])})
    assert loss["net_income"][0] == pytest.approx(-22.0)          # no tax credit on a loss


def synthetic_history(n=60, seed=0, g_mean=0.06, rho=0.6, sigma=0.03, gm=0.45, leverage=0.5):
    rng = np.random.default_rng(seed)
    rev = [1000.0 * (1.015 ** i) for i in range(4)]
    g = [g_mean] * 4
    opex = [300.0 * (1.015 ** i) for i in range(4)]
    gms = [gm] * 4
    for t in range(4, n):
        gt = g_mean * (1 - rho) + rho * g[-1] + sigma * rng.standard_normal()
        g.append(gt)
        rev.append(rev[t - 4] * np.exp(gt))
        og = 0.01 + leverage * gt + 0.01 * rng.standard_normal()
        opex.append(opex[t - 4] * np.exp(og))
        gms.append(0.2 * gm + 0.8 * gms[-1] + 0.005 * rng.standard_normal())
    rev = np.array(rev)
    h = pd.DataFrame({"period_end": pd.date_range("2010-03-31", periods=n, freq="QE"), "revenue": rev,
                      "gross_margin": gms, "opex": opex, "da": 0.03 * rev, "nonop": -0.01 * rev,
                      "tax_rate": 0.21 + 0.01 * rng.standard_normal(n), "shares": 100.0 * np.ones(n),
                      "capex": 0.05 * rev, "other_cash": 0.0 * rev})
    h["gross_profit"] = h.revenue * h.gross_margin
    h["operating_income"] = h.gross_profit - h.opex
    return h


def test_driver_models_recover_known_dynamics():
    h = synthetic_history(n=120, seed=3)
    ds = fit_drivers(h, specs=tuple(s for s in DEFAULT_SPECS if s.name in ("rev_growth", "gross_margin", "opex_growth"))
                     , corr_prior_n=20)
    rg = ds.drivers["rev_growth"].coefficient_summary()
    assert rg["mean"][1] == pytest.approx(0.6, abs=0.15)           # persistence
    assert rg["sigma"] == pytest.approx(0.03, rel=0.25)
    og = ds.drivers["opex_growth"].coefficient_summary()
    assert og["mean"][2] == pytest.approx(0.5, abs=0.12)           # operating leverage on revenue growth


def test_scenarios_probabilities_and_monotonicity():
    h = synthetic_history(n=80, seed=5)
    ds = fit_drivers(h)
    med = float(np.median(ds.simulate(20000, np.random.default_rng(0))["revenue"]))
    res = run(ds, n=20000, seed=1, expectations=[Expectation("revenue", med * 0.9), Expectation("revenue", med),
                                                  Expectation("revenue", med * 1.1)])
    p = [e["p_above"] for e in res["expectations"]]
    assert p[0] > p[1] > p[2]
    assert p[1] == pytest.approx(0.5, abs=0.03)
    shifted = ds.simulate(20000, np.random.default_rng(0), shift={"rev_growth": 0.05})
    assert np.median(shifted["revenue"]) / med == pytest.approx(np.exp(0.05), rel=0.01)
    rows = sensitivity(res["_draws"], "revenue", ds.names)
    assert rows[0]["driver"] == "rev_growth" and rows[0]["eta2"] > 0.8


def test_valuation_is_monotone_in_margin_and_discount_rate():
    h = synthetic_history(n=60, seed=7)
    ds = fit_drivers(h)
    res = run(ds, n=5000, seed=2)
    base = ValuationDials(discount_rate=0.10, terminal_growth=0.03, long_run_margin=0.15, shares=100.0)
    v = valuation(res["_draws"], h, base)["value_per_share_mean"]
    hi_margin = valuation(res["_draws"], h, ValuationDials(**{**base.__dict__, "long_run_margin": 0.25}))["value_per_share_mean"]
    hi_rate = valuation(res["_draws"], h, ValuationDials(**{**base.__dict__, "discount_rate": 0.14}))["value_per_share_mean"]
    assert hi_margin > v > hi_rate


def test_robust_clip_limits_one_offs():
    s = pd.Series([0.01, 0.012, 0.009, 0.011, 0.010, 0.25, 0.011, 0.012])
    c, k = robust_clip(s)
    assert k == 1 and c.max() < 0.05


def _fact(start, end, val, filed, form="10-Q"):
    return {"start": start, "end": end, "val": val, "filed": filed, "form": form, "fy": 2025, "fp": "Q"}


def test_sec_quarterization_derives_q4_and_ytd_cash_flows():
    cf = {"facts": {"us-gaap": {
        "Revenues": {"units": {"USD": [
            _fact("2025-01-01", "2025-03-31", 100e6, "2025-05-01"), _fact("2025-04-01", "2025-06-30", 110e6, "2025-08-01"),
            _fact("2025-07-01", "2025-09-30", 120e6, "2025-11-01"), _fact("2025-01-01", "2025-12-31", 460e6, "2026-02-20", "10-K"),
            _fact("2025-01-01", "2025-06-30", 210e6, "2025-08-01")]}},
        "NetCashProvidedByUsedInOperatingActivities": {"units": {"USD": [
            _fact("2025-01-01", "2025-03-31", 10e6, "2025-05-01"), _fact("2025-01-01", "2025-06-30", 25e6, "2025-08-01"),
            _fact("2025-01-01", "2025-09-30", 45e6, "2025-11-01"), _fact("2025-01-01", "2025-12-31", 70e6, "2026-02-20", "10-K")]}},
    }}}
    h = sec.quarterly_history(cf)
    np.testing.assert_allclose(h.revenue.to_numpy(), [100, 110, 120, 130])
    np.testing.assert_allclose(h.cfo.to_numpy(), [10, 15, 20, 25])


def test_csv_import_and_validation(tmp_path):
    p = tmp_path / "h.csv"
    p.write_text("period_end,revenue,gross_profit,operating_income\n2025-03-31,100,40,10\n2025-06-30,110,45,12\n")
    h = load_history_csv(p)
    assert h.gross_margin.iloc[0] == pytest.approx(0.4) and h.opex.iloc[1] == pytest.approx(33)
    bad = tmp_path / "bad.csv"
    bad.write_text("period_end,revenue\n2025-03-31,-5\n")
    with pytest.raises(CSVSchemaError):
        load_history_csv(bad)
    e = tmp_path / "e.csv"
    e.write_text("ticker,period,measure,value,kind,source\nXYZ,2026Q4,revenue,1000,consensus,mine\n")
    ex = load_expectations_csv(e, "XYZ")
    assert ex[0].value == 1000 and ex[0].kind == "consensus"
    ev = tmp_path / "ev.csv"
    ev.write_text("ticker,pends,anndats,eps_actual,eps_meanest\nXYZ,2025-03-31,2025-04-25,1.10,1.00\n")
    assert load_events_csv(ev).eps_beat.iloc[0] == 1.0
