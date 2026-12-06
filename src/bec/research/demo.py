"""Known-answer demos on synthetic panels (``bec synthetic-demo``): the research code end to end, without WRDS.

* **Beat probabilities** (section A): the pooled rate B1 and the hierarchical model B3 against the true probabilities.
* **Guidance revisions** (section I): G0-G3 and G5, with section I's selected settings, scored against the true
  revision probabilities planted by :func:`bec.data.synthetic.add_guidance`.
* **Is the predictable part priced?** (section J and addendum 3): the announcement-return regression and the
  calibration check with E[d] from the true probabilities, from G5, and from a deliberately timid copy of the truth.
  In a market that prices what it knows, b_e follows b_u (1 - k), where k is the forecast's calibration slope.
"""
from __future__ import annotations

import numpy as np

from ..data.synthetic import add_guidance, synthetic_panel
from . import beat_models as BM
from . import guidance_models as GM
from . import guidance_pricing as GP
from . import metrics as M

__all__ = ["beat_demo", "guidance_demo"]

TEST_YEARS = (2019, 2025)
H, C = 3.0, 10.0          # section I's selected half-life (G2, G3) and G5 regularisation


def beat_demo(companies: int = 200, seed: int = 0) -> dict:
    ev, truth = synthetic_panel(n_companies=companies, seed=seed)
    d = BM.target_sample(ev, "rev_beat")
    mem = d.sp500.to_numpy()
    p1 = BM.predict_b1(d, None, mem)
    p3 = BM.predict_b3(d, None, BM.company_counts(d, None))
    pt = d.ticker.map(dict(zip(truth["tickers"], truth["p_beat_i"]))).to_numpy()
    test = (d.anndats >= f"{TEST_YEARS[0]}-01-01").to_numpy() & np.isfinite(p1) & np.isfinite(p3)
    y = d.y.to_numpy()
    return {"n_events": int(len(ev)), "companies": companies,
            "test_log_loss": {name: float(M.log_loss(y[test], p[test]).mean())
                              for name, p in (("B1 pooled", p1), ("B3 hierarchical", p3), ("truth", pt))}}


def guidance_demo(companies: int = 200, seed: int = 0, market: str = "priced", b_u: float = 2.0,
                  timid: float = 0.5, n_boot: int = 1000) -> dict:
    """Sections I and J on a synthetic panel with planted answers. ``timid`` is the weight the timid forecast puts on
    the true E[d] (the rest on its average), so its calibration slope is 1 / timid."""
    ev, _ = synthetic_panel(n_companies=companies, seed=seed)
    ev, truth = add_guidance(ev, seed=seed, b_u=b_u, market=market)
    d = GM.revision_sample(ev)
    y = d.y.to_numpy()
    mem = d.sp500.to_numpy()
    yr = d.anndats.dt.year.to_numpy()
    counts = GM.company_counts3(d, H)
    g3 = GM.predict_g3(d, H, counts)
    X = GM.feature_matrix(ev, d, g3)
    true_p = d[[f"true_p_{c}" for c in GM.CLASSES]].to_numpy(dtype=float)
    F = {"G0 uniform": GM.predict_g0(d), "G1 pooled": GM.predict_g1(d, H, mem), "G2 own record": GM.predict_g2(counts),
         "G3 hierarchical": g3, "G5 logistic": GM.predict_g5(d, X, sorted(set(yr.tolist())), C), "truth": true_p}
    test = (mem & (yr >= TEST_YEARS[0]) & (yr <= TEST_YEARS[1])
            & np.all([np.isfinite(P).all(axis=1) for P in F.values()], axis=0))
    log_loss = {k: float(M.log_loss_multi(y[test], P[test]).mean()) for k, P in F.items()}
    # section J: the same sample builder and regression as the real study (no G4 here: HMC is slow)
    preds = d[["ticker", "pends", "anndats", "sp500", "y"]].copy()
    for m, P in (("G2", F["G2 own record"]), ("G4", np.full_like(true_p, np.nan)), ("G5", F["G5 logistic"])):
        for k, c in enumerate(GM.CLASSES):
            preds[f"{m}_{c}"] = P[:, k]
    s = GP.pricing_sample(ev, preds)
    tp = s[GP.KEYS].merge(d[GP.KEYS + ["true_p_lower", "true_p_raise"]], on=GP.KEYS, how="left", validate="one_to_one")
    ok = np.isfinite(s.ed_G5.to_numpy())               # years in which G5 could be refitted (>= 500 earlier revisions)
    car = 100.0 * s.car_0_1.to_numpy(dtype=float)
    car = np.clip(car, *GP.winsor_bounds(car[ok]))
    dd = s.d.to_numpy(dtype=float)
    iso = s.anndats.dt.isocalendar()
    wk = (iso.year.astype(int) * 100 + iso.week.astype(int)).to_numpy()
    ed_true = (tp.true_p_raise - tp.true_p_lower).to_numpy()
    ed_timid = timid * ed_true + (1.0 - timid) * ed_true[ok].mean()
    forecasts = {"truth": ed_true, "G5 logistic": s.ed_G5.to_numpy(dtype=float), "truth, timid": ed_timid}
    pricing = {}
    for j, (name, e) in enumerate(forecasts.items()):
        pricing[name] = GP.calibration_check(car[ok], e[ok], dd[ok] - e[ok], dd[ok], wk[ok], n_boot=n_boot,
                                             seed=seed + j)
    years = s.anndats.dt.year.to_numpy()[ok]
    return {"market": market, "planted": truth, "timid_weight": timid, "n_revisions": int(len(d)),
            "test_years": list(TEST_YEARS), "test_n": int(test.sum()), "test_log_loss": log_loss,
            "pricing_n": int(ok.sum()), "pricing_years": [int(years.min()), int(years.max())], "pricing": pricing}


def format_demo(beat: dict, guide: dict) -> str:
    """The text ``bec synthetic-demo`` prints."""
    L = [f"synthetic panel: {beat['n_events']:,} events, {beat['companies']} companies (known beat probabilities)"]
    for name, v in beat["test_log_loss"].items():
        L.append(f"  {name:16s} test log loss {v:.4f}")
    L.append("  (the hierarchical model should land between the pooled rate and the truth)")
    pl = guide["planted"]
    L += ["", f"guidance revisions (section I): {pl['guiding_companies']} of {pl['companies']} companies guide; "
          f"{guide['test_years'][0]}-{guide['test_years'][1]} log loss over lower / maintain / raise "
          f"({guide['test_n']:,} revisions)"]
    for name, v in guide["test_log_loss"].items():
        L.append(f"  {name:16s} {v:.4f}")
    L.append("  (more information, lower loss: the truth is the floor no forecast can beat on average)")
    mk = ("prices what it knows" if guide["market"] == "priced" else "treats every revision as news")
    L += ["", f"is the predictable part priced? (section J): the synthetic market {mk}; planted b_u = {pl['b_u']:.2f}, "
          f"so b_e = {pl['b_e_with_true_probabilities']:.2f} with the true probabilities",
          f"  {guide['pricing_n']:,} revisions {guide['pricing_years'][0]}-{guide['pricing_years'][1]}; "
          "95% intervals from a weekly block bootstrap",
          f"  {'E[d] from':20s} {'slope k':>8s}  {'b_e [95% interval]':>24s}  {'b_u':>6s}  {'b_u(1-k)':>8s}  "
          f"{'gap [95% interval]':>24s}"]
    for name, r in guide["pricing"].items():
        be, gap = r["b_e"], r["gap"]
        L.append(f"  {name:20s} {r['slope']['estimate']:8.2f}  {be['estimate']:+7.2f} [{be['lo']:+6.2f}, {be['hi']:+6.2f}]  "
                 f"{r['b_u']['estimate']:6.2f}  {r['b_e_implied_by_calibration']['estimate']:+8.2f}  "
                 f"{gap['estimate']:+7.2f} [{gap['lo']:+6.2f}, {gap['hi']:+6.2f}]")
    if guide["market"] == "priced":
        L.append(f"  (b_e follows b_u(1-k), so the gap is about zero: the timid forecast, weight {guide['timid_weight']:g} "
                 "on the truth, makes b_e negative although nothing is mispriced)")
    else:
        L.append("  (b_e is about b_u whatever the forecast, and the gap is positive: the market anticipates less "
                 "than it could know)")
    return "\n".join(L)
