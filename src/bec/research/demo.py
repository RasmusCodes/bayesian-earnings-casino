"""Known-answer demos on synthetic panels (``bec synthetic-demo``): the research code end to end, without WRDS.

* **Beat probabilities** (section A): the pooled rate B1 and the hierarchical model B3 against the true probabilities.
* **How prices react** (section E): the Student-t reaction model R2, fitted on 2004-2018, against the planted
  piecewise-linear reaction, and its out-of-sample score against the normal model R1.
* **Do the forecasts improve decisions?** (section F): the decision code with each surprise's true predictive
  distribution, in a market that reacts to the whole surprise and in one that reacts only to its unpredictable part
  (same events, same noise). Realised returns should follow expected ones one for one in the first and not at all
  in the second.
* **Guidance revisions** (section I): G0-G3 and G5, with section I's selected settings, scored against the true
  revision probabilities planted by :func:`bec.data.synthetic.add_guidance`.
* **Is the predictable part priced?** (section J and addendum 3): the announcement-return regression and the
  calibration check with E[d] from the true probabilities, from G5, and from a deliberately timid copy of the truth.
  In a market that prices what it knows, b_e follows b_u (1 - k), where k is the forecast's calibration slope.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.synthetic import add_guidance, synthetic_panel, true_surprise_quantiles
from ..inference.montecarlo import nearest_correlation, spearman_to_pearson
from ..reaction.model import NEWS, fit_reaction, reaction_features, unconditional_t
from . import beat_models as BM
from . import decision as D
from . import guidance_models as GM
from . import guidance_pricing as GP
from . import metrics as M
from . import surprise_models as SM

__all__ = ["beat_demo", "reaction_demo", "guidance_demo", "format_demo", "format_reaction_demo"]

TEST_YEARS = (2019, 2025)
TRAIN_END = 2018          # sections E and F: the reaction model is fitted on 2004-2018
H, C = 3.0, 10.0          # section I's selected half-life (G2, G3) and G5 regularisation
SURPRISE_COLS = ("eps_pos", "eps_neg", "rev_pos", "rev_neg", "gm", "has_gm")
SLOPES = (("eps_pos", "EPS beat"), ("eps_neg", "EPS miss"), ("rev_pos", "revenue up"), ("rev_neg", "revenue down"))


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


def weekly_slope(x: np.ndarray, y: np.ndarray, blocks: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """Least-squares slope of y on x, with a 95% interval from resampling whole weeks (``blocks``)."""
    u, inv = np.unique(blocks, return_inverse=True)
    S = np.zeros((u.size, 5))
    np.add.at(S, inv, np.column_stack([np.ones_like(x), x, y, x * x, x * y]))

    def slope(T):
        n, sx, sy, sxx, sxy = T
        return (sxy - sx * sy / n) / (sxx - sx * sx / n)

    rng = np.random.default_rng(seed)
    boot = np.array([slope(S[rng.integers(0, u.size, u.size)].sum(axis=0)) for _ in range(n_boot)])
    return {"estimate": float(slope(S.sum(axis=0))), "lo": float(np.quantile(boot, 0.025)),
            "hi": float(np.quantile(boot, 0.975))}


def reaction_demo(companies: int = 200, seed: int = 0, nu: float = 4.0, n_draws: int = 800, n_boot: int = 1000) -> dict:
    """Sections E and F on two synthetic panels with the same events and noise: a market that reacts to the whole
    surprise ("naive") and one that reacts only to its unpredictable part ("priced"). ``nu`` sets the surprises' tails
    (the announcement-return noise is always 0.04 t(4))."""
    out = {"companies": companies, "surprise_nu": nu, "train_years": [2004, TRAIN_END], "test_years": list(TEST_YEARS),
           "markets": {}}
    for market in ("naive", "priced"):
        ev, truth = synthetic_panel(n_companies=companies, seed=seed, nu=nu, market=market)
        d = ev[ev.sp500 & ev.car_0_1.notna() & ev.eps_meanest.notna() & (ev.eps_numest >= 2)]   # section E's sample
        d = d.sort_values("anndats").reset_index(drop=True)
        X, y = reaction_features(d), d.car_0_1.to_numpy()
        yr = d.anndats.dt.year.to_numpy()
        tr, te = yr <= TRAIN_END, (yr >= TEST_YEARS[0]) & (yr <= TEST_YEARS[1])
        r0 = unconditional_t(y[tr])
        r1 = fit_reaction(X[tr], y[tr], kind="normal")
        r2 = fit_reaction(X[tr], y[tr], kind="t", seed=seed + 3, n_draws=n_draws, n_warmup=n_draws // 2)
        cols = list(X.columns)
        B = r2.draws["beta"]
        coef = {c: {"estimate": float(B[:, cols.index(c)].mean()), "lo": float(np.quantile(B[:, cols.index(c)], 0.025)),
                    "hi": float(np.quantile(B[:, cols.index(c)], 0.975))} for c, _ in SLOPES}
        yt = y[te]
        se0 = ((yt - r0.mean()) ** 2).sum()
        reaction = {"coefficients": coef, "nu_median": float(np.median(r2.draws["nu"])),
                    "residual_scale": float(r2.residual_scale()[0]),
                    "test_log_score": {"R1 normal": float(r1.logpdf(X[te], yt).mean()),
                                       "R2 Student-t": float(r2.logpdf(X[te], yt).mean())},
                    "oos_r2": float(1.0 - ((yt - r2.predict_mean(X[te])) ** 2).sum() / se0)}
        # section F, as in scripts/run_research.py, but with every surprise's true predictive distribution
        q = true_surprise_quantiles(d, truth, SM.QF_LEVELS, seed=seed)
        corr = np.eye(3)                                    # order eps, rev, gm (no gross-margin forecasts here)
        corr[0, 1] = corr[1, 0] = spearman_to_pearson(np.array([[1.0, q["rank_corr"]], [q["rank_corr"], 1.0]]))[0, 1]
        corr = nearest_correlation(corr)
        dt = d[te].reset_index(drop=True)
        base = reaction_features(dt)
        base[list(SURPRISE_COLS)] = 0.0
        Ztr = r2.transform(X[tr])
        news_means = {c: float(Ztr[:, cols.index(c)].mean()) for c in NEWS if c not in SURPRISE_COLS}
        qf = {"eps": q["eps"][te], "rev": q["rev"][te], "gm": np.full((int(te.sum()), len(SM.QF_LEVELS)), np.nan)}
        sim = D.simulate_expected_reactions(base, qf, np.asarray(SM.QF_LEVELS), corr, ["eps", "rev", "gm"], r2,
                                            np.random.default_rng(seed + 8), n=400, news_means=news_means)
        cost = D.event_costs(dt)
        strategies = {}
        for k, p in D.positions(sim, cost).items():
            book = D.daily_book(dt, p, yt, cost, f"{TEST_YEARS[0]}-01-01", f"{TEST_YEARS[1]}-12-31")
            strategies[k] = D.strategy_stats(book, p, p * yt - np.abs(p) * cost, p * yt)
        iso = dt.anndats.dt.isocalendar()
        wk = (iso.year.astype(int) * 100 + iso.week.astype(int)).to_numpy()
        ex = sim.exp_ret.to_numpy()
        dec = pd.qcut(pd.Series(ex).rank(method="first"), 10, labels=False).to_numpy()
        decision = {"slope_realised_on_expected": weekly_slope(ex, yt, wk, n_boot=n_boot, seed=seed + 9),
                    "corr_expected_realised": float(np.corrcoef(ex, yt)[0, 1]),
                    "mean_jensen_gap": float((sim.exp_ret - sim.plugin_ret).mean()), "mean_cost": float(cost.mean()),
                    "strategies": strategies,
                    "deciles": [{"decile": k, "mean_expected": float(ex[dec == k].mean()),
                                 "mean_realised": float(yt[dec == k].mean())} for k in range(10)]}
        out["markets"][market] = {"n_train": int(tr.sum()), "n_test": int(te.sum()), "reaction": reaction,
                                  "decision": decision}
    out["planted"] = {"reaction": [float(v) for v in truth["reaction"]], "return_noise": "0.04 t(4)"}
    return out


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


def format_reaction_demo(r: dict) -> str:
    """The section E and F part of ``bec synthetic-demo``."""
    c0, bp, bn, br = r["planted"]["reaction"]
    planted = {"eps_pos": bp, "eps_neg": bn, "rev_pos": br, "rev_neg": br}
    rx = r["markets"]["naive"]["reaction"]
    L = [f"how prices react (section E): planted CAR[0,+1] = {c0:+.3f} + {bp:.2f} max(e, 0) + {bn:.2f} min(e, 0) + "
         f"{br:.2f} s + 0.04 t(4) noise",
         f"  (e = EPS surprise / price, s = revenue surprise); R2, the Student-t regression by Gibbs, fitted on "
         f"{r['train_years'][0]}-{r['train_years'][1]} ({r['markets']['naive']['n_train']:,} announcements)",
         f"  {'slope':14s} {'planted':>8s}  {'R2 [95% interval]':>22s}"]
    for c, lab in SLOPES:
        v = rx["coefficients"][c]
        L.append(f"  {lab:14s} {planted[c]:8.2f}  {v['estimate']:8.2f} [{v['lo']:5.2f}, {v['hi']:5.2f}]")
    ls = rx["test_log_score"]
    L.append(f"  error degrees of freedom {rx['nu_median']:g} (planted 4; sampled on a grid); "
             f"{r['test_years'][0]}-{r['test_years'][1]} log score R2 {ls['R2 Student-t']:.3f} vs normal R1 "
             f"{ls['R1 normal']:.3f}; out-of-sample R^2 {rx['oos_r2']:.3f}")
    L.append("  (clipping each feature at its 1st/99th percentile, as the real study does, pulls the revenue slopes above "
             "the planted value, more so when surprises are heavy-tailed; tutorial chapter 11 measures it)")
    L += ["", "do the forecasts improve decisions? (section F): each surprise's true predictive distribution through "
          "the fitted reaction, quarter-Kelly sizing, costs 2 x (half-spread + 2 bp)",
          f"  {'the market reacts to':28s} {'realised on expected [95%]':>27s}  {'F0 always long':>18s}  "
          f"{'F1 point':>18s}  {'F2 probabilistic':>18s}"]
    for mk, lab in (("naive", "the whole surprise"), ("priced", "only its unpredictable part")):
        dd = r["markets"][mk]["decision"]
        sl, st = dd["slope_realised_on_expected"], dd["strategies"]
        cells = "  ".join(f"{'Sharpe %+.2f, t %+.1f' % (st[k]['sharpe_net'], st[k]['nw_t']):>18s}" for k in ("F0", "F1", "F2"))
        L.append(f"  {lab:28s} {sl['estimate']:+12.2f} [{sl['lo']:+5.2f}, {sl['hi']:+5.2f}]  {cells}")
    L.append("  (expected returns come true one for one only in the market that ignores what the forecast knows; once "
             "it prices each company's habit the slope is zero and no strategy earns its costs)")
    return "\n".join(L)


def format_demo(beat: dict, guide: dict, react: dict | None = None) -> str:
    """The text ``bec synthetic-demo`` prints."""
    L = [f"synthetic panel: {beat['n_events']:,} events, {beat['companies']} companies (known beat probabilities)"]
    for name, v in beat["test_log_loss"].items():
        L.append(f"  {name:16s} test log loss {v:.4f}")
    L.append("  (the hierarchical model should land between the pooled rate and the truth)")
    if react is not None:
        L += ["", format_reaction_demo(react)]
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
