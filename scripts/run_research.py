"""Run the pre-registered research (reports/PREREGISTRATION.md) on the WRDS event panel.

    python scripts/run_research.py beat          # section A  (beat/miss probabilities, H1-H3)
    python scripts/run_research.py surprise      # sections B, C (surprise distributions, H4; accuracy, H5)
    python scripts/run_research.py reaction      # section E (market reaction, H6-H7)
    python scripts/run_research.py decision      # section F (needs surprise + reaction outputs; H8-H9)
    python scripts/run_research.py sensitivity   # section G (prior sensitivity)
    python scripts/run_research.py samplers      # section H (our HMC/Gibbs vs NumPyro NUTS)
    python scripts/run_research.py guidance      # section I (guidance revisions, HG1-HG2; addendum)
    python scripts/run_research.py pricing       # section J (is the predictable part priced? HJ1-HJ2; addendum 2)
    python scripts/run_research.py guidance_early  # G4/G5 forecasts for 2005-2014 with section I's code (addendum 3)
    python scripts/run_research.py pricing_early   # section J on 2005-2014 (HJ3-HJ4), pooled 2005-2025 (addendum 3)
    python scripts/run_research.py tone_sp500    # section K: press-release tone, all S&P 500 (HT1-HT3; addendum 4;
                                                 # needs scripts/fetch_releases.py first)
    python scripts/run_research.py all

Public outputs (aggregates only) go to results/<section>/; per-event predictions (they embed licensed I/B/E/S and
CRSP values) go to results/private/, which git ignores.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from bec.export.writer import write_csv, write_json  # noqa: E402
from bec.research import metrics as M  # noqa: E402
from bec.research import beat_models as BM  # noqa: E402
from bec.research import surprise_models as SM  # noqa: E402

EVENTS = ROOT / "data" / "processed" / "events.parquet"
RES = ROOT / "results"
PRIV = RES / "private"
VAL_YEARS = list(range(2015, 2019))
TEST_YEARS = list(range(2019, 2026))
EXT_YEARS = [2026]
PRED_YEARS = VAL_YEARS + TEST_YEARS + EXT_YEARS
PROV_IBES = ["ibes", "crsp"]


def period_of(dates: pd.Series) -> np.ndarray:
    y = dates.dt.year.to_numpy()
    return np.select([y < 2015, y < 2019, y < 2026], ["train", "validation", "test"], "extension")


def weeks(dates: pd.Series) -> np.ndarray:
    iso = dates.dt.isocalendar()
    return (iso.year.astype(int) * 100 + iso.week.astype(int)).to_numpy()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_events() -> pd.DataFrame:
    ev = pd.read_parquet(EVENTS)
    return ev[ev.anndats >= "2003-01-01"].copy()


# ============================================================================================ A. beat models
def section_beat(ev: pd.DataFrame, targets: list[str] | None = None) -> dict:
    out_all = {}
    PRIV.mkdir(parents=True, exist_ok=True)
    for target in (targets or list(BM.TARGETS)):
        t0 = time.time()
        d = BM.target_sample(ev, target)
        mem = d.sp500.to_numpy()
        per = period_of(d.anndats)
        hls = {"B1": [None, 3.0, 1.0], "B2": [None, 3.0, 1.0], "B3": [None, 5.0, 3.0, 2.0]}
        counts = {h: BM.company_counts(d, h) for h in {None, 5.0, 3.0, 2.0, 1.0}}
        cand: dict[str, dict] = {"B0": {"-": BM.predict_b0(d)}}
        cand["B1"] = {str(h): BM.predict_b1(d, h, mem) for h in hls["B1"]}
        cand["B2"] = {str(h): BM.predict_b2(d, counts[h]) for h in hls["B2"]}
        b3_fits: dict[str, list] = {}
        cand["B3"] = {}
        for h in hls["B3"]:
            fl: list = []
            cand["B3"][str(h)] = BM.predict_b3(d, h, counts[h], fits=fl)
            b3_fits[str(h)] = [f.__dict__ for f in fl]
        val = mem & (per == "validation")

        def pick(model):
            scores = {}
            for k, p in cand[model].items():
                ok = val & np.isfinite(p)
                scores[k] = float(M.log_loss(d.y[ok], p[ok]).mean())
            best = min(scores, key=scores.get)
            return best, scores

        sel = {}
        for mdl in ("B1", "B2", "B3"):
            sel[mdl] = pick(mdl)
        h3 = None if sel["B3"][0] == "None" else float(sel["B3"][0])
        X = BM.feature_matrix(d, target, cand["B3"][sel["B3"][0]])
        b4_store: dict = {}
        log(f"{target}: B4 HMC fits ...")
        cand["B4"] = {"hmc": BM.predict_b4(d, X, PRED_YEARS, seed=7, store=b4_store)}
        cand["B5"] = {str(C): BM.predict_b5(d, X, PRED_YEARS, C) for C in (0.01, 0.1, 1.0, 10.0)}
        sel["B4"] = ("hmc", {})
        sel["B5"] = pick("B5")
        final = {m: cand[m][sel[m][0]] if m in sel else cand[m]["-"] for m in ("B0", "B1", "B2", "B3", "B4", "B5")}
        P = pd.DataFrame(final)
        # common evaluation sample: members, every model has a prediction
        common = mem & np.all(np.isfinite(P.to_numpy()), axis=1)
        summary = {"target": target, "selection": {m: {"chosen": s[0], "validation_log_loss": s[1]} for m, s in sel.items()},
                   "n_events_total": int(len(d)), "periods": {}, "b3_hyper": b3_fits.get(sel["B3"][0], []),
                   "b4_fits": b4_store}
        rows = []
        for pname in ("validation", "test", "extension"):
            mk = common & (per == pname)
            if mk.sum() == 0:
                continue
            res = {}
            for m in P.columns:
                s = M.summarize_binary(d.y[mk], P[m][mk])
                s["reliability_table"] = M.reliability_table(d.y[mk], P[m][mk])
                res[m] = s
                rows.append({"target": target, "period": pname, "model": m,
                             **{k: v for k, v in s.items() if k != "reliability_table"}})
            summary["periods"][pname] = res
        # hypotheses (EPS beats only)
        if target == "eps_beat":
            mk = common & (per == "test")
            wk = weeks(d.anndats[mk])
            ll = {m: M.log_loss(d.y[mk], P[m][mk]) for m in P.columns}
            h1 = M.block_bootstrap(ll["B3"] - ll["B1"], wk, seed=1)
            h2 = M.block_bootstrap(ll["B4"] - ll["B3"], wk, seed=2)
            holm = M.holm({"H1": h1["p_ge_0"], "H2": h2["p_ge_0"]})
            cs = M.calibration_slope(d.y[mk], P["B4"][mk])
            e = M.ece(d.y[mk], P["B4"][mk])
            summary["hypotheses"] = {
                "H1": {"claim": "test log loss B3 < B1 (EPS beats)", **h1, **holm["H1"],
                       "supported": bool(holm["H1"]["reject"] and h1["upper_95"] < 0)},
                "H2": {"claim": "test log loss B4 < B3 (EPS beats)", **h2, **holm["H2"],
                       "supported": bool(holm["H2"]["reject"] and h2["upper_95"] < 0)},
                "H3": {"claim": "B4 calibrated on test: slope CI contains 1 and ECE <= 0.02", **cs, "ece": e,
                       "supported": bool(cs["slope_lo"] <= 1 <= cs["slope_hi"] and e <= 0.02)},
            }
        # by-year test log loss (for the dashboard)
        by_year = []
        for Y in sorted(set(d.anndats.dt.year[common])):
            mk = common & (d.anndats.dt.year.to_numpy() == Y)
            by_year.append({"year": int(Y), "n": int(mk.sum()), "base_rate": float(d.y[mk].mean()),
                            **{m: float(M.log_loss(d.y[mk], P[m][mk]).mean()) for m in P.columns}})
        summary["by_year"] = by_year
        out_all[target] = summary
        write_json(RES / "beat" / f"{target}.json", "beat_summary", summary, experiment_id=f"EXP-A-{target}",
                   config={"targets": target, "half_lives": hls, "b5_C": [0.01, 0.1, 1, 10], "val_years": VAL_YEARS,
                           "test_years": TEST_YEARS}, provenance=PROV_IBES)
        write_csv(RES / "beat" / f"{target}_metrics.csv", "beat_metrics", rows, experiment_id=f"EXP-A-{target}",
                  provenance=PROV_IBES)
        keep = d[["ticker", "pends", "anndats", "sp500", "y"]].copy()
        for m in P.columns:
            keep[m] = P[m].to_numpy()
        keep["period"] = per
        keep.to_parquet(PRIV / f"beat_{target}.parquet", index=False)
        log(f"{target}: done in {time.time() - t0:.0f}s; test log loss "
            + ", ".join(f"{m} {summary['periods'].get('test', {}).get(m, {}).get('log_loss', float('nan')):.4f}" for m in P.columns))
    return out_all


# ======================================================================================== B/C. surprises
def section_surprise(ev: pd.DataFrame, targets: list[str] | None = None) -> dict:
    out = {}
    for key in (targets or list(SM.SURPRISE_TARGETS)):
        t0 = time.time()
        d, info = SM.surprise_sample(ev, key)
        mem = d.sp500.to_numpy()
        per = period_of(d.anndats)
        s1fits, s2fits = {}, {}
        preds = {"S0": SM.predict_s0(d, PRED_YEARS, mem), "S1": SM.predict_s1(d, PRED_YEARS, mem, fits=s1fits)}
        log(f"{key}: S2 Gibbs + grid ...")
        preds["S2"] = SM.predict_s2(d, PRED_YEARS, mem, seed=11, fits=s2fits, return_draws=True)
        qf = preds["S2"].pop("qf")
        common = mem & d.keep.to_numpy() & np.all([np.isfinite(preds[m]["crps"]) for m in preds], axis=0)
        summary = {"target": key, "trim": info, "periods": {}, "s1_fits": s1fits, "s2_fits": s2fits}
        rows = []
        y = d.y.to_numpy()
        for pname in ("validation", "test", "extension"):
            mk = common & (per == pname)
            if mk.sum() == 0:
                continue
            res = {}
            for m, p in preds.items():
                s = M.summarize_continuous(y[mk], p["crps"][mk], p["logscore"][mk], p["pit"][mk], p["q10"][mk],
                                           p["q90"][mk], p["q025"][mk], p["q975"][mk])
                s["pit_hist"] = np.histogram(p["pit"][mk], bins=10, range=(0, 1))[0].tolist()
                s["mean_pred_mean"] = float(np.mean(p["mean"][mk]))
                res[m] = s
                rows.append({"target": key, "period": pname, "model": m, **{k: v for k, v in s.items() if k != "pit_hist"}})
            summary["periods"][pname] = res
        mk = common & (per == "test")
        wk = weeks(d.anndats[mk])
        if key == "rev":
            h4 = M.block_bootstrap(preds["S2"]["crps"][mk] - preds["S1"]["crps"][mk], wk, seed=4)
            summary["hypotheses"] = {"H4": {"claim": "test CRPS S2 < S1 (revenue surprise)", **h4,
                                            "supported": bool(h4["upper_95"] < 0)}}
            # C: accuracy against consensus (all test member events with levels, trimmed sample)
            act = d.sal_actual.to_numpy()
            cons = d.sal_meanest.to_numpy()
            fc = cons * (1 + preds["S2"]["median"])
            ape_m = np.abs(act - fc) / np.abs(act)
            ape_c = np.abs(act - cons) / np.abs(act)
            ok = mk & np.isfinite(ape_m) & np.isfinite(ape_c) & (np.abs(act) > 0)
            h5 = M.block_bootstrap(ape_m[ok] - ape_c[ok], weeks(d.anndats[ok]), seed=5)
            summary["hypotheses"]["H5"] = {"claim": "test MAPE of S2-adjusted revenue forecast < consensus MAPE",
                                           "mape_model": float(ape_m[ok].mean()), "mape_consensus": float(ape_c[ok].mean()),
                                           "medape_model": float(np.median(ape_m[ok])), "medape_consensus": float(np.median(ape_c[ok])),
                                           **h5, "supported": bool(h5["upper_95"] < 0)}
        summary["test_crps_diff_S2_minus_S1"] = M.block_bootstrap(preds["S2"]["crps"][mk] - preds["S1"]["crps"][mk], wk, seed=6)
        out[key] = summary
        write_json(RES / "surprise" / f"{key}.json", "surprise_summary", summary, experiment_id=f"EXP-B-{key}",
                   config={"trim": info["trim_bound"], "years": PRED_YEARS}, provenance=PROV_IBES)
        write_csv(RES / "surprise" / f"{key}_metrics.csv", "surprise_metrics", rows, experiment_id=f"EXP-B-{key}",
                  provenance=PROV_IBES)
        keepcols = d[["ticker", "pends", "anndats", "sp500", "y", "keep"]].copy()
        keepcols["period"] = per
        for m, p in preds.items():
            for k in ("mean", "median", "crps", "logscore", "pit", "q10", "q90", "p_pos", "sd"):
                keepcols[f"{m}_{k}"] = p[k]
        keepcols.to_parquet(PRIV / f"surprise_{key}.parquet", index=False)
        np.save(PRIV / f"surprise_{key}_qf.npy", qf)
        log(f"{key}: done in {time.time() - t0:.0f}s; test CRPS " + ", ".join(
            f"{m} {summary['periods'].get('test', {}).get(m, {}).get('crps', float('nan')):.5f}" for m in preds))
    return out


# ============================================================================================ E. reaction
def reaction_sample(ev: pd.DataFrame) -> pd.DataFrame:
    d = ev[ev.sp500 & ev.car_0_1.notna() & ev.eps_meanest.notna() & (ev.eps_numest >= 2)].copy()
    d = d[(d.anndats >= "2004-01-01") & (d.anndats <= "2025-12-31")]
    return d.sort_values("anndats").reset_index(drop=True)


def section_reaction(ev: pd.DataFrame) -> dict:
    from bec.reaction.model import NEWS, fit_reaction, reaction_features, unconditional_t
    d = reaction_sample(ev)
    X = reaction_features(d)
    y = d.car_0_1.to_numpy()
    tr = (d.anndats <= "2018-12-31").to_numpy()
    te = (d.anndats >= "2019-01-01").to_numpy()
    log(f"reaction: train {tr.sum()} test {te.sum()}")
    r0 = unconditional_t(y[tr])
    r1 = fit_reaction(X[tr], y[tr], kind="normal")
    r2 = fit_reaction(X[tr], y[tr], kind="t", seed=3)
    rng = np.random.default_rng(0)
    yt = y[te]
    lp = {"R0": r0.logpdf(yt), "R1": r1.logpdf(X[te], yt), "R2": r2.logpdf(X[te], yt)}
    mean = {"R0": np.full(yt.size, r0.mean()), "R1": r1.predict_mean(X[te]), "R2": r2.predict_mean(X[te])}
    df0, loc0, sc0 = r0.kwds.get("df", None) or r0.args[0], r0.args[1], r0.args[2]
    crps = {"R0": M.crps_t(yt, loc0, sc0, df0)}
    s1, nu1 = r1.residual_scale()
    crps["R1"] = M.crps_t(yt, mean["R1"], s1, nu1)
    sims = r2.sample_predictive(X[te], rng, n=400)
    crps["R2"] = np.array([M.crps_sample(v, s) for v, s in zip(yt, sims)])
    pit = {"R1": r1.cdf(X[te], yt), "R2": r2.cdf(X[te], yt), "R0": r0.cdf(yt)}
    wk = weeks(d.anndats[te])
    h6 = M.block_bootstrap(lp["R2"] - lp["R1"], wk, seed=6)
    se0 = (yt - mean["R0"]) ** 2
    se2 = (yt - mean["R2"]) ** 2
    r2_oos = 1 - se2.sum() / se0.sum()
    h7 = M.block_bootstrap(se0 - se2, wk, seed=7)
    # coefficients: train fit and a descriptive refit on the test period
    r2_test = fit_reaction(X[te], y[te], kind="t", seed=4)
    def coef_table(model):
        B = model.draws["beta"]
        return [{"feature": f, "mean": float(B[:, j].mean()), "lo": float(np.quantile(B[:, j], 0.025)),
                 "hi": float(np.quantile(B[:, j], 0.975)), "std_effect": float(B[:, j].mean() * model.scale[f])}
                for j, f in enumerate(X.columns)]
    summary = {
        "n_train": int(tr.sum()), "n_test": int(te.sum()),
        "test": {m: {"log_score": float(np.mean(lp[m])), "crps": float(np.mean(crps[m])), "pit_ks": M.pit_ks(pit[m]),
                     "pit_hist": np.histogram(pit[m], bins=10, range=(0, 1))[0].tolist()} for m in lp},
        "r2_nu_median": float(np.median(r2.draws["nu"])), "r1_residual_sd": s1,
        "oos_r2_R2": float(r2_oos), "oos_r2_R1": float(1 - ((yt - mean["R1"]) ** 2).sum() / se0.sum()),
        "coefficients_train": coef_table(r2), "coefficients_test_refit": coef_table(r2_test),
        "hypotheses": {
            "H6": {"claim": "test log predictive density R2 > R1", **h6, "supported": bool(h6["lower_95"] > 0)},
            "H7": {"claim": "R2 out-of-sample R^2 > 0", "oos_r2": float(r2_oos), **h7, "supported": bool(h7["lower_95"] > 0)},
        },
        "news_means_train": {c: float(r2.transform(X[tr])[:, list(X.columns).index(c)].mean()) for c in NEWS},
    }
    # response curve for the dashboard: CAR vs EPS surprise (others at 0 / training means)
    grid = np.linspace(float(r2.lo["eps_neg"]), float(r2.hi["eps_pos"]), 41)
    B = r2.draws["beta"]
    j_pos, j_neg, j_c = list(X.columns).index("eps_pos"), list(X.columns).index("eps_neg"), 0
    curve = B[:, j_c][:, None] + np.outer(B[:, j_pos], np.maximum(grid, 0)) + np.outer(B[:, j_neg], np.minimum(grid, 0))
    summary["eps_response_curve"] = {"x": grid.tolist(), "mean": curve.mean(0).tolist(),
                                     "lo": np.quantile(curve, 0.05, axis=0).tolist(), "hi": np.quantile(curve, 0.95, axis=0).tolist()}
    write_json(RES / "reaction" / "reaction.json", "reaction_summary", summary, experiment_id="EXP-E-reaction",
               config={"train": "2004-2018", "test": "2019-2025", "features": list(X.columns)}, provenance=PROV_IBES)
    write_csv(RES / "reaction" / "coefficients.csv", "reaction_coefficients",
              [{"period": "train", **r} for r in summary["coefficients_train"]] +
              [{"period": "test_refit", **r} for r in summary["coefficients_test_refit"]],
              experiment_id="EXP-E-reaction", provenance=PROV_IBES)
    import pickle
    (PRIV / "reaction_r2.pkl").write_bytes(pickle.dumps(r2))
    log(f"reaction: R2 nu {summary['r2_nu_median']:.1f}; test log score R0 {summary['test']['R0']['log_score']:.4f} "
        f"R1 {summary['test']['R1']['log_score']:.4f} R2 {summary['test']['R2']['log_score']:.4f}; OOS R2 {r2_oos:.4f}")
    return summary


# ============================================================================================ F. decision
def section_decision(ev: pd.DataFrame) -> dict:
    import pickle
    from bec.inference.montecarlo import nearest_correlation, spearman_to_pearson
    from bec.reaction.model import NEWS, reaction_features
    from bec.research import decision as D
    r2 = pickle.loads((PRIV / "reaction_r2.pkl").read_bytes())
    d = reaction_sample(ev)
    te = d[(d.anndats >= "2019-01-01")].copy().reset_index(drop=True)
    tr = d[(d.anndats <= "2018-12-31")]
    order = ["eps", "rev", "gm"]
    qf = {}
    for key in order:
        sp = pd.read_parquet(PRIV / f"surprise_{key}.parquet")
        q = np.load(PRIV / f"surprise_{key}_qf.npy")
        sp["row"] = np.arange(len(sp))
        m = te[["ticker", "pends"]].merge(sp[["ticker", "pends", "row"]], on=["ticker", "pends"], how="left")
        arr = np.full((len(te), q.shape[1]), np.nan)
        ok = m.row.notna().to_numpy()
        arr[ok] = q[m.row[ok].astype(int).to_numpy()]
        qf[key] = arr
    cols = {"eps": "eps_surp_price", "rev": "rev_surp_pct", "gm": "gm_surp_pp"}
    caps = {k: SM.SURPRISE_TARGETS[k][2] for k in order}
    sub = tr[[cols[k] for k in order]].copy()
    for k in order:
        sub = sub[sub[cols[k]].abs() <= caps[k]]
    rho_s = stats.spearmanr(sub.dropna().to_numpy()).statistic
    corr = nearest_correlation(spearman_to_pearson(np.asarray(rho_s)))
    np.fill_diagonal(corr, 1.0)
    base = reaction_features(te)
    for c in ("eps_pos", "eps_neg", "rev_pos", "rev_neg", "gm", "has_gm"):
        base[c] = 0.0
    news_means = json.loads((RES / "reaction" / "reaction.json").read_text())["payload"]["news_means_train"]
    news_means = {k: v for k, v in news_means.items() if k not in ("eps_pos", "eps_neg", "rev_pos", "rev_neg", "gm", "has_gm")}
    log(f"decision: simulating {len(te)} events ...")
    sim = D.simulate_expected_reactions(base, qf, SM.QF_LEVELS, corr, order, r2, np.random.default_rng(8), n=400,
                                        news_means=news_means)
    cost = D.event_costs(te)
    pos = D.positions(sim, cost)
    ret = te.car_0_1.to_numpy()
    books, stats_out = {}, {}
    for k, p in pos.items():
        books[k] = D.daily_book(te, p, ret, cost, "2019-01-01", "2025-12-31")
        net = p * ret - np.abs(p) * cost
        stats_out[k] = D.strategy_stats(books[k], p, net, p * ret)
    wk = (books["F2"].index.isocalendar().year * 100 + books["F2"].index.isocalendar().week).to_numpy()

    def sharpe(x):
        sd = x.std(ddof=1)
        return x.mean() / sd * np.sqrt(252) if sd > 0 else 0.0

    diff = pd.DataFrame({"F2": books["F2"].to_numpy(), "F1": books["F1"].to_numpy(), "w": wk})
    rng = np.random.default_rng(9)
    uw = np.unique(wk)
    idx = {w: np.flatnonzero(wk == w) for w in uw}
    boots = []
    for _ in range(2000):
        pick = rng.choice(uw, size=uw.size, replace=True)
        ii = np.concatenate([idx[w] for w in pick])
        boots.append(sharpe(diff.F2.to_numpy()[ii]) - sharpe(diff.F1.to_numpy()[ii]))
    boots = np.asarray(boots)
    sd_obs = sharpe(diff.F2.to_numpy()) - sharpe(diff.F1.to_numpy())
    summary = {"n_events": int(len(te)), "copula_corr": corr.tolist(), "copula_order": order,
               "strategies": stats_out,
               "expected_vs_realised": {"corr_exp_ret_car": float(np.corrcoef(sim.exp_ret, ret)[0, 1]),
                                        "corr_plugin_car": float(np.corrcoef(sim.plugin_ret, ret)[0, 1]),
                                        "mean_exp_ret": float(sim.exp_ret.mean()), "mean_plugin": float(sim.plugin_ret.mean()),
                                        "mean_jensen_gap": float((sim.exp_ret - sim.plugin_ret).mean())},
               "mean_cost": float(cost.mean()),
               "hypotheses": {
                   "H8": {"claim": "F2 mean daily net return > 0 (test)", **{k: stats_out["F2"][k] for k in ("mean_daily_net", "nw_t", "p_one_sided")},
                          "supported": bool(stats_out["F2"]["p_one_sided"] < 0.05)},
                   "H9": {"claim": "F2 net Sharpe > F1 net Sharpe", "diff": float(sd_obs),
                          "lo": float(np.quantile(boots, 0.025)), "hi": float(np.quantile(boots, 0.975)),
                          "lower_95": float(np.quantile(boots, 0.05)), "p_le_0": float(np.mean(boots <= 0)),
                          "supported": bool(np.quantile(boots, 0.05) > 0)}}}
    # cumulative net curves (weekly) for the dashboard
    summary["cumulative"] = {k: {"dates": [str(x.date()) for x in v.resample("W").sum().index],
                                 "cum": np.cumsum(v.resample("W").sum().to_numpy()).tolist()} for k, v in books.items()}
    # calibration of the expected-return forecasts: realised CAR by decile of expected return
    q = pd.qcut(sim.exp_ret.rank(method="first"), 10, labels=False)
    summary["deciles"] = [{"decile": int(k), "mean_expected": float(sim.exp_ret[q == k].mean()),
                           "mean_realised": float(ret[q == k].mean()), "n": int((q == k).sum())} for k in range(10)]
    write_json(RES / "decision" / "decision.json", "decision_summary", summary, experiment_id="EXP-F-decision",
               config={"kelly_fraction": 0.25, "commission": D.COMMISSION, "draws": 400}, provenance=PROV_IBES)
    write_csv(RES / "decision" / "strategies.csv", "decision_strategies",
              [{"strategy": k, **v} for k, v in stats_out.items()], experiment_id="EXP-F-decision", provenance=PROV_IBES)
    log("decision: " + "; ".join(f"{k} Sharpe {v['sharpe_net']:.2f} t {v['nw_t']:.2f} trades {v['n_trades']}"
                                 for k, v in stats_out.items()))
    return summary


# ================================================================== D. driver model vs consensus (exploratory)
def section_drivers(ev: pd.DataFrame) -> dict:
    """History-only revenue driver forecast vs the consensus-based S2 distribution vs their fusion (test years).

    Driver: log year-over-year revenue growth ~ AR(1), conjugate NIG regression on the last 24 quarters of I/B/E/S
    revenue actuals announced before the origin, weakly informative default prior (the Compustat population prior
    was estimated with data through 2026 and would leak). Fusion: precision-weighted combination of the two
    predictive means treated as independent Gaussian measurements (they are not fully independent - exploratory).
    """
    from bec.forecast.drivers import DEFAULT_SPECS, default_prior
    from bec.inference.regression import NIGRegression
    spec = next(s for s in DEFAULT_SPECS if s.name == "rev_growth")
    prior = default_prior(spec, 0.1)
    s2 = pd.read_parquet(PRIV / "surprise_rev.parquet")
    d, _ = SM.surprise_sample(ev, "rev")
    d = d.merge(s2[["ticker", "pends", "S2_mean", "S2_sd", "S2_crps"]], on=["ticker", "pends"], how="left")
    hist = ev[ev.sal_actual.notna()][["ticker", "pends", "anndats", "sal_actual"]].sort_values("pends")
    by_t = {t: g for t, g in hist.groupby("ticker")}
    test = d[d.sp500 & d.keep & (d.anndats >= "2019-01-01") & (d.anndats <= "2025-12-31") & d.S2_crps.notna()]
    rng = np.random.default_rng(13)
    rows = []
    for r in test.itertuples():
        g = by_t.get(r.ticker)
        if g is None:
            continue
        past = g[g.anndats < r.origin].drop_duplicates("pends", keep="last").set_index("pends").sal_actual
        past = past[past > 0]
        base_q = r.pends - pd.offsets.QuarterEnd(4)
        if len(past) < 16 or base_q not in past.index:
            continue
        q = past.index.to_period("Q")
        s = pd.Series(past.to_numpy(), index=q)
        s = s[~s.index.duplicated(keep="last")]          # 52/53-week calendars: two period ends in one quarter
        full = s.reindex(pd.period_range(q.min(), q.max(), freq="Q"))
        growth = np.log(full / full.shift(4)).dropna()
        if len(growth) < 10:
            continue
        y = growth.to_numpy()[1:][-24:]
        x1 = growth.to_numpy()[:-1][-24:]
        X = np.column_stack([np.ones_like(x1), x1])
        s2_hat = max(float(np.var(y, ddof=1)), 1e-6)
        post = NIGRegression(prior.m, prior.beta_cov / s2_hat, prior.a, (prior.a - 1) * s2_hat).update(X, y)
        last_g = growth.to_numpy()[-1]
        pred = post.predictive(np.array([[1.0, last_g]]))
        draws = pred.rvs(size=2000, random_state=rng).ravel()
        rev_draws = float(past.loc[base_q]) * np.exp(np.clip(draws, -2, 2))
        sd = rev_draws / r.sal_meanest - 1.0
        md, vd = float(np.median(sd)), float((np.quantile(sd, 0.75) - np.quantile(sd, 0.25)) / 1.349) ** 2
        mc, vc = float(r.S2_mean), float(r.S2_sd) ** 2
        vf = 1.0 / (1.0 / max(vd, 1e-10) + 1.0 / max(vc, 1e-10))
        mf = vf * (md / max(vd, 1e-10) + mc / max(vc, 1e-10))
        rows.append({"week": r.anndats.isocalendar().year * 100 + r.anndats.isocalendar().week, "y": r.y,
                     "crps_driver": M.crps_sample(r.y, sd), "crps_consensus_s2": r.S2_crps,
                     "crps_fusion": float(M.crps_normal(r.y, mf, np.sqrt(vf))),
                     "ae_driver": abs(r.y - md), "ae_consensus": abs(r.y - 0.0), "ae_s2": abs(r.y - mc), "w_driver": vf / max(vd, 1e-10)})
    R_ = pd.DataFrame(rows)
    out = {"n": int(len(R_)), "mean_crps": {k: float(R_[k].mean()) for k in ("crps_driver", "crps_consensus_s2", "crps_fusion")},
           "mean_abs_error_pct_points": {k: float(R_[k].mean() * 100) for k in ("ae_driver", "ae_consensus", "ae_s2")},
           "mean_weight_on_driver_in_fusion": float(R_.w_driver.mean()),
           "fusion_minus_consensus": M.block_bootstrap(R_.crps_fusion - R_.crps_consensus_s2, R_.week, seed=21),
           "driver_minus_consensus": M.block_bootstrap(R_.crps_driver - R_.crps_consensus_s2, R_.week, seed=22),
           "note": "exploratory (pre-registration section D); revenue only; trimmed test sample with >= 16 quarters of history"}
    write_json(RES / "drivers" / "drivers_vs_consensus.json", "drivers_vs_consensus", out, experiment_id="EXP-D-drivers",
               config={"driver": "rev_growth AR(1) NIG, default prior, 24 quarters", "draws": 2000}, provenance=PROV_IBES)
    log(f"drivers: n {out['n']}; CRPS driver {out['mean_crps']['crps_driver']:.5f} consensus+S2 "
        f"{out['mean_crps']['crps_consensus_s2']:.5f} fusion {out['mean_crps']['crps_fusion']:.5f}")
    return out


# ===================================================== E2. management commentary: press-release tone (exploratory)
def section_tone(ev: pd.DataFrame) -> dict:
    """Does the tone of the earnings press release explain announcement returns beyond the numbers?

    Releases: locally cached 8-K item 2.02 filings of the semiconductor companies in the earnings-engine project
    (public EDGAR data; directory from BEC_RELEASES_DIR, default ../earnings-engine/data/derived/releases).
    Each is matched to the panel event of the same company (Compustat CIK) whose announcement date is within one
    day of the filing's acceptance date (US Eastern). Reaction model R2 (Student-t, Gibbs) with and without tone,
    fitted 2009-2018 and scored on 2019-2025 conditional on the realised news, exactly like section E.
    """
    import os
    from bec.reaction.model import fit_reaction, reaction_features
    from bec.reaction.tone import load_lm, read_release_cache, tone
    rel_dir = Path(os.environ.get("BEC_RELEASES_DIR", ROOT.parent / "earnings-engine" / "data" / "derived" / "releases"))
    if not rel_dir.exists():
        raise SystemExit(f"release cache not found at {rel_dir} (set BEC_RELEASES_DIR)")
    lm = load_lm()
    rel = read_release_cache(rel_dir)
    log(f"tone: {len(rel)} releases from {rel.cik.nunique()} companies")
    tones = pd.DataFrame([tone(t, lm) for t in rel.text])
    rel = pd.concat([rel.drop(columns=["text"]), tones], axis=1)
    rel["ann_et"] = rel.acceptance_utc.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    rel = rel[rel.n_words >= 100].sort_values(["cik", "ann_et"])
    # abnormal tone: deviation from the company's own earlier releases (at least four)
    g = rel.groupby("cik").net_tone
    prior_mean = g.transform(lambda s: s.shift(1).expanding(min_periods=4).mean())
    rel["abn_tone"] = rel.net_tone - prior_mean
    comp = pd.read_parquet(ROOT / "data" / "raw" / "wrds" / "comp_company.parquet")[["gvkey", "cik"]].dropna()
    comp["cik"] = pd.to_numeric(comp.cik, errors="coerce")
    e = ev[ev.car_0_1.notna() & ev.eps_meanest.notna() & (ev.eps_numest >= 2) & ev.gvkey.notna()].merge(comp, on="gvkey")
    e = e[e.cik.isin(set(rel.cik))]
    m = e[["ticker", "pends", "anndats", "cik"]].merge(rel[["cik", "ann_et", "accn", "net_tone", "abn_tone", "uncertainty", "n_words"]], on="cik")
    m["gap"] = (m.ann_et - m.anndats).dt.days
    m = m[m.gap.between(-1, 1)]
    m["absgap"] = m.gap.abs()
    m = m.sort_values(["ticker", "pends", "absgap"]).drop_duplicates(["ticker", "pends"]).drop_duplicates("accn")
    d = e.merge(m[["ticker", "pends", "net_tone", "abn_tone", "uncertainty", "n_words"]], on=["ticker", "pends"])
    d = d[(d.anndats >= "2009-01-01") & (d.anndats <= "2025-12-31")].sort_values("anndats").reset_index(drop=True)
    log(f"tone: {len(d)} matched events, {d.ticker.nunique()} companies")
    X0 = reaction_features(d)
    y = d.car_0_1.to_numpy()
    tr = (d.anndats <= "2018-12-31").to_numpy()
    te = ~tr
    mu, sd = d.loc[tr, "net_tone"].mean(), d.loc[tr, "net_tone"].std()
    d["tone_z"] = (d.net_tone - mu) / sd
    amu, asd = d.loc[tr, "abn_tone"].mean(), d.loc[tr, "abn_tone"].std()
    d["abn_tone_z"] = ((d.abn_tone - amu) / asd)
    variants = {"numbers only": X0,
                "numbers + tone": X0.assign(tone=d.tone_z.to_numpy()),
                "numbers + abnormal tone": X0.assign(abn_tone=d.abn_tone_z.fillna(0.0).to_numpy(),
                                                     has_abn=d.abn_tone_z.notna().astype(float).to_numpy())}
    res, lp = {}, {}
    for k, X in variants.items():
        mdl = fit_reaction(X[tr], y[tr], kind="t", seed=31, n_draws=1500, n_warmup=500)
        lp[k] = mdl.logpdf(X[te], y[te])
        mean_te = mdl.predict_mean(X[te])
        B = mdl.draws["beta"]
        coefs = {}
        for f in ("tone", "abn_tone"):
            if f in X.columns:
                j = list(X.columns).index(f)
                coefs[f] = {"mean": float(B[:, j].mean()), "lo": float(np.quantile(B[:, j], 0.025)),
                            "hi": float(np.quantile(B[:, j], 0.975)), "per_sd_bp": float(B[:, j].mean() * 1e4)}
        full = fit_reaction(X, y, kind="t", seed=32, n_draws=1500, n_warmup=500)
        Bf = full.draws["beta"]
        coefs_full = {}
        for f in ("tone", "abn_tone"):
            if f in X.columns:
                j = list(X.columns).index(f)
                coefs_full[f] = {"mean": float(Bf[:, j].mean()), "lo": float(np.quantile(Bf[:, j], 0.025)),
                                 "hi": float(np.quantile(Bf[:, j], 0.975)), "per_sd_bp": float(Bf[:, j].mean() * 1e4)}
        res[k] = {"test_log_score": float(np.mean(lp[k])),
                  "oos_r2": float(1 - np.sum((y[te] - mean_te) ** 2) / np.sum((y[te] - y[tr].mean()) ** 2)),
                  "coef_train": coefs, "coef_full_sample": coefs_full}
    wk = weeks(d.anndats[te])
    out = {"n_events": int(len(d)), "n_train": int(tr.sum()), "n_test": int(te.sum()), "companies": int(d.ticker.nunique()),
           "releases_read": int(len(rel)), "tone_train_mean": float(mu), "tone_train_sd": float(sd),
           "corr_tone_eps_surprise": float(d[["net_tone", "eps_surp_price"]].corr().iloc[0, 1]),
           "corr_tone_rev_surprise": float(d[["net_tone", "rev_surp_pct"]].corr().iloc[0, 1]),
           "corr_tone_guidance": float(d[["net_tone", "nextq_sal_guide_surp"]].corr().iloc[0, 1]),
           "variants": res,
           "log_score_gain_tone": M.block_bootstrap(lp["numbers + tone"] - lp["numbers only"], wk, seed=41),
           "log_score_gain_abnormal_tone": M.block_bootstrap(lp["numbers + abnormal tone"] - lp["numbers only"], wk, seed=42),
           "note": "exploratory (pre-registration section E): semiconductor companies with locally cached 8-K releases; "
                   "Loughran-McDonald net tone = 100 x (positive - negative) / words after removing tables, contacts and safe-harbour text"}
    write_json(RES / "reaction" / "tone_study.json", "tone_study", out, experiment_id="EXP-E2-tone",
               config={"train": "2009-2018", "test": "2019-2025", "dictionary": lm.version, "match_window_days": 1},
               provenance=["ibes", "crsp"] + ["sec"])
    log("tone: " + "; ".join(f"{k}: test LS {v['test_log_score']:.4f} R2 {v['oos_r2']:.4f}" for k, v in res.items()))
    return out


# =================================== K. management tone in every S&P 500 earnings release (pre-registered addendum 4)
TONE_START = "2004-08-23"                       # first day of 8-K item 2.02
TONE_MATCHES = ROOT / "data" / "processed" / "release_matches.parquet"


def _ee_releases() -> Path:
    """The exploratory semiconductor study's release cache: a sibling ``earnings-engine`` checkout (searched upward,
    so a git worktree inside this repository finds it too) or ``BEC_EE_RELEASES``."""
    import os
    if os.environ.get("BEC_EE_RELEASES"):
        return Path(os.environ["BEC_EE_RELEASES"])
    for p in ROOT.parents:
        c = p / "earnings-engine" / "data" / "derived" / "releases"
        if c.exists():
            return c
    return ROOT.parent / "earnings-engine" / "data" / "derived" / "releases"


EE_RELEASES = _ee_releases()


def _coefs(B: np.ndarray, X: pd.DataFrame, cols) -> dict:
    out = {}
    for f in cols:
        if f in X.columns:
            j = list(X.columns).index(f)
            out[f] = {"mean": float(B[:, j].mean()), "lo": float(np.quantile(B[:, j], 0.025)),
                      "hi": float(np.quantile(B[:, j], 0.975)), "per_sd_bp": float(B[:, j].mean() * 1e4)}
    return out


def _tone_fit(X: pd.DataFrame, y: np.ndarray, tr: np.ndarray, te: np.ndarray, cols=(), kind: str = "t", seed: int = 61):
    """Fit on ``tr``, score ``te``: log predictive densities, predictive means and training coefficients.

    Stops if a feature is constant in the fitting rows but not in the scored ones: its coefficient would be
    unidentified (flat prior), and R2's predictive mean, an average of Gibbs draws, would carry its noise."""
    from bec.reaction.model import fit_reaction
    xt, xs = X[tr], X[te]
    bad = [c for c in X.columns if c != "const" and xt[c].nunique() <= 1 and (xs[c] != xt[c].iloc[0]).any()]
    if bad:
        raise SystemExit(f"tone_sp500: {bad} constant in the fitting rows but not in the scored rows")
    mdl = fit_reaction(X[tr], y[tr], kind=kind, seed=seed, n_draws=1500, n_warmup=500)
    lp = mdl.logpdf(X[te], y[te])
    mean = mdl.predict_mean(X[te])
    return lp, mean, _coefs(mdl.coef_draws(2000, np.random.default_rng(seed)), X, cols)


def section_tone_sp500(ev: pd.DataFrame) -> dict:
    """Pre-registered (reports/PREREGISTRATION_ADDENDUM_TONE.md): does press-release tone add to the reaction model
    once the numbers and guidance are known, on every S&P 500 announcement since 8-K item 2.02 began?

    Releases: ``scripts/fetch_releases.py`` (EDGAR, cache in data/raw/releases or ``BEC_RELEASES_DIR``; matches in
    data/processed/release_matches.parquet). Model: section E's R2 (Student-t regression, Gibbs) with and without
    tone, fitted on 2004-08-23..2018 and scored on 2019-2025 conditional on the realised news. HT1/HT3: log-score
    gain of net tone / abnormal tone; HT2: squared-error gain of net tone; weekly block bootstrap, Holm across the three.
    """
    import os
    from bec.reaction.model import fit_reaction, reaction_features
    from bec.reaction.tone import abnormal_tone, load_lm, release_tones
    t0 = time.time()
    rel_dir = Path(os.environ.get("BEC_RELEASES_DIR") or ROOT / "data" / "raw" / "releases")
    matches = pd.read_parquet(TONE_MATCHES)
    if matches.duplicated(["ticker", "pends"]).any() or matches.accn.duplicated().any():
        raise SystemExit("tone_sp500: duplicate rows in the release matches; rerun scripts/fetch_releases.py match")
    lm = load_lm()
    rel = release_tones(rel_dir, lm, fallback_first=True, raw=True, accns=set(matches.accn))
    n_text = len(rel)
    log(f"tone_sp500: {n_text:,} matched releases with text from {rel.cik.nunique()} companies ({time.time() - t0:.0f}s)")
    rel = rel[rel.n_words >= 100].copy()
    rel["abn_tone"] = abnormal_tone(rel)
    base = reaction_sample(ev)
    base = base[base.anndats >= TONE_START]
    d = base.merge(matches[["ticker", "pends", "accn", "gap"]], on=["ticker", "pends"])
    d = d.merge(rel[["accn", "cik", "net_tone", "abn_tone", "pos_share", "neg_share", "uncertainty", "n_words",
                     "raw_net_tone"]], on="accn").sort_values(["anndats", "ticker"]).reset_index(drop=True)
    tr = (d.anndats <= "2018-12-31").to_numpy()
    te = (d.anndats >= "2019-01-01").to_numpy()
    log(f"tone_sp500: {len(d):,} announcements ({tr.sum():,} train, {te.sum():,} test), {d.ticker.nunique()} companies")

    def zs(col: str, mask: np.ndarray) -> tuple[pd.Series, dict]:
        mu, sd = float(d.loc[mask, col].mean()), float(d.loc[mask, col].std())
        return (d[col] - mu) / sd, {"mean": mu, "sd": sd}

    d["tone_z"], tone_std = zs("net_tone", tr)
    d["abn_z"], abn_std = zs("abn_tone", tr)
    X0 = reaction_features(d)
    y = d.car_0_1.to_numpy()
    Xt = X0.assign(tone=d.tone_z.to_numpy())
    Xa = X0.assign(abn_tone=d.abn_z.fillna(0.0).to_numpy(), has_abn=d.abn_z.notna().astype(float).to_numpy())
    variants = {"numbers only": (X0, ()), "numbers + tone": (Xt, ("tone",)),
                "numbers + abnormal tone": (Xa, ("abn_tone", "has_abn"))}
    res, lp, mean = {}, {}, {}
    sst = float(((y[te] - y[tr].mean()) ** 2).sum())
    for k, (X, cols) in variants.items():
        lp[k], mean[k], c_tr = _tone_fit(X, y, tr, te, cols, seed=61)
        full = fit_reaction(X, y, kind="t", seed=62, n_draws=1500, n_warmup=500)
        refit = fit_reaction(X[te], y[te], kind="t", seed=63, n_draws=1500, n_warmup=500)
        res[k] = {"test_log_score": float(lp[k].mean()), "test_mse": float(((y[te] - mean[k]) ** 2).mean()),
                  "oos_r2": float(1 - ((y[te] - mean[k]) ** 2).sum() / sst), "nu_median_full": float(np.median(full.draws["nu"])),
                  "coef_train": c_tr, "coef_full_sample": _coefs(full.draws["beta"], X, cols),
                  "coef_test_refit": _coefs(refit.draws["beta"], X, cols)}
        log(f"tone_sp500: {k}: test log score {res[k]['test_log_score']:.5f}, OOS R2 {res[k]['oos_r2']:.5f}")
    wk = weeks(d.anndats[te])
    se0 = (y[te] - mean["numbers only"]) ** 2
    ht1 = M.block_bootstrap(lp["numbers + tone"] - lp["numbers only"], wk, seed=71)
    ht2 = M.block_bootstrap(se0 - (y[te] - mean["numbers + tone"]) ** 2, wk, seed=72)
    ht3 = M.block_bootstrap(lp["numbers + abnormal tone"] - lp["numbers only"], wk, seed=73)
    holm = M.holm({"HT1": ht1["p_le_0"], "HT2": ht2["p_le_0"], "HT3": ht3["p_le_0"]})

    def supported(k: str, b: dict) -> bool:           # an empty or undefined comparison never counts as support
        return bool(holm[k]["reject"]) and bool(np.isfinite(b["estimate"]))

    hyps = {
        "HT1": {"claim": "net tone raises R2's test log score (2019-2025)", **ht1, **holm["HT1"],
                "supported": supported("HT1", ht1)},
        "HT2": {"claim": "net tone lowers the squared error of R2's predictive mean (2019-2025)", **ht2, **holm["HT2"],
                "r2_gain": res["numbers + tone"]["oos_r2"] - res["numbers only"]["oos_r2"],
                # the same interval in R^2 units: mean squared-error gain / mean squared deviation from the training mean
                "r2_gain_lo": float(ht2["lo"] * te.sum() / sst), "r2_gain_hi": float(ht2["hi"] * te.sum() / sst),
                "supported": supported("HT2", ht2)},
        "HT3": {"claim": "abnormal tone (vs the company's earlier releases) raises R2's test log score (2019-2025)",
                **ht3, **holm["HT3"], "supported": supported("HT3", ht3)},
    }

    # ---- pre-specified descriptive summaries (no hypothesis)
    corr = {nm: float(d[["net_tone", c]].corr().iloc[0, 1]) for nm, c in
            (("eps_surprise", "eps_surp_price"), ("revenue_surprise", "rev_surp_pct"),
             ("next_quarter_revenue_guidance", "nextq_sal_guide_surp"), ("fiscal_year_eps_guidance", "fy_eps_guide_surp"))}
    yr = d.anndats.dt.year
    by_year = [{"year": int(t), "n": int((yr == t).sum()), "mean_net_tone": float(d.net_tone[yr == t].mean()),
                "sd_net_tone": float(d.net_tone[yr == t].std()), "share_positive": float((d.net_tone[yr == t] > 0).mean()),
                "median_words": float(d.n_words[yr == t].median())} for t in sorted(yr.unique())]
    cut = np.quantile(d.tone_z[tr], np.linspace(0.1, 0.9, 9))
    dec = np.searchsorted(cut, d.tone_z[te].to_numpy(), side="right")
    resid = y[te] - mean["numbers only"]
    deciles = [{"decile": int(k + 1), "n": int((dec == k).sum()), "mean_tone_z": float(d.tone_z[te][dec == k].mean()),
                "mean_car": float(y[te][dec == k].mean()), "mean_residual": float(resid[dec == k].mean()),
                "se_residual": float(resid[dec == k].std(ddof=1) / np.sqrt(max((dec == k).sum(), 1)))} for k in range(10)]

    # ---- robustness (addendum 4; each: same comparison, net tone vs numbers only)
    def compare(Xb, Xn, y_, trm, tem, cols=("tone",), kind="t", seed=81, boot_seed=91) -> dict:
        ok = np.isfinite(y_)
        trm, tem = trm & ok, tem & ok
        lpb, mb, _ = _tone_fit(Xb, y_, trm, tem, (), kind=kind, seed=seed)
        lpn, mn, cn = _tone_fit(Xn, y_, trm, tem, cols, kind=kind, seed=seed)
        g = M.block_bootstrap(lpn - lpb, weeks(d.anndats[tem]), seed=boot_seed)
        sst_ = float(((y_[tem] - y_[trm].mean()) ** 2).sum())
        return {"n_train": int(trm.sum()), "n_test": int(tem.sum()), "log_score_gain": g,
                "r2_gain": float((((y_[tem] - mb) ** 2).sum() - ((y_[tem] - mn) ** 2).sum()) / sst_), "coef_train": cn}

    rob = {}
    near = (d.gap.abs() <= 1).to_numpy()
    rob["match within +-1 day"] = compare(X0, Xt, y, tr & near, te & near)
    rob["CAR[-1,+1]"] = compare(X0, Xt, d.car_m1_1.to_numpy(dtype=float), tr, te)
    rob["R1 normal regression"] = compare(X0, Xt, y, tr, te, kind="normal")
    pz, _ = zs("pos_share", tr)
    nz, _ = zs("neg_share", tr)
    rob["positive and negative shares"] = compare(X0, X0.assign(pos=pz.to_numpy(), neg=nz.to_numpy()), y, tr, te,
                                                  cols=("pos", "neg"))
    tr2 = (d.anndats <= "2014-12-31").to_numpy()
    te2 = ((d.anndats >= "2015-01-01") & (d.anndats <= "2018-12-31")).to_numpy()
    t2, _ = zs("net_tone", tr2)
    rob["fit 2004-2014, score 2015-2018"] = compare(X0, X0.assign(tone=t2.to_numpy()), y, tr2, te2)
    rz, _ = zs("raw_net_tone", tr)
    rob["uncleaned text"] = compare(X0, X0.assign(tone=rz.to_numpy()), y, tr, te)
    ee_ciks: set[int] = set()
    if EE_RELEASES.exists():
        import gzip
        for f in EE_RELEASES.glob("*/*.json.gz"):
            try:
                ee_ciks.add(int(json.loads(gzip.decompress(f.read_bytes()))["cik"]))
            except Exception:
                continue
    if ee_ciks:
        fresh = (~d.cik.isin(ee_ciks)).to_numpy()
        rob["excluding the exploratory study's companies"] = {**compare(X0, Xt, y, tr & fresh, te & fresh),
                                                              "companies_excluded": int(d.cik[~fresh].nunique())}
    else:
        log(f"tone_sp500: WARNING exploratory release cache not found at {EE_RELEASES}; robustness 7 skipped")
    for k, v in rob.items():
        g = v["log_score_gain"]
        c = next(iter(v["coef_train"].values()))
        log(f"tone_sp500: robustness {k}: gain {g['estimate']:+.5f} [{g['lo']:+.5f}, {g['hi']:+.5f}], "
            f"coef {c['per_sd_bp']:+.1f} bp")

    flow = {"announcements_from_2004_08_23": int(len(base)), "matched": int(base.set_index(["ticker", "pends"]).index.isin(
                matches.set_index(["ticker", "pends"]).index).sum()),
            "matched_with_release_text": n_text, "release_text_under_100_words": int(n_text - len(rel)),
            "analysed": int(len(d)), "train": int(tr.sum()), "test": int(te.sum()), "companies": int(d.ticker.nunique()),
            "test_weeks": int(np.unique(wk).size)}
    out = {"sample_flow": flow, "tone_standardisation_train": tone_std, "abnormal_tone_standardisation_train": abn_std,
           "share_with_abnormal_tone": float(d.abn_tone.notna().mean()), "variants": res, "hypotheses": hyps,
           "correlations_with_net_tone": corr, "by_year": by_year, "test_deciles": deciles, "robustness": rob,
           "note": "pre-registered addendum 4 (section K); Loughran-McDonald net tone = 100 x (positive - negative) / "
                   "words after removing tables, contacts and safe-harbour paragraphs; releases from SEC EDGAR 8-K item 2.02"}
    write_json(RES / "reaction" / "tone_sp500.json", "tone_sp500", out, experiment_id="EXP-K-tone",
               config={"train": f"{TONE_START}..2018-12-31", "test": "2019-2025", "dictionary": lm.version,
                       "model": "R2 Student-t regression, Gibbs 1500 draws after 500, seeds 61/62/63",
                       "bootstrap": "calendar weeks, 2000 resamples, seeds 71-73", "holm": ["HT1", "HT2", "HT3"],
                       "min_words": 100, "match_window_days": [-3, 6]},
               provenance=["ibes", "crsp", "compustat", "sec_8k"])
    PRIV.mkdir(parents=True, exist_ok=True)
    keep = ["ticker", "pends", "anndats", "accn", "gap", "cik", "net_tone", "abn_tone", "pos_share", "neg_share",
            "uncertainty", "n_words", "raw_net_tone", "car_0_1"]
    d[keep].to_parquet(PRIV / "tone_sp500_events.parquet", index=False)
    log(f"tone_sp500: done in {time.time() - t0:.0f}s; HT1 {hyps['HT1']['supported']} (gain {ht1['estimate']:+.5f}), "
        f"HT2 {hyps['HT2']['supported']} (R2 gain {hyps['HT2']['r2_gain']:+.5f}), HT3 {hyps['HT3']['supported']} "
        f"(gain {ht3['estimate']:+.5f})")
    return out


# ===================================================================================== G. prior sensitivity
def section_sensitivity(ev: pd.DataFrame) -> dict:
    out = {}
    for target in ("eps_beat", "rev_beat"):
        prev = json.loads((RES / "beat" / f"{target}.json").read_text())["payload"]
        h = prev["selection"]["B3"]["chosen"]
        h = None if h == "None" else float(h)
        d = BM.target_sample(ev, target)
        mem = d.sp500.to_numpy()
        per = period_of(d.anndats)
        counts = BM.company_counts(d, h)
        res = {}
        preds = {}
        for prior in ("eb", "grid", "conc100", "conc2"):
            fl: list = []
            preds[prior] = BM.predict_b3(d, h, counts, prior=prior, fits=fl)
            res[prior] = {"hyper": [f.__dict__ for f in fl if f.year in TEST_YEARS]}
        # exploratory (not pre-registered): B3 with a one-year half-life, the memory B2 preferred on validation
        c1 = BM.company_counts(d, 1.0)
        preds["eb_h1_exploratory"] = BM.predict_b3(d, 1.0, c1, prior="eb")
        res["eb_h1_exploratory"] = {"hyper": []}
        b2 = BM.predict_b2(d, c1)
        preds["company_only_h1_reference"] = b2
        res["company_only_h1_reference"] = {"hyper": []}
        common = mem & (per == "test") & np.all([np.isfinite(p) for p in preds.values()], axis=0)
        wk = weeks(d.anndats[common])
        base = M.log_loss(d.y[common], preds["eb"][common])
        for prior, p in preds.items():
            ll = M.log_loss(d.y[common], p[common])
            res[prior].update({"test_log_loss": float(ll.mean()), "test_brier": float(M.brier(d.y[common], p[common]).mean()),
                               "ece": M.ece(d.y[common], p[common]),
                               "diff_vs_eb": M.block_bootstrap(ll - base, wk, seed=12) if prior != "eb" else None})
        out[target] = {"half_life": h, "n_test": int(common.sum()), "priors": res}
        log(f"sensitivity {target}: " + ", ".join(f"{k} {v['test_log_loss']:.4f}" for k, v in res.items()))
    write_json(RES / "sensitivity" / "prior_sensitivity.json", "prior_sensitivity", out, experiment_id="EXP-G-priors",
               config={"priors": ["eb", "grid", "conc100", "conc2"]}, provenance=PROV_IBES)
    return out


# ===================================================================================== H. sampler comparison
def section_samplers(ev: pd.DataFrame) -> dict:
    from bec.inference import diagnostics as dg
    from bec.inference import models as mdl
    from bec.inference.compare_libs import nuts_hierarchical_logistic, nuts_hierarchical_normal, numpyro_available
    from bec.inference.gibbs import gibbs_hierarchical_normal
    from bec.inference.hierarchical import normal_grid_posterior
    from bec.inference.hmc import run_hmc_chains
    from bec.inference.regression import laplace_logistic
    y8 = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
    s8 = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])
    out = {"eight_schools": {}, "beat_logistic": {}}
    grid = normal_grid_posterior(y8, s8, tau_prior="halfcauchy", tau_scale=5.0, tau_max=150, n_grid=6000)
    ex = grid.sample(400_000, np.random.default_rng(0))
    out["eight_schools"]["exact_grid"] = {"mu_mean": float(ex["mu"].mean()), "tau_mean": float(ex["tau"].mean()),
                                          "tau_median": float(np.median(ex["tau"])), "theta_mean": ex["theta"].mean(0).tolist()}

    def summarize(name, mu_draws, tau_draws, seconds, extra=None):
        out["eight_schools"][name] = {"mu_mean": float(mu_draws.mean()), "tau_mean": float(tau_draws.mean()),
                                      "tau_median": float(np.median(tau_draws)), "rhat_tau": dg.rhat(tau_draws),
                                      "ess_bulk_tau": dg.ess_bulk(tau_draws), "seconds": seconds,
                                      "ess_per_second_tau": dg.ess_bulk(tau_draws) / max(seconds, 1e-9), **(extra or {})}

    for label, fac in (("hmc_noncentred", mdl.hierarchical_normal_nc), ("hmc_centred", mdl.hierarchical_normal_centered)):
        f = fac(y8, s8, tau_prior="halfcauchy", tau_scale=5.0)
        t0 = time.perf_counter()
        draws, res = run_hmc_chains(f, np.zeros(10), n_chains=4, seed=31, n_draws=2000, n_warmup=1000, target_accept=0.9)
        sec = time.perf_counter() - t0
        post = f.unpack(draws)
        summarize(label, post["mu"], post["tau"], sec, {"divergences": int(sum(r.n_divergent for r in res))})
    # Gibbs needs the uniform tau prior: compare it against the matching exact grid
    t0 = time.perf_counter()
    gibs = [gibbs_hierarchical_normal(y8, s8, n_draws=4000, rng=np.random.default_rng(40 + c), n_warmup=1000) for c in range(4)]
    sec = time.perf_counter() - t0
    gu = normal_grid_posterior(y8, s8, tau_prior="uniform", tau_max=150, n_grid=6000).sample(400_000, np.random.default_rng(1))
    summarize("gibbs_uniform_tau", np.stack([g.draws["mu"] for g in gibs]), np.stack([g.draws["tau"] for g in gibs]), sec,
              {"exact_tau_mean_uniform_prior": float(gu["tau"].mean()), "exact_mu_mean_uniform_prior": float(gu["mu"].mean())})
    if numpyro_available():
        t0 = time.perf_counter()
        s, info = nuts_hierarchical_normal(y8, s8, n_warmup=1000, n_draws=2000, n_chains=4, seed=0, tau_prior="halfcauchy")
        sec = time.perf_counter() - t0
        summarize("numpyro_nuts", s["mu"], s["tau"], sec, {"divergences": info["divergences"], "note": "includes JIT compile"})
    # B4-style hierarchical logistic on the 2015 training window (EPS beats)
    d = BM.target_sample(ev, "eps_beat")
    counts = BM.company_counts(d, None)
    b3 = BM.predict_b3(d, None, counts)
    X = BM.feature_matrix(d, "eps_beat", b3)
    tr = (d.anndats < "2015-01-01").to_numpy() & X.b3_logit.notna().to_numpy() & d.sp500.to_numpy()
    Ztr, _ = BM._standardize(X[tr], X[tr])
    gidx, G = BM._sector_codes(d)
    yv = d.y.to_numpy()[tr]
    f = mdl.hierarchical_logistic_nc(Ztr.to_numpy(), yv, gidx[tr], G)
    t0 = time.perf_counter()
    draws, res = run_hmc_chains(f, np.zeros(f.dim), n_chains=4, seed=5, n_draws=1000, n_warmup=1000, path_length=1.5)
    sec = time.perf_counter() - t0
    post = f.unpack(draws.reshape(-1, f.dim))
    p = Ztr.shape[1]
    ess = [dg.ess_bulk(draws[:, :, j]) for j in range(p)]
    out["beat_logistic"]["hmc"] = {"beta_mean": post["beta"].mean(0).tolist(), "beta_sd": post["beta"].std(0).tolist(),
                                   "tau_mean": float(post["tau"].mean()), "seconds": sec, "min_ess_beta": float(min(ess)),
                                   "max_rhat": float(max(dg.rhat(draws[:, :, j]) for j in range(f.dim))),
                                   "divergences": int(sum(r.n_divergent for r in res)), "n": int(tr.sum()),
                                   "features": list(X.columns)}
    out["beat_logistic"]["hmc"]["min_ess_mu_logtau"] = float(min(dg.ess_bulk(draws[:, :, p]), dg.ess_bulk(draws[:, :, p + 1])))
    # post-hoc diagnostic (not pre-registered): the same model, centred - the efficient form when every group
    # (sector) has thousands of observations
    fc = mdl.hierarchical_logistic_c(Ztr.to_numpy(), yv, gidx[tr], G)
    t0 = time.perf_counter()
    draws_c, res_c = run_hmc_chains(fc, np.zeros(fc.dim), n_chains=4, seed=5, n_draws=1000, n_warmup=1000, path_length=1.5)
    sec_c = time.perf_counter() - t0
    post_c = fc.unpack(draws_c.reshape(-1, fc.dim))
    out["beat_logistic"]["hmc_centred_posthoc"] = {
        "beta_mean": post_c["beta"].mean(0).tolist(), "beta_sd": post_c["beta"].std(0).tolist(),
        "tau_mean": float(post_c["tau"].mean()), "seconds": sec_c,
        "min_ess_beta": float(min(dg.ess_bulk(draws_c[:, :, j]) for j in range(p))),
        "min_ess_mu_logtau": float(min(dg.ess_bulk(draws_c[:, :, p]), dg.ess_bulk(draws_c[:, :, p + 1]))),
        "max_rhat": float(max(dg.rhat(draws_c[:, :, j]) for j in range(fc.dim))),
        "divergences": int(sum(r.n_divergent for r in res_c)),
        "max_abs_diff_sector_intercepts_vs_noncentred": float(np.max(np.abs(post_c["alpha"].mean(0) - post["alpha"].mean(0))))}
    lap = laplace_logistic(np.column_stack([np.ones(tr.sum()), Ztr.to_numpy()]), yv, prior_sd=np.r_[2.5, np.ones(p)])
    out["beat_logistic"]["laplace_no_sector_effects"] = {"beta_mean": lap.mode[1:].tolist(),
                                                         "beta_sd": np.sqrt(np.diag(lap.cov))[1:].tolist()}
    if numpyro_available():
        t0 = time.perf_counter()
        s, info = nuts_hierarchical_logistic(Ztr.to_numpy(), yv, gidx[tr], G, n_warmup=1000, n_draws=1000, n_chains=4)
        sec = time.perf_counter() - t0
        b = s["beta"].reshape(-1, p)
        out["beat_logistic"]["numpyro_nuts"] = {"beta_mean": b.mean(0).tolist(), "beta_sd": b.std(0).tolist(),
                                                "tau_mean": float(s["tau"].mean()), "seconds": sec,
                                                "min_ess_beta": float(min(dg.ess_bulk(s["beta"][:, :, j]) for j in range(p))),
                                                "divergences": info["divergences"]}
    write_json(RES / "samplers" / "sampler_comparison.json", "sampler_comparison", out, experiment_id="EXP-H-samplers",
               config={"eight_schools_prior": "half-Cauchy(5) on tau, flat on mu"}, provenance=["synthetic", "ibes"],
               result_kind="in_sample")
    log("samplers: done")
    return out


# ===================================================================================== I. guidance revisions
def section_guidance(ev: pd.DataFrame) -> dict:
    """Pre-registered in reports/PREREGISTRATION_ADDENDUM_GUIDANCE.md (HG1: G3 < G1, HG2: G4 < G3)."""
    from bec.inference import diagnostics as dg
    from bec.inference.compare_libs import numpyro_available, nuts_ordered_logit
    from bec.inference.hmc import run_hmc_chains
    from bec.inference.models import ordered_logit
    from bec.research import guidance_models as GM
    t0 = time.time()
    PRIV.mkdir(parents=True, exist_ok=True)
    d = GM.revision_sample(ev)
    y = d.y.to_numpy()
    mem = d.sp500.to_numpy()
    per = period_of(d.anndats)
    hls = [None, 3.0]
    counts = {h: GM.company_counts3(d, h) for h in hls}
    cand: dict[str, dict] = {"G0": {"-": GM.predict_g0(d)}}
    cand["G1"] = {str(h): GM.predict_g1(d, h, mem) for h in hls}
    cand["G2"] = {str(h): GM.predict_g2(counts[h]) for h in hls}
    g3_fits: dict[str, list] = {}
    cand["G3"] = {}
    for h in hls:
        fl: list = []
        cand["G3"][str(h)] = GM.predict_g3(d, h, counts[h], fits=fl)
        g3_fits[str(h)] = [f.__dict__ for f in fl]
    val = mem & (per == "validation")

    def pick(model):
        scores = {}
        for k, P in cand[model].items():
            ok = val & np.all(np.isfinite(P), axis=1)
            scores[k] = float(M.log_loss_multi(y[ok], P[ok]).mean())
        return min(scores, key=scores.get), scores

    sel = {m: pick(m) for m in ("G1", "G2", "G3")}
    X = GM.feature_matrix(ev, d, cand["G3"][sel["G3"][0]])
    g4_store: dict = {}
    log(f"guidance: {len(d):,} revisions ({int(mem.sum()):,} S&P member events); G4 HMC fits ...")
    cand["G4"] = {"hmc": GM.predict_g4(d, X, PRED_YEARS, seed=11, store=g4_store)}
    cand["G5"] = {str(C): GM.predict_g5(d, X, PRED_YEARS, C) for C in (0.1, 1.0, 10.0)}
    sel["G4"] = ("hmc", {})
    sel["G5"] = pick("G5")
    models = ("G0", "G1", "G2", "G3", "G4", "G5")
    final = {m: cand[m][sel[m][0]] if m in sel else cand[m]["-"] for m in models}
    common = mem & np.all(np.stack([np.all(np.isfinite(final[m]), axis=1) for m in models]), axis=0)
    labels = GM.CLASSES
    summary = {"target": "fiscal-year EPS guidance revision: lower / maintain / raise (+-$0.005 on the midpoint)",
               "classes": list(labels), "n_revisions_all_companies": int(len(d)), "n_member_events": int(mem.sum()),
               "selection": {m: {"chosen": s_[0], "validation_log_loss": s_[1]} for m, s_ in sel.items()},
               "g3_hyper": g3_fits.get(sel["G3"][0], []), "g4_fits": g4_store, "periods": {}}
    mk_tr = mem & (per == "train") & (d.anndats.dt.year >= 2004).to_numpy()
    summary["train_n"] = int(mk_tr.sum())
    summary["train_shares"] = {lab: float(np.mean(y[mk_tr] == k)) for k, lab in enumerate(labels)}
    rows = []
    for pname in ("validation", "test", "extension"):
        mk = common & (per == pname)
        if mk.sum() == 0:
            continue
        res = {}
        for m in models:
            s_ = M.summarize_multiclass(y[mk], final[m][mk], labels)
            s_["reliability_raise"] = M.reliability_table((y[mk] == 2).astype(float), final[m][mk][:, 2])
            s_["reliability_lower"] = M.reliability_table((y[mk] == 0).astype(float), final[m][mk][:, 0])
            res[m] = s_
            rows.append({"period": pname, "model": m, **{k: v for k, v in s_.items() if not k.startswith("reliability")}})
        summary["periods"][pname] = res
    # pre-registered hypotheses (test period)
    mk = common & (per == "test")
    wk = weeks(d.anndats[mk])
    ll = {m: M.log_loss_multi(y[mk], final[m][mk]) for m in models}
    hg1 = M.block_bootstrap(ll["G3"] - ll["G1"], wk, seed=51)
    hg2 = M.block_bootstrap(ll["G4"] - ll["G3"], wk, seed=52)
    holm = M.holm({"HG1": hg1["p_ge_0"], "HG2": hg2["p_ge_0"]})
    summary["hypotheses"] = {
        "HG1": {"claim": "test log loss G3 < G1", **hg1, **holm["HG1"],
                "supported": bool(holm["HG1"]["reject"] and hg1["upper_95"] < 0)},
        "HG2": {"claim": "test log loss G4 < G3", **hg2, **holm["HG2"],
                "supported": bool(holm["HG2"]["reject"] and hg2["upper_95"] < 0)},
    }
    summary["descriptive"] = {
        "G5_minus_G4_test": M.block_bootstrap(ll["G5"] - ll["G4"], wk, seed=53),
        "G2_minus_G3_test": M.block_bootstrap(ll["G2"] - ll["G3"], wk, seed=54),
        "G4_minus_G1_test": M.block_bootstrap(ll["G4"] - ll["G1"], wk, seed=55),
        "transitions": {pn: GM.transition_table(d, mem & (per == pn)) for pn in ("train", "test")},
    }
    by_year = []
    for Y in sorted(set(d.anndats.dt.year[common])):
        mk_y = common & (d.anndats.dt.year.to_numpy() == Y)
        by_year.append({"year": int(Y), "n": int(mk_y.sum()),
                        **{f"share_{lab}": float(np.mean(y[mk_y] == k)) for k, lab in enumerate(labels)},
                        **{m: float(M.log_loss_multi(y[mk_y], final[m][mk_y]).mean()) for m in models}})
    summary["by_year"] = by_year
    # library check (in sample): the 2019 G4 training set, this project's HMC vs NumPyro NUTS on the same model
    Y0 = 2019
    ok = X.g3_direction.notna().to_numpy()
    tr = (d.anndats < pd.Timestamp(f"{Y0}-01-01")).to_numpy() & ok & mem
    Ztr, _ = BM._standardize(X[tr], X[tr])
    f = ordered_logit(Ztr.to_numpy(), y[tr])
    tt = time.perf_counter()
    draws, res_ = run_hmc_chains(f, np.zeros(f.dim), n_chains=4, seed=61, n_draws=1000, n_warmup=1000, path_length=1.5)
    sec = time.perf_counter() - tt
    flat = draws.reshape(-1, f.dim)
    p = Ztr.shape[1]
    lib = {"year": Y0, "n": int(tr.sum()), "features": list(X.columns),
           "hmc": {"beta_mean": flat[:, :p].mean(0).tolist(), "beta_sd": flat[:, :p].std(0).tolist(),
                   "c1_mean": float(flat[:, p].mean()), "u_mean": float(flat[:, p + 1].mean()), "seconds": sec,
                   "min_ess_bulk": float(min(dg.ess_bulk(draws[:, :, j]) for j in range(f.dim))),
                   "max_rhat": float(max(dg.rhat(draws[:, :, j]) for j in range(f.dim))),
                   "divergences": int(sum(r.n_divergent for r in res_))}}
    if numpyro_available():
        tt = time.perf_counter()
        s_, info = nuts_ordered_logit(Ztr.to_numpy(), y[tr], n_warmup=1000, n_draws=1000, n_chains=4, seed=0)
        sec = time.perf_counter() - tt
        b = s_["beta"].reshape(-1, p)
        lib["numpyro_nuts"] = {"beta_mean": b.mean(0).tolist(), "beta_sd": b.std(0).tolist(),
                               "c1_mean": float(s_["c1"].mean()), "u_mean": float(s_["u"].mean()), "seconds": sec,
                               "divergences": info["divergences"], "note": "includes JIT compile"}
        lib["max_abs_diff_beta_in_posterior_sd"] = float(np.max(np.abs(b.mean(0) - flat[:, :p].mean(0)) / b.std(0)))
    summary["library_check"] = lib
    write_json(RES / "guidance" / "guidance_revisions.json", "guidance_revision_summary", summary,
               experiment_id="EXP-I-guidance",
               config={"half_lives": [None, 3.0], "g5_C": [0.1, 1, 10], "threshold_usd": GM.THRESHOLD,
                       "g4_features": GM.G4_FEATURES, "val_years": VAL_YEARS, "test_years": TEST_YEARS,
                       "preregistration": "reports/PREREGISTRATION_ADDENDUM_GUIDANCE.md"}, provenance=PROV_IBES)
    write_csv(RES / "guidance" / "guidance_metrics.csv", "guidance_metrics", rows, experiment_id="EXP-I-guidance",
              provenance=PROV_IBES)
    keep = d[["ticker", "pends", "anndats", "sp500", "y"]].copy()
    for m in models:
        for k, lab in enumerate(labels):
            keep[f"{m}_{lab}"] = final[m][:, k]
    keep["period"] = per
    keep.to_parquet(PRIV / "guidance_revisions.parquet", index=False)
    log(f"guidance: done in {time.time() - t0:.0f}s; test log loss "
        + ", ".join(f"{m} {summary['periods'].get('test', {}).get(m, {}).get('log_loss', float('nan')):.4f}" for m in models))
    return summary


# ===================================== J. is the predictable part of a guidance revision priced? (addendum 2)
def section_pricing(ev: pd.DataFrame) -> dict:
    """Pre-registered in reports/PREREGISTRATION_ADDENDUM_PRICING.md. Needs section I's private forecasts and section
    E's reaction model (winsorisation bounds of the own-news controls)."""
    import pickle
    from bec.research import decision as D
    from bec.research import guidance_pricing as GP
    t0 = time.time()
    s = GP.pricing_sample(ev, pd.read_parquet(PRIV / "guidance_revisions.parquet"))
    yr = s.anndats.dt.year.to_numpy()
    ref, val, test = (yr >= 2004) & (yr <= 2018), (yr >= 2015) & (yr <= 2018), (yr >= 2019) & (yr <= 2025)
    wk = weeks(s.anndats)
    have = np.isfinite(s[[f"ed_{m}" for m in GP.MODELS]].to_numpy()).all(axis=1)
    bounds = {}

    def car_pct(col: str, winsorise: bool = True) -> np.ndarray:
        x = 100.0 * s[col].to_numpy(dtype=float)
        if not winsorise:
            return x
        lo, hi = GP.winsor_bounds(x[ref])
        bounds[col] = [lo, hi]
        return np.clip(x, lo, hi)

    car, car_m1, post = car_pct("car_0_1"), car_pct("car_m1_1"), car_pct("car_post")
    car_raw = car_pct("car_0_1", winsorise=False)
    r2 = pickle.loads((PRIV / "reaction_r2.pkl").read_bytes())
    eps = s.eps_surp_price.where(s.split_flag.fillna(0) == 0)
    ctrl = pd.DataFrame({"eps_pos": eps.clip(lower=0).fillna(0.0), "eps_neg": eps.clip(upper=0).fillna(0.0),
                         "rev_pos": s.rev_surp_pct.clip(lower=0).fillna(0.0),
                         "rev_neg": s.rev_surp_pct.clip(upper=0).fillna(0.0)})
    ctrl = ctrl.clip(r2.lo[ctrl.columns], r2.hi[ctrl.columns], axis=1)
    ed = {m: s[f"ed_{m}"].to_numpy(dtype=float) for m in GP.MODELS}
    uu = {m: s[f"u_{m}"].to_numpy(dtype=float) for m in GP.MODELS}
    dd = s.d.to_numpy(dtype=float)

    # pre-registered test (2019-2025, G5)
    mt = test & have & np.isfinite(car)
    log(f"pricing: {len(s)} guidance updates with returns; test {mt.sum()}, validation {(val & have).sum()}")
    main = GP.pricing_test(car[mt], ed["G5"][mt], uu["G5"][mt], wk[mt], seed=71)
    holm = M.holm({"HJ1": main["b_e"]["p_two_sided"], "HJ2": main["diff"]["p_ge_0"]})
    excludes_zero = main["b_e"]["lo"] > 0 or main["b_e"]["hi"] < 0
    hyps = {"HJ1": {"claim": "b_e != 0: the predictable part of a revision still moves the announcement price (two-sided)",
                    **main["b_e"], **holm["HJ1"], "supported": bool(holm["HJ1"]["reject"] and excludes_zero)},
            "HJ2": {"claim": "b_e < b_u: smaller announcement reaction to the predictable part than to the surprise",
                    **main["diff"], **holm["HJ2"], "supported": bool(holm["HJ2"]["reject"] and main["diff"]["upper_95"] < 0)}}
    # robustness, fixed in the addendum
    rob = {}
    m1 = mt & np.isfinite(car_m1)
    rob["car_m1_1"] = GP.pricing_test(car_m1[m1], ed["G5"][m1], uu["G5"][m1], wk[m1], seed=72)
    rob["unwinsorised"] = GP.pricing_test(car_raw[mt], ed["G5"][mt], uu["G5"][mt], wk[mt], seed=73)
    rob["own_news_controls"] = GP.pricing_test(car[mt], ed["G5"][mt], uu["G5"][mt], wk[mt],
                                               controls=ctrl.to_numpy()[mt], seed=74)
    rob["own_news_controls"]["control_names"] = list(ctrl.columns)
    rob["G2_own_record_only"] = GP.pricing_test(car[mt], ed["G2"][mt], uu["G2"][mt], wk[mt], seed=75)
    rob["G4_ordered_logit"] = GP.pricing_test(car[mt], ed["G4"][mt], uu["G4"][mt], wk[mt], seed=76)
    mv = val & have & np.isfinite(car)
    rob["validation_2015_2018"] = GP.pricing_test(car[mv], ed["G5"][mv], uu["G5"][mv], wk[mv], seed=77)
    rob["split_raise_lower"] = GP.split_test(car[mt], s.G5_raise.to_numpy()[mt], s.G5_lower.to_numpy()[mt], dd[mt],
                                             wk[mt], seed=78)
    # descriptive: quintiles of E[d] (cutoffs from the validation forecasts), trading rule, consensus, drift
    cuts = GP.quintile_cutoffs(ed["G5"][mv])
    q = GP.quintile_of(ed["G5"], cuts)
    ir = s.implied_rev.to_numpy(dtype=float)
    quint = {pn: GP.quintile_table(q[mk], ed["G5"][mk], dd[mk], car[mk], ir[mk]) for pn, mk in (("test", mt), ("validation", mv))}
    by_dir = [{"direction": lab, "n": int((mt & (dd == k)).sum()), "mean_car": float(car[mt & (dd == k)].mean()),
               "mean_expected_direction": float(ed["G5"][mt & (dd == k)].mean())}
              for k, lab in ((-1, "lower"), (0, "maintain"), (1, "raise"))]
    tdf = s[mt].reset_index(drop=True)
    pos = GP.rule_positions(q[mt])
    cost = D.event_costs(tdf)
    ret = tdf.car_0_1.to_numpy(dtype=float)
    book = D.daily_book(tdf, pos, ret, cost, "2019-01-01", "2025-12-31")
    gross = D.daily_book(tdf, pos, ret, np.zeros_like(cost), "2019-01-01", "2025-12-31")
    trade = D.strategy_stats(book, pos, pos * ret - np.abs(pos) * cost, pos * ret)
    trade.update({"n_long": int((pos > 0).sum()), "n_short": int((pos < 0).sum()),
                  "mean_car_long_pct": float(100 * ret[pos > 0].mean()), "mean_car_short_pct": float(100 * ret[pos < 0].mean()),
                  "mean_cost_pct": float(100 * cost[pos != 0].mean()),
                  "sharpe_gross": float(gross.mean() / gross.std(ddof=1) * np.sqrt(252)),
                  "cumulative": {"dates": [str(x.date()) for x in book.resample("W").sum().index],
                                 "cum": np.cumsum(book.resample("W").sum().to_numpy()).tolist()}})
    mi = mt & np.isfinite(ir)
    implied = {"n": int(mi.sum()), "pearson": float(np.corrcoef(ed["G5"][mi], ir[mi])[0, 1]),
               "spearman": float(stats.spearmanr(ed["G5"][mi], ir[mi]).statistic)}
    mp = mt & np.isfinite(post)
    drift = GP.pricing_test(post[mp], ed["G5"][mp], uu["G5"][mp], wk[mp], seed=79)
    summary = {"n_events_all_years": int(len(s)), "n_test": int(mt.sum()), "n_validation": int(mv.sum()),
               "winsor_bounds_pct": bounds, "quintile_cutoffs": cuts.tolist(), "main": main, "hypotheses": hyps,
               "robustness": rob,
               "descriptive": {"quintiles": quint, "by_realised_direction_exploratory": by_dir, "trading_rule": trade,
                               "implied_revision": implied, "drift_car_2_61_exploratory": drift}}
    write_json(RES / "pricing" / "guidance_pricing.json", "guidance_pricing_summary", summary, experiment_id="EXP-J-pricing",
               config={"forecast": "G5 (best validation log loss in section I)", "return": "CAR[0,+1] in percent",
                       "winsorise": "2004-2018 guidance-update events, 1st/99th percentiles",
                       "bootstrap": "calendar weeks, 2000 resamples", "val_years": VAL_YEARS, "test_years": TEST_YEARS,
                       "preregistration": "reports/PREREGISTRATION_ADDENDUM_PRICING.md"}, provenance=PROV_IBES)
    rows = []
    for spec, r in [("main", main)] + [(k, v) for k, v in rob.items() if k != "split_raise_lower"] + [("drift_exploratory", drift)]:
        for coef in ("b_e", "b_u", "diff", "anticipated"):
            rows.append({"spec": spec, "coefficient": coef, "n": r["n"],
                         **{k: r[coef][k] for k in ("estimate", "lo", "hi", "p_two_sided")}})
    for coef in ("c_raise", "c_lower", "b_raise", "b_lower", "anticipated_raise", "anticipated_lower"):
        r = rob["split_raise_lower"]
        rows.append({"spec": "split_raise_lower", "coefficient": coef, "n": r["n"],
                     **{k: r[coef][k] for k in ("estimate", "lo", "hi", "p_two_sided")}})
    write_csv(RES / "pricing" / "pricing_regressions.csv", "guidance_pricing_regressions", rows,
              experiment_id="EXP-J-pricing", provenance=PROV_IBES)
    log(f"pricing: done in {time.time() - t0:.0f}s; b_e {main['b_e']['estimate']:.3f} [{main['b_e']['lo']:.3f}, "
        f"{main['b_e']['hi']:.3f}], b_u {main['b_u']['estimate']:.3f}; HJ1 {hyps['HJ1']['supported']}, "
        f"HJ2 {hyps['HJ2']['supported']}")
    return summary


# ===================== J, addendum 3: the same test on 2005-2014 (HJ3-HJ4), the pooled estimate, calibration
EARLY_YEARS = list(range(2005, 2015))
GP_MODELS = ("G2", "G4", "G5")          # the forecasts section J uses (guidance_pricing.MODELS)


def _setting(chosen: str) -> float | None:
    return None if chosen == "None" else float(chosen)


def section_guidance_early(ev: pd.DataFrame) -> dict:
    """G4 and G5 guidance-revision forecasts for 2005-2014 with section I's code and selected settings
    (reports/PREREGISTRATION_ADDENDUM_PRICING_EARLY.md). Stops unless recomputing G2, G3 and G5 reproduces section
    I's stored forecasts. Writes results/private/guidance_revisions_early.parquet (section I's forecasts with G4 and G5
    filled in for 2005-2014) and an aggregate diagnostics file next to it."""
    from bec.research import guidance_models as GM
    t0 = time.time()
    sel = json.loads((RES / "guidance" / "guidance_revisions.json").read_text(encoding="utf-8"))["payload"]["selection"]
    h2, h3, C = _setting(sel["G2"]["chosen"]), _setting(sel["G3"]["chosen"]), float(sel["G5"]["chosen"])
    d = GM.revision_sample(ev)
    stored = pd.read_parquet(PRIV / "guidance_revisions.parquet")
    if not (len(stored) == len(d) and all((stored[c].to_numpy() == d[c].to_numpy()).all()
                                          for c in ("ticker", "pends", "anndats"))):
        raise SystemExit("guidance_early: the revision sample no longer matches section I's stored forecasts")
    labels = GM.CLASSES
    counts = {h: GM.company_counts3(d, h) for h in {h2, h3}}
    g2 = GM.predict_g2(counts[h2])
    g3 = GM.predict_g3(d, h3, counts[h3])
    X = GM.feature_matrix(ev, d, g3)

    def stored_probs(m: str) -> np.ndarray:
        return stored[[f"{m}_{lab}" for lab in labels]].to_numpy(dtype=float)

    repro = {}
    for m, P in (("G2", g2), ("G3", g3), ("G5", GM.predict_g5(d, X, PRED_YEARS, C))):
        S = stored_probs(m)
        ok = np.isfinite(P) & np.isfinite(S)
        repro[m] = {"nan_pattern_equal": bool((np.isnan(P) == np.isnan(S)).all()), "n_compared": int(ok.all(axis=1).sum()),
                    "max_abs_diff": float(np.max(np.abs(P[ok] - S[ok]))) if ok.any() else float("nan")}
    log("guidance_early: reproduction of section I's forecasts, largest difference "
        + ", ".join(f"{m} {r['max_abs_diff']:.1e} ({r['n_compared']:,})" for m, r in repro.items()))
    if not all(r["nan_pattern_equal"] and r["max_abs_diff"] < 1e-6 for r in repro.values()):
        raise SystemExit(f"guidance_early: section I's forecasts are not reproduced; run stopped: {repro}")
    log(f"guidance_early: G5 (C={C}) and G4 (HMC) for {EARLY_YEARS[0]}-{EARLY_YEARS[-1]} ...")
    g5 = GM.predict_g5(d, X, EARLY_YEARS, C)
    g4_store: dict = {}
    g4 = GM.predict_g4(d, X, EARLY_YEARS, seed=11, store=g4_store)
    yr = d.anndats.dt.year.to_numpy()
    early = np.isin(yr, EARLY_YEARS)
    keep = stored.copy()
    for m, P in (("G4", g4), ("G5", g5)):
        S = stored_probs(m)
        if np.isfinite(S[early]).any() or np.isfinite(P[~early]).any():
            raise SystemExit(f"guidance_early: {m} forecasts for 2005-2014 would overwrite section I's")
        for k, lab in enumerate(labels):
            keep[f"{m}_{lab}"] = np.where(early, P[:, k], S[:, k])
    keep.to_parquet(PRIV / "guidance_revisions_early.parquet", index=False)
    # descriptive: how predictable revisions were in 2005-2014 (S&P members with all three forecasts; not a test)
    y = d.y.to_numpy()
    fin = {m: keep[[f"{m}_{lab}" for lab in labels]].to_numpy(dtype=float) for m in GP_MODELS}
    common = d.sp500.to_numpy() & early & np.all([np.isfinite(P).all(axis=1) for P in fin.values()], axis=0)
    by_year = []
    for Y in EARLY_YEARS:
        mk = common & (yr == Y)
        by_year.append({"year": Y, "n": int(mk.sum()),
                        **{f"share_{lab}": float(np.mean(y[mk] == k)) for k, lab in enumerate(labels)},
                        **{m: float(M.log_loss_multi(y[mk], P[mk]).mean()) for m, P in fin.items()}})
    diag = {"settings": {"G2_half_life": h2, "G3_half_life": h3, "G5_C": C, "G4_seed_rule": "11 + year"},
            "reproduction_of_section_i": repro,
            "log_loss_2005_2014": {"n": int(common.sum()), "uniform": float(np.log(3.0)),
                                   **{m: float(M.log_loss_multi(y[common], P[common]).mean()) for m, P in fin.items()}},
            "by_year": by_year, "g4_fits": g4_store, "seconds": time.time() - t0}
    (PRIV / "guidance_revisions_early_diag.json").write_text(json.dumps(diag, indent=1), encoding="utf-8")
    log(f"guidance_early: done in {time.time() - t0:.0f}s; 2005-2014 log loss "
        + ", ".join(f"{m} {diag['log_loss_2005_2014'][m]:.4f}" for m in GP_MODELS))
    return diag


def section_pricing_early(ev: pd.DataFrame) -> dict:
    """Pre-registered in reports/PREREGISTRATION_ADDENDUM_PRICING_EARLY.md: section J's test on 2005-2014 (HJ3-HJ4),
    the pooled 2005-2025 estimate, the difference between the periods and the forecasts' calibration. Needs
    guidance_early's forecasts and section E's reaction model."""
    import pickle
    from bec.research import decision as D
    from bec.research import guidance_pricing as GP
    t0 = time.time()
    s = GP.pricing_sample(ev, pd.read_parquet(PRIV / "guidance_revisions_early.parquet"))
    yr = s.anndats.dt.year.to_numpy()
    ref = (yr >= 2004) & (yr <= 2018)
    wk = weeks(s.anndats)
    have = np.isfinite(s[[f"ed_{m}" for m in GP.MODELS]].to_numpy()).all(axis=1)
    bounds = {}

    def car_pct(col: str, winsorise: bool = True) -> np.ndarray:
        x = 100.0 * s[col].to_numpy(dtype=float)
        if not winsorise:
            return x
        lo, hi = GP.winsor_bounds(x[ref])
        bounds[col] = [lo, hi]
        return np.clip(x, lo, hi)

    car, car_m1, post = car_pct("car_0_1"), car_pct("car_m1_1"), car_pct("car_post")
    car_raw = car_pct("car_0_1", winsorise=False)
    r2 = pickle.loads((PRIV / "reaction_r2.pkl").read_bytes())
    eps = s.eps_surp_price.where(s.split_flag.fillna(0) == 0)
    ctrl = pd.DataFrame({"eps_pos": eps.clip(lower=0).fillna(0.0), "eps_neg": eps.clip(upper=0).fillna(0.0),
                         "rev_pos": s.rev_surp_pct.clip(lower=0).fillna(0.0),
                         "rev_neg": s.rev_surp_pct.clip(upper=0).fillna(0.0)})
    ctrl = ctrl.clip(r2.lo[ctrl.columns], r2.hi[ctrl.columns], axis=1)
    ed = {m: s[f"ed_{m}"].to_numpy(dtype=float) for m in GP.MODELS}
    uu = {m: s[f"u_{m}"].to_numpy(dtype=float) for m in GP.MODELS}
    dd = s.d.to_numpy(dtype=float)
    spans = {"2005_2014": (2005, 2014), "validation_2015_2018": (2015, 2018), "test_2019_2025": (2019, 2025),
             "pooled_2005_2025": (2005, 2025)}
    mk = {p: (yr >= a) & (yr <= b) & have & np.isfinite(car) for p, (a, b) in spans.items()}
    me, mv, mt = mk["2005_2014"], mk["validation_2015_2018"], mk["test_2019_2025"]

    def fit(mask, seed, y=None, model="G5", **kw):
        y = car if y is None else y
        return GP.pricing_test(y[mask], ed[model][mask], uu[model][mask], wk[mask], seed=seed, **kw)

    log("pricing_early: guidance updates with returns " + ", ".join(f"{p} {m.sum():,}" for p, m in mk.items()))
    # pre-registered test (2005-2014, G5)
    main = fit(me, 81)
    holm = M.holm({"HJ3": main["b_e"]["p_two_sided"], "HJ4": main["diff"]["p_ge_0"]})
    excludes_zero = main["b_e"]["lo"] > 0 or main["b_e"]["hi"] < 0
    hyps = {"HJ3": {"claim": "b_e != 0 in 2005-2014: the predictable part of a revision still moves the announcement "
                             "price (two-sided)", **main["b_e"], **holm["HJ3"],
                    "supported": bool(holm["HJ3"]["reject"] and excludes_zero)},
            "HJ4": {"claim": "b_e < b_u in 2005-2014: smaller announcement reaction to the predictable part than to "
                             "the surprise", **main["diff"], **holm["HJ4"],
                    "supported": bool(holm["HJ4"]["reject"] and main["diff"]["upper_95"] < 0)}}
    # robustness, fixed in addendum 3
    rob = {"car_m1_1": fit(me & np.isfinite(car_m1), 82, y=car_m1), "unwinsorised": fit(me, 83, y=car_raw),
           "own_news_controls": fit(me, 84, controls=ctrl.to_numpy()[me]),
           "G2_own_record_only": fit(me, 85, model="G2"), "G4_ordered_logit": fit(me, 86, model="G4"),
           "split_raise_lower": GP.split_test(car[me], s.G5_raise.to_numpy()[me], s.G5_lower.to_numpy()[me], dd[me],
                                              wk[me], seed=87),
           "excluding_2008_2009": fit(me & ~np.isin(yr, [2008, 2009]), 88)}
    rob["own_news_controls"]["control_names"] = list(ctrl.columns)
    # pre-specified summaries: pooled estimate (the headline from now on), each period, the difference, calibration
    pooled = fit(mk["pooled_2005_2025"], 89)
    by_period = {"2005_2014": main, "validation_2015_2018": fit(mv, 77), "test_2019_2025": fit(mt, 71),
                 "pooled_2005_2025": pooled}                       # seeds 77 and 71 are section J's: same numbers
    part = {p: (car[m], ed["G5"][m], uu["G5"][m], wk[m]) for p, m in (("a", me), ("b", mt))}
    period_diff = GP.period_difference(part["a"], part["b"], seed=90)
    calib = {p: GP.calibration_check(car[m], ed["G5"][m], uu["G5"][m], dd[m], wk[m], seed=91 + j)
             for j, (p, m) in enumerate(mk.items())}
    # descriptive (2005-2014): quintiles of E[d] with section J's cutoffs, trading rule, consensus, drift
    cuts = GP.quintile_cutoffs(ed["G5"][mv])
    q = GP.quintile_of(ed["G5"], cuts)
    ir = s.implied_rev.to_numpy(dtype=float)
    quint = GP.quintile_table(q[me], ed["G5"][me], dd[me], car[me], ir[me])
    by_dir = [{"direction": lab, "n": int((me & (dd == k)).sum()), "mean_car": float(car[me & (dd == k)].mean()),
               "mean_expected_direction": float(ed["G5"][me & (dd == k)].mean())}
              for k, lab in ((-1, "lower"), (0, "maintain"), (1, "raise"))]
    tdf = s[me].reset_index(drop=True)
    pos = GP.rule_positions(q[me])
    cost = D.event_costs(tdf)
    ret = tdf.car_0_1.to_numpy(dtype=float)
    book = D.daily_book(tdf, pos, ret, cost, "2005-01-01", "2014-12-31")
    gross = D.daily_book(tdf, pos, ret, np.zeros_like(cost), "2005-01-01", "2014-12-31")
    trade = D.strategy_stats(book, pos, pos * ret - np.abs(pos) * cost, pos * ret)
    trade.update({"n_long": int((pos > 0).sum()), "n_short": int((pos < 0).sum()),
                  "mean_car_long_pct": float(100 * ret[pos > 0].mean()), "mean_car_short_pct": float(100 * ret[pos < 0].mean()),
                  "mean_cost_pct": float(100 * cost[pos != 0].mean()),
                  "sharpe_gross": float(gross.mean() / gross.std(ddof=1) * np.sqrt(252)),
                  "cumulative": {"dates": [str(x.date()) for x in book.resample("W").sum().index],
                                 "cum": np.cumsum(book.resample("W").sum().to_numpy()).tolist()}})
    mi = me & np.isfinite(ir)
    implied = {"n": int(mi.sum()), "pearson": float(np.corrcoef(ed["G5"][mi], ir[mi])[0, 1]),
               "spearman": float(stats.spearmanr(ed["G5"][mi], ir[mi]).statistic)}
    drift = fit(me & np.isfinite(post), 95, y=post)
    # bookkeeping: the 2015-2025 part must reproduce section J exactly (same rows, bounds, cutoffs, seeds)
    consistency = None
    pj = RES / "pricing" / "guidance_pricing.json"
    if pj.exists():
        J = json.loads(pj.read_text(encoding="utf-8"))["payload"]

        def same(a, b) -> bool:
            return bool(np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float), rtol=0.0, atol=1e-9))

        consistency = {"winsor_bounds": all(same(bounds[c], J["winsor_bounds_pct"][c]) for c in J["winsor_bounds_pct"]),
                       "quintile_cutoffs": same(cuts, J["quintile_cutoffs"]),
                       "test_2019_2025": same([by_period["test_2019_2025"]["b_e"][k] for k in ("estimate", "lo", "hi")],
                                              [J["main"]["b_e"][k] for k in ("estimate", "lo", "hi")]),
                       "validation_2015_2018": same(
                           [by_period["validation_2015_2018"]["b_e"][k] for k in ("estimate", "lo", "hi")],
                           [J["robustness"]["validation_2015_2018"]["b_e"][k] for k in ("estimate", "lo", "hi")])}
        log(f"pricing_early: reproduces section J: {consistency}")
    diag_path = PRIV / "guidance_revisions_early_diag.json"
    summary = {"n_events_all_years": int(len(s)), "n": {p: int(m.sum()) for p, m in mk.items()},
               "winsor_bounds_pct": bounds, "quintile_cutoffs": cuts.tolist(), "main": main, "hypotheses": hyps,
               "robustness": rob, "pooled": pooled, "by_period": by_period,
               "period_difference_2005_2014_minus_2019_2025": period_diff, "calibration": calib,
               "descriptive": {"quintiles": quint, "by_realised_direction_exploratory": by_dir, "trading_rule": trade,
                               "implied_revision": implied, "drift_car_2_61_exploratory": drift},
               "forecasts": json.loads(diag_path.read_text(encoding="utf-8")) if diag_path.exists() else None,
               "consistency_with_section_j": consistency}
    write_json(RES / "pricing" / "guidance_pricing_early.json", "guidance_pricing_early_summary", summary,
               experiment_id="EXP-J-early",
               config={"forecast": "G5 (C=10, G3 half-life 3), refitted each year start as in section I",
                       "return": "CAR[0,+1] in percent", "winsorise": "2004-2018 guidance-update events, 1st/99th percentiles",
                       "bootstrap": "calendar weeks, 2000 resamples", "early_years": EARLY_YEARS,
                       "val_years": VAL_YEARS, "test_years": TEST_YEARS,
                       "preregistration": "reports/PREREGISTRATION_ADDENDUM_PRICING_EARLY.md"}, provenance=PROV_IBES)
    rows = []
    specs = ([("main_2005_2014", main)] + [(k, v) for k, v in rob.items() if k != "split_raise_lower"]
             + [(p, r) for p, r in by_period.items() if p != "2005_2014"] + [("drift_exploratory", drift)])
    for spec, r in specs:
        for coef in ("b_e", "b_u", "diff", "anticipated"):
            rows.append({"spec": spec, "coefficient": coef, "n": r["n"],
                         **{k: r[coef][k] for k in ("estimate", "lo", "hi", "p_two_sided")}})
    r = rob["split_raise_lower"]
    for coef in ("c_raise", "c_lower", "b_raise", "b_lower", "anticipated_raise", "anticipated_lower"):
        rows.append({"spec": "split_raise_lower", "coefficient": coef, "n": r["n"],
                     **{k: r[coef][k] for k in ("estimate", "lo", "hi", "p_two_sided")}})
    for coef in ("b_e", "b_u"):
        rows.append({"spec": "difference_2005_2014_minus_2019_2025", "coefficient": coef,
                     "n": period_diff["n_a"] + period_diff["n_b"],
                     **{k: period_diff[coef][k] for k in ("estimate", "lo", "hi", "p_two_sided")}})
    for p, c in calib.items():
        for coef in ("slope", "b_e_implied_by_calibration", "gap", "anticipated_minus_slope"):
            rows.append({"spec": f"calibration_{p}", "coefficient": coef, "n": c["n"],
                         **{k: c[coef][k] for k in ("estimate", "lo", "hi", "p_two_sided")}})
    write_csv(RES / "pricing" / "pricing_early_regressions.csv", "guidance_pricing_early_regressions", rows,
              experiment_id="EXP-J-early", provenance=PROV_IBES)
    log(f"pricing_early: done in {time.time() - t0:.0f}s; 2005-2014 b_e {main['b_e']['estimate']:.3f} "
        f"[{main['b_e']['lo']:.3f}, {main['b_e']['hi']:.3f}], b_u {main['b_u']['estimate']:.3f}; HJ3 "
        f"{hyps['HJ3']['supported']}, HJ4 {hyps['HJ4']['supported']}; pooled b_e {pooled['b_e']['estimate']:.3f} "
        f"[{pooled['b_e']['lo']:.3f}, {pooled['b_e']['hi']:.3f}]")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("section", choices=["beat", "surprise", "drivers", "reaction", "tone", "tone_sp500", "decision",
                                        "sensitivity", "samplers", "guidance", "pricing", "guidance_early",
                                        "pricing_early", "all"])
    ap.add_argument("--targets", nargs="*", help="beat: eps_beat rev_beat gm_miss ebitda_beat; surprise: rev eps gm")
    a = ap.parse_args()
    ev = load_events()
    sections = ["beat", "surprise", "reaction", "decision", "sensitivity", "samplers"] if a.section == "all" else [a.section]
    for s in sections:
        log(f"== section {s}")
        fn = globals()[f"section_{s}"]
        fn(ev, a.targets) if (a.targets and s in ("beat", "surprise")) else fn(ev)


if __name__ == "__main__":
    main()
