"""Bundle the public (aggregate) results for the browser terminal and the downloads folder.

Reads results/**.json (written by run_research.py, build_templates.py, build_priors.py) and writes
  web/data/research.js     window.BEC_RESEARCH = {...}   (script bundle: works from file:// and on the site)
  web/data/templates.js    window.BEC_TEMPLATES = {...}
  web/downloads/...        the public JSON/CSV results, for the terminal's download links
  results/experiments.json the experiment registry (machine-readable, with provenance)
Nothing here contains row-level vendor data.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bec.export.writer import _clean, envelope, write_json  # noqa: E402

RES = ROOT / "results"
WEB = ROOT / "web"


def load(rel: str):
    p = RES / rel
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def strip_beat(doc: dict) -> dict:
    d = doc["payload"]
    keep = {"target": d["target"], "selection": d["selection"], "by_year": d["by_year"], "periods": {},
            "hypotheses": d.get("hypotheses", {}), "n_events_total": d["n_events_total"]}
    for per, models in d["periods"].items():
        keep["periods"][per] = {m: {k: v for k, v in s.items()} for m, s in models.items()}
    fits = d.get("b4_fits") or {}
    if fits:
        y = sorted(fits)[-1]
        keep["b4_latest"] = {"year": y, **fits[y]}
        keep["b4_diagnostics"] = [{"year": int(k), "rhat_max": v["rhat_max"], "ess_bulk_min": v["ess_bulk_min"],
                                   "divergent": v["divergent"], "tau_mean": v["tau_mean"]} for k, v in sorted(fits.items())]
    keep["b3_hyper"] = d.get("b3_hyper", [])
    return keep


def main() -> None:
    research = {"preregistration_commit": "47a3ac9", "preregistration_addendum_commit": "286ea64",
                "preregistration_addendum2_commit": "e832388", "preregistration_addendum3_commit": "810dda6",
                "preregistration_addendum4_commit": "3b58663", "sections": {}}
    beat = {}
    for t in ("eps_beat", "rev_beat", "gm_miss", "ebitda_beat"):
        doc = load(f"beat/{t}.json")
        if doc:
            beat[t] = strip_beat(doc)
            research.setdefault("generated_at", doc["generated_at"])
            research.setdefault("git_commit", doc["git_commit"])
    research["beat"] = beat
    # yearly beat rates over the whole sample (aggregates; recomputed when the local panel exists)
    ev_path = ROOT / "data" / "processed" / "events.parquet"
    if ev_path.exists():
        import pandas as pd
        from bec.research.beat_models import TARGETS, target_sample
        ev = pd.read_parquet(ev_path)
        rates = {}
        for t in TARGETS:
            d = target_sample(ev, t)
            d = d[d.sp500]
            g = d.groupby(d.anndats.dt.year).y.agg(["mean", "size"])
            rates[t] = [{"year": int(y), "base_rate": float(r["mean"]), "n": int(r["size"])} for y, r in g.iterrows() if y >= 2004]
        write_json(RES / "beat" / "base_rates_by_year.json", "base_rates_by_year", rates, experiment_id="EXP-A-base-rates",
                   provenance=["ibes"], result_kind="in_sample",
                   extra={"note": "2026 membership carried forward from 2025-12-31 (CRSP membership ends there)"})
        # yearly shares of full-year EPS guidance updates (section I; aggregates only)
        from bec.research.guidance_models import CLASSES, revision_sample
        g = revision_sample(ev)
        g = g[g.sp500 & (g.anndats.dt.year >= 2004)]
        shares = [{"year": int(y), "n": int(len(s_)), **{f"share_{c}": float((s_.y == k).mean()) for k, c in enumerate(CLASSES)}}
                  for y, s_ in g.groupby(g.anndats.dt.year)]
        write_json(RES / "guidance" / "shares_by_year.json", "guidance_shares_by_year", shares,
                   experiment_id="EXP-I-shares", provenance=["ibes", "crsp"], result_kind="in_sample",
                   extra={"note": "S&P 500 members; 2026 membership carried forward from 2025-12-31"})
    br = load("beat/base_rates_by_year.json")
    if br:
        research["base_rates_by_year"] = br["payload"]
    research["surprise"] = {k: load(f"surprise/{k}.json")["payload"] for k in ("rev", "eps", "gm") if load(f"surprise/{k}.json")}
    for name, rel in (("reaction", "reaction/reaction.json"), ("decision", "decision/decision.json"),
                      ("drivers", "drivers/drivers_vs_consensus.json"), ("tone", "reaction/tone_study.json"),
                      ("priors_sensitivity", "sensitivity/prior_sensitivity.json"),
                      ("samplers", "samplers/sampler_comparison.json"), ("driver_priors", "priors/driver_priors.json"),
                      ("guidance", "guidance/guidance_revisions.json"), ("guidance_shares_by_year", "guidance/shares_by_year.json"),
                      ("guidance_pricing", "pricing/guidance_pricing.json"),
                      ("guidance_pricing_early", "pricing/guidance_pricing_early.json"),
                      ("tone_sp500", "reaction/tone_sp500.json"), ("release_match", "reaction/release_match.json")):
        doc = load(rel)
        if doc:
            research[name] = doc["payload"]
    # hypotheses register
    hyps = []
    def add(hid, section, doc_hyp, metric, unit=""):
        if not doc_hyp:
            return
        hyps.append({"id": hid, "section": section, "claim": doc_hyp.get("claim", ""), "supported": doc_hyp.get("supported"),
                     "estimate": doc_hyp.get(metric), "lo": doc_hyp.get("lo", doc_hyp.get("slope_lo")),
                     "hi": doc_hyp.get("hi", doc_hyp.get("slope_hi")), "metric": metric, "unit": unit,
                     "detail": {k: v for k, v in doc_hyp.items() if isinstance(v, (int, float, bool, str)) and k not in ("claim",)}})
    eb = beat.get("eps_beat", {}).get("hypotheses", {})
    add("H1", "A. beat probabilities", eb.get("H1"), "estimate", "log loss difference")
    add("H2", "A. beat probabilities", eb.get("H2"), "estimate", "log loss difference")
    add("H3", "A. beat probabilities", eb.get("H3"), "slope", "calibration slope")
    sr = research["surprise"].get("rev", {}).get("hypotheses", {})
    add("H4", "B. surprise distributions", sr.get("H4"), "estimate", "CRPS difference")
    add("H5", "C. accuracy vs consensus", sr.get("H5"), "estimate", "APE difference")
    rh = research.get("reaction", {}).get("hypotheses", {})
    add("H6", "E. market reaction", rh.get("H6"), "estimate", "log score difference")
    add("H7", "E. market reaction", rh.get("H7"), "oos_r2", "out-of-sample R^2")
    dh = research.get("decision", {}).get("hypotheses", {})
    add("H8", "F. decisions", dh.get("H8"), "mean_daily_net", "mean daily net return")
    add("H9", "F. decisions", dh.get("H9"), "diff", "Sharpe difference")
    gh = research.get("guidance", {}).get("hypotheses", {})
    add("HG1", "I. guidance revisions (addendum)", gh.get("HG1"), "estimate", "log loss difference")
    add("HG2", "I. guidance revisions (addendum)", gh.get("HG2"), "estimate", "log loss difference")
    ph = research.get("guidance_pricing", {}).get("hypotheses", {})
    add("HJ1", "J. is the predictable part priced? (addendum 2)", ph.get("HJ1"), "estimate", "CAR pp per unit of expected direction")
    add("HJ2", "J. is the predictable part priced? (addendum 2)", ph.get("HJ2"), "estimate", "b_e - b_u, CAR pp")
    pe = research.get("guidance_pricing_early", {}).get("hypotheses", {})
    add("HJ3", "J. the same test on 2005-2014 (addendum 3)", pe.get("HJ3"), "estimate", "CAR pp per unit of expected direction")
    add("HJ4", "J. the same test on 2005-2014 (addendum 3)", pe.get("HJ4"), "estimate", "b_e - b_u, CAR pp")
    th = research.get("tone_sp500", {}).get("hypotheses", {})
    add("HT1", "K. management tone, all S&P 500 (addendum 4)", th.get("HT1"), "estimate", "log score difference")
    if th.get("HT2"):               # shown in R^2 units (the squared-error gain divided by the test variance)
        add("HT2", "K. management tone, all S&P 500 (addendum 4)", {**th["HT2"], "lo": th["HT2"].get("r2_gain_lo"),
            "hi": th["HT2"].get("r2_gain_hi")}, "r2_gain", "out-of-sample R^2 difference")
    add("HT3", "K. management tone, all S&P 500 (addendum 4)", th.get("HT3"), "estimate", "log score difference")
    research["hypotheses"] = hyps
    # RTS quant terminal SDK format: explicit out-of-sample status, costs, period and verdict per hypothesis
    import datetime as _dt
    rts = []
    for hy in hyps:
        oos = hy["id"] not in ()
        rts.append({"name": f"{hy['id']}: {hy['claim']}", "metrics": {"estimate": hy["estimate"], "ci_low": hy["lo"], "ci_high": hy["hi"]},
                    "logged": _dt.datetime.now().isoformat(timespec="seconds"), "oos": oos,
                    "costs": "stated" if hy["id"] in ("H8", "H9") else "not applicable",
                    "result_kind": "historical_backtest" if hy["id"] in ("H8", "H9") else "out_of_sample_forecast",
                    "period": ("2005-2014, years before the validation period (pre-registered, addendum 3 810dda6)"
                               if hy["id"] in ("HJ3", "HJ4") else
                               "2019-2025 test (pre-registered, addendum 4 3b58663; fitted 2004-08-23..2018)"
                               if hy["id"].startswith("HT") else
                               "2019-2025 test (pre-registered" + (", addendum 286ea64" if hy["id"].startswith("HG") else "")
                               + (", addendum 2 e832388" if hy["id"].startswith("HJ") else "")
                               + ", validation 2015-2018)"), "hypothesis": hy["id"],
                    "verdict": "supported" if hy["supported"] else "not supported",
                    "dataset": "S&P 500 announcements, I/B/E/S + CRSP via WRDS"
                               + (" + SEC EDGAR 8-K item 2.02 press releases" if hy["id"].startswith("HT") else "")})
    (RES / "rts_experiments.json").write_text(json.dumps(_clean(rts), indent=1) + "\n", encoding="utf-8")
    # experiment registry (machine-readable)
    exps = []
    for p in sorted(RES.rglob("*.json")):
        if "private" in p.parts or p.name in ("experiments.json",) or p.name.endswith(".meta.json"):
            continue
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if "schema" not in doc:
            continue
        exps.append({"experiment_id": doc.get("experiment_id"), "schema": doc["schema"], "file": str(p.relative_to(ROOT)).replace("\\", "/"),
                     "generated_at": doc.get("generated_at"), "model_version": doc.get("model_version"),
                     "git_commit": doc.get("git_commit"), "result_kind": doc.get("result_kind"),
                     "data_provenance": [d.get("key") for d in doc.get("data_provenance", [])]})
    research["experiments"] = exps
    write_json(RES / "experiments.json", "experiment_registry", exps, experiment_id="REGISTRY", result_kind="in_sample")
    (WEB / "data").mkdir(parents=True, exist_ok=True)
    (WEB / "data" / "research.js").write_text(
        "window.BEC_RESEARCH = " + json.dumps(_clean(research), separators=(",", ":"), allow_nan=False) + ";\n", encoding="utf-8")
    tpl = WEB / "data" / "templates.json"
    if tpl.exists():
        (WEB / "data" / "templates.js").write_text("window.BEC_TEMPLATES = " + tpl.read_text(encoding="utf-8") + ";\n", encoding="utf-8")
    # downloads
    dl = WEB / "downloads"
    if dl.exists():
        shutil.rmtree(dl)
    for p in RES.rglob("*"):
        if p.is_file() and "private" not in p.parts and p.suffix in (".json", ".csv"):
            dst = dl / p.relative_to(RES)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
    for p in (ROOT / "templates" / "data").glob("*"):
        dst = dl / "templates" / "history" / p.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
    print(f"research.js {(WEB / 'data' / 'research.js').stat().st_size / 1e3:.0f} kB; {len(hyps)} hypotheses; {len(exps)} experiment files")


if __name__ == "__main__":
    main()
