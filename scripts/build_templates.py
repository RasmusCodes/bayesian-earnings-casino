"""Build the company templates (AAOI, FTAI, CAT, COHR, NFLX and any other templates/companies/*.yaml).

For each company: SEC XBRL history -> driver models (population priors if results/priors/driver_priors.json exists)
-> 20,000 scenarios of the next quarter -> probabilities against expectations (company guidance where public,
otherwise a clearly labelled naive benchmark), sensitivity and a scenario-linked valuation.

Outputs (public data only):
  templates/data/<T>_history.csv          quarterly history from SEC filings
  results/templates/<T>.json              full summary with provenance envelope
  web/data/templates.json                 compact bundle for the browser engine (driver posteriors, history, ...)

    python scripts/build_templates.py [--tickers NFLX AAOI] [--draws 20000]
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.simplefilter("ignore")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from bec import MODEL_VERSION  # noqa: E402
from bec.data import sec  # noqa: E402
from bec.export.writer import envelope, write_csv, write_json  # noqa: E402
from bec.forecast.drivers import DEFAULT_SPECS, DriverPrior, fit_drivers  # noqa: E402
from bec.forecast.scenario import (Expectation, ValuationDials, naive_benchmark, prepare_history, run,  # noqa: E402
                                   sensitivity, valuation)

HIST_COLS = ["period_end", "revenue", "gross_profit", "gross_margin", "opex", "operating_income", "da", "ebitda",
             "nonop", "pretax", "tax", "tax_rate", "net_income", "eps_diluted", "shares", "cfo", "capex", "fcf",
             "other_cash", "sbc", "operating_income_fallback"]


def load_priors() -> dict[str, DriverPrior] | None:
    p = ROOT / "results" / "priors" / "driver_priors.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))["payload"]
    return {k: DriverPrior(np.asarray(v["mean"]), np.asarray(v["beta_cov"]), v["a"], v["source"]) for k, v in d.items()}


def next_period(last: pd.Timestamp) -> str:
    q = (last + pd.offsets.QuarterEnd(1)).to_period("Q")
    return str(q)


def build_one(cfg: dict, priors, n: int, seed: int) -> tuple[dict, dict]:
    raw = sec.load_history(cfg["cik"], ROOT / "data" / "cache" / "sec")
    cf = sec.fetch_companyfacts(cfg["cik"], ROOT / "data" / "cache" / "sec")
    inst = sec.latest_instants(cf)
    h = prepare_history(raw, cfg.get("history_start"), cfg.get("mask_growth_before"))
    hist_public = raw[raw.period_end >= (pd.Timestamp(cfg.get("history_start", "2000-01-01")) - pd.DateOffset(months=12))]
    ds = fit_drivers(h, priors=priors)
    last = h.period_end.max()
    period = next_period(last)
    exps = []
    for e in cfg.get("expectations") or []:
        if str(e.get("period", period)) == period:
            exps.append(Expectation(**{k: e[k] for k in ("measure", "value", "kind", "period", "source", "unit") if k in e}))
    have = {e.measure for e in exps}
    for meas in ("revenue", "gross_margin", "eps_gaap"):
        if meas not in have:
            v = naive_benchmark(h, meas)
            if v is not None and np.isfinite(v):
                exps.append(Expectation(meas, float(v), "naive", period,
                                        "same quarter last year x trailing 4-quarter growth (revenue) / trailing 4-quarter mean (margin) / same quarter last year (EPS)",
                                        ""))
    res = run(ds, n=n, seed=seed, expectations=exps)
    draws = res.pop("_draws")
    sens = {t: sensitivity(draws, t, ds.names) for t in ("eps_gaap", "revenue", "fcf")}
    ttm = h.tail(12)
    margin_hist = (ttm.operating_income / ttm.revenue).median()
    lr_margin = float(np.clip(margin_hist, 0.02, 0.6)) if np.isfinite(margin_hist) else 0.10
    note = "" if (np.isfinite(margin_hist) and margin_hist >= 0.02) else "historical EBIT margin below 2%: long-run margin floored at 2% - set your own"
    debt = sum(inst.get(k, {}).get("value", 0.0) for k in ("debt_current", "debt_noncurrent"))
    cash = sum(inst.get(k, {}).get("value", 0.0) for k in ("cash", "short_investments"))
    shares = float(h.shares.dropna().iloc[-1]) if h.shares.notna().any() else 1.0
    vcfg = cfg.get("valuation") or {}
    dials = ValuationDials(discount_rate=vcfg.get("discount_rate", 0.10), terminal_growth=vcfg.get("terminal_growth", 0.03),
                           long_run_margin=lr_margin, net_debt=debt - cash, shares=shares, margin_note=note)
    val = valuation(draws, h, dials, seed=seed)
    drivers = {}
    for nm, d in ds.drivers.items():
        cs = d.coefficient_summary()
        drivers[nm] = {**cs, "kind": d.spec.kind, "source_col": d.spec.source, "bounds": list(d.spec.bounds),
                       "post": {"m": d.posterior.m.tolist(), "V": d.posterior.V.tolist(), "a": d.posterior.a, "b": d.posterior.b},
                       "last_values": d.last_values.tolist(), "output": d.spec.output}
    bases = {c: h[c].astype(float).tail(4).tolist() for c in ("revenue", "opex", "shares") if c in h}
    summary = {"ticker": cfg["ticker"], "name": cfg["name"], "cik": cfg["cik"], "sector": cfg.get("sector", ""),
               "description": cfg.get("description", ""), "notes": cfg.get("notes", []),
               "last_reported_quarter": str(last.date()), "forecast_quarter": period,
               "n_history_quarters": int(h.obs_ok.sum()) if "obs_ok" in h else int(len(h)),
               "drivers": drivers, "driver_order": ds.names, "corr": ds.corr.tolist(),
               "corr_raw": None if ds.corr_raw is None else ds.corr_raw.tolist(), "corr_n": ds.info.get("n_common"),
               "scenarios": res, "sensitivity": sens, "valuation": val, "balance_sheet": inst,
               "bases": bases, "prior_source": "population (Compustat, ~1,000 S&P 500 companies)" if priors else "default weakly informative",
               "eps_adjustment": float(h.eps_adjustment.dropna().tail(4).mean()) if "eps_adjustment" in h else 0.0,
               "last_shares": shares, "last_quarter": {k: (None if pd.isna(v) else float(v)) for k, v in h.iloc[-1][
                   ["revenue", "gross_margin", "opex", "operating_income", "da", "net_income", "eps_diluted", "shares"]].items()}}
    hist_rows = []
    for _, r in hist_public.iterrows():
        row = {}
        for c in HIST_COLS:
            if c not in hist_public.columns:
                continue
            v = r[c]
            if c == "period_end":
                row[c] = str(pd.Timestamp(v).date())
            elif isinstance(v, (str, bool, np.bool_)):
                row[c] = v if isinstance(v, str) else bool(v)
            else:
                row[c] = None if pd.isna(v) else round(float(v), 6)
        hist_rows.append(row)
    summary["history"] = hist_rows
    return summary, {"history_rows": hist_rows}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="*")
    ap.add_argument("--draws", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=20261201)
    a = ap.parse_args()
    priors = load_priors()
    bundle = {"generated_by": MODEL_VERSION, "companies": {}}
    for path in sorted((ROOT / "templates" / "companies").glob("*.yaml")):
        if path.name.startswith("_"):
            continue
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
        if a.tickers and cfg["ticker"] not in a.tickers:
            continue
        summary, extra = build_one(cfg, priors, a.draws, a.seed)
        t = cfg["ticker"]
        write_csv(ROOT / "templates" / "data" / f"{t}_history.csv", "template_history", extra["history_rows"],
                  experiment_id=f"TEMPLATE-{t}", provenance=["sec"], result_kind="in_sample")
        write_json(ROOT / "results" / "templates" / f"{t}.json", "template_summary", summary,
                   experiment_id=f"TEMPLATE-{t}", config={"draws": a.draws, "seed": a.seed},
                   provenance=["sec"] + (["compustat"] if priors else []), result_kind="in_sample")
        bundle["companies"][t] = summary
        exp_txt = "; ".join(f"P({e['measure']} > {e['value']:.4g} [{e['kind']}]) = {e['p_above']:.2f}"
                            for e in summary["scenarios"]["expectations"])
        print(f"{t}: forecast {summary['forecast_quarter']} from {summary['n_history_quarters']} quarters; {exp_txt}")
    out = ROOT / "web" / "data" / "templates.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    env = envelope("web_templates", experiment_id="TEMPLATES", provenance=["sec"] + (["compustat"] if priors else []),
                   result_kind="in_sample")
    env["payload"] = bundle
    from bec.export.writer import _clean, _default
    out.write_text(json.dumps(_clean(json.loads(json.dumps(env, default=_default))), separators=(",", ":")), encoding="utf-8")
    print("wrote", out, f"{out.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
