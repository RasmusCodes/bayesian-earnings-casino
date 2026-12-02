"""Command line: ``bec <command>`` (or ``python -m bec``).

    bec simulate NFLX --expect revenue=13442 eps_gaap=0.67      scenarios for a template company
    bec simulate --history my_history.csv --expect revenue=1000  your own CSV history
    bec beta 9.9 4.1 --record 7/10                               conjugate beat-rate update
    bec synthetic-demo                                           research models on a synthetic panel (no credentials)
    bec serve [--port 8882]                                      local API (needs the [api] extra)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def _expectations(items):
    from .forecast.scenario import Expectation
    out = []
    for it in items or []:
        k, v = it.split("=", 1)
        out.append(Expectation(k, float(v), "user"))
    return out


def cmd_simulate(a) -> None:
    import yaml
    from .data import sec
    from .data.csv_provider import load_history_csv
    from .forecast.drivers import fit_drivers
    from .forecast.scenario import prepare_history, run
    if a.history:
        h = prepare_history(load_history_csv(a.history))
        name = Path(a.history).stem
    else:
        cfg = yaml.safe_load((ROOT / "templates" / "companies" / f"{a.ticker.upper()}.yaml").read_text(encoding="utf-8"))
        h = prepare_history(sec.load_history(cfg["cik"], ROOT / "data" / "cache" / "sec"), cfg.get("history_start"),
                            cfg.get("mask_growth_before"))
        name = cfg["name"]
    ds = fit_drivers(h)
    res = run(ds, n=a.draws, seed=a.seed, expectations=_expectations(a.expect))
    res.pop("_draws")
    print(f"{name}: {a.draws:,} scenarios of the next quarter")
    for k in ("revenue", "gross_margin", "operating_margin", "eps_gaap", "fcf"):
        q = res["quantiles"][k]
        print(f"  {k:17s} 5% {q['q05']:>12.4g}  median {q['q50']:>12.4g}  95% {q['q95']:>12.4g}")
    for e in res["expectations"]:
        print(f"  P({e['measure']} > {e['value']:g}) = {e['p_above']:.3f}  (MC s.e. {e['mc_se']:.3f})")
    if a.json:
        print(json.dumps(res, default=float))


def cmd_beta(a) -> None:
    from .inference.conjugate import BetaBinomial
    k, n = (float(x) for x in a.record.split("/"))
    prior = BetaBinomial(a.alpha, a.beta)
    post = prior.update(k, n)
    lo, hi = post.interval(0.9)
    print(f"prior Beta({a.alpha:g}, {a.beta:g}) -> posterior Beta({post.alpha:g}, {post.beta:g})")
    print(f"P(next beat) = {post.prob_success():.3f}; 90% interval {lo:.3f}-{hi:.3f}; "
          f"log evidence {prior.log_marginal_likelihood(k, n):.3f}")


def cmd_synthetic(a) -> None:
    from .data.synthetic import synthetic_panel
    from .research import beat_models as BM
    from .research import metrics as M
    ev, truth = synthetic_panel(n_companies=a.companies, seed=a.seed)
    d = BM.target_sample(ev, "rev_beat")
    mem = d.sp500.to_numpy()
    counts = BM.company_counts(d, None)
    p1 = BM.predict_b1(d, None, mem)
    p3 = BM.predict_b3(d, None, counts)
    test = (d.anndats >= "2019-01-01").to_numpy() & np.isfinite(p1) & np.isfinite(p3)
    truth_p = dict(zip(truth["tickers"], truth["p_beat_i"]))
    pt = d.ticker.map(truth_p).to_numpy()
    print(f"synthetic panel: {len(ev):,} events, {a.companies} companies (known beat probabilities)")
    for name, p in (("B1 pooled", p1), ("B3 hierarchical", p3), ("truth", pt)):
        print(f"  {name:16s} test log loss {M.log_loss(d.y[test], p[test]).mean():.4f}")
    print("  (the hierarchical model should land between the pooled rate and the truth)")


def cmd_serve(a) -> None:
    import uvicorn
    uvicorn.run("bec.api.app:app", host="127.0.0.1", port=a.port)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="bec", description="Bayesian Earnings Casino")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate")
    s.add_argument("ticker", nargs="?", default="NFLX")
    s.add_argument("--history")
    s.add_argument("--expect", nargs="*")
    s.add_argument("--draws", type=int, default=20000)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_simulate)
    b = sub.add_parser("beta")
    b.add_argument("alpha", type=float)
    b.add_argument("beta", type=float)
    b.add_argument("--record", default="0/0")
    b.set_defaults(fn=cmd_beta)
    y = sub.add_parser("synthetic-demo")
    y.add_argument("--companies", type=int, default=200)
    y.add_argument("--seed", type=int, default=0)
    y.set_defaults(fn=cmd_synthetic)
    v = sub.add_parser("serve")
    v.add_argument("--port", type=int, default=8882)
    v.set_defaults(fn=cmd_serve)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main(sys.argv[1:])
