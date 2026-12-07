"""Command line: ``bec <command>`` (or ``python -m bec``).

    bec simulate NFLX --expect revenue=13442 eps_gaap=0.67      scenarios for a template company (the terminal's
                                                                 numbers; --refresh re-reads the SEC filings)
    bec simulate --history my_history.csv --expect revenue=1000  your own CSV history
    bec beta 9.9 4.1 --record 7/10                               conjugate beat-rate update
    bec synthetic-demo [--market naive]                          research code on synthetic panels (no credentials)
    bec serve [--port 8882]                                      local API (needs the [api] extra)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _expectations(items):
    from .forecast.scenario import Expectation
    out = []
    for it in items or []:
        k, v = it.split("=", 1)
        out.append(Expectation(k, float(v), "user"))
    return out


def cmd_simulate(a) -> None:
    from .data.csv_provider import load_history_csv
    from .forecast.drivers import fit_drivers
    from .forecast.scenario import prepare_history, run
    from .forecast.templates import load_population_priors, template_configs, template_history
    if a.history:
        h, source = prepare_history(load_history_csv(a.history)), a.history
        name = Path(a.history).stem
    else:
        cfgs = template_configs()
        t = a.ticker.upper()
        if t not in cfgs:
            raise SystemExit(f"no template {t}: use one of {', '.join(sorted(cfgs))}, add templates/companies/{t}.yaml, "
                             "or pass --history your_history.csv")
        h, source = template_history(cfgs[t], refresh=a.refresh)
        name = cfgs[t]["name"]
    priors = None if a.default_priors else load_population_priors()
    ds = fit_drivers(h, priors=priors)
    res = run(ds, n=a.draws, seed=a.seed, expectations=_expectations(a.expect))
    res.pop("_draws")
    print(f"{name}: {a.draws:,} scenarios of the next quarter")
    print(f"  history to {h.period_end.max():%Y-%m-%d} from {source}; "
          f"{'population' if priors else 'weakly informative default'} priors; seed {a.seed}")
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
    from .research.demo import beat_demo, format_demo, guidance_demo, reaction_demo
    beat = beat_demo(a.companies, a.seed)
    react = reaction_demo(a.companies, a.seed)
    guide = guidance_demo(a.companies, a.seed, market=a.market)
    print(format_demo(beat, guide, react))
    if a.json:
        print(json.dumps({"beat": beat, "reaction": react, "guidance": guide}, default=float))


def cmd_serve(a) -> None:
    import uvicorn
    uvicorn.run("bec.api.app:app", host="127.0.0.1", port=a.port)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="bec", description="Bayesian Earnings Casino")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate", help="scenarios of a company's next quarter")
    s.add_argument("ticker", nargs="?", default="NFLX", help="a template company (templates/companies/*.yaml)")
    s.add_argument("--history", help="your own quarterly history CSV (templates/csv/history_template.csv)")
    s.add_argument("--expect", nargs="*", help="expectations such as revenue=13442 eps_gaap=0.67")
    s.add_argument("--draws", type=int, default=20000)
    s.add_argument("--seed", type=int, default=20261201, help="default: the seed of the shipped templates, so a "
                   "template company's numbers match the terminal")
    s.add_argument("--refresh", action="store_true", help="read the SEC filings (network or data/cache/sec) instead "
                   "of the shipped history in templates/data")
    s.add_argument("--default-priors", action="store_true", help="weakly informative priors instead of the population "
                   "priors in results/priors/driver_priors.json")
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
    y.add_argument("--market", choices=["priced", "naive"], default="priced",
                   help="guidance market for sections I and J: prices what it knows (b_e = 0) or treats every revision "
                        "as news (b_e = b_u); sections E and F always show both kinds of market")
    y.add_argument("--json", action="store_true")
    y.set_defaults(fn=cmd_synthetic)
    v = sub.add_parser("serve")
    v.add_argument("--port", type=int, default=8882)
    v.set_defaults(fn=cmd_serve)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main(sys.argv[1:])
