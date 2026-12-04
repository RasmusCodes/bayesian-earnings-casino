"""Local HTTP API (FastAPI) over the scenario engine, the conjugate calculators and the stored results.

    pip install -e .[api]
    uvicorn bec.api.app:app --port 8882        # or: bec serve

Endpoints (documented with examples in docs/API.md; interactive docs at /docs):

    GET  /health                         version, model version, which data are present
    GET  /companies                      templates available (ticker, name, forecast quarter)
    GET  /companies/{ticker}             full template summary (history, drivers, scenarios, valuation)
    POST /simulate                       run scenarios with your expectations and driver shifts
    POST /conjugate/beta-binomial        posterior, credible interval and predictive for a beat record
    POST /conjugate/normal               precision-weighted update (e.g. guidance as a measurement)
    GET  /experiments                    experiment registry (ids, files, provenance)
    GET  /results/{section}              stored research outputs: beat, surprise, reaction, decision, ...

The API never needs WRDS: it serves public templates and stored aggregate results.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from .. import MODEL_VERSION, __version__
from ..data import sec
from ..forecast.accounting import income_statement
from ..forecast.drivers import fit_drivers
from ..forecast.scenario import Expectation, prepare_history, run
from ..inference.conjugate import BetaBinomial, NormalKnownVariance

ROOT = Path(__file__).resolve().parents[3]

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
except ImportError as e:  # pragma: no cover - optional dependency
    raise ImportError("the API needs the optional dependencies: pip install -e .[api]") from e

app = FastAPI(title="Bayesian Earnings Casino", version=__version__,
              description="Probabilistic earnings scenarios, conjugate calculators and stored research results.")


class ExpectationIn(BaseModel):
    measure: str = Field(..., examples=["revenue"])
    value: float = Field(..., examples=[13442.0])
    kind: str = "user"


class SimulateIn(BaseModel):
    ticker: str = Field(..., examples=["NFLX"])
    n: int = Field(10000, ge=100, le=200000)
    seed: int = 20261201
    expectations: list[ExpectationIn] = []
    shift: dict[str, float] = {}
    sd_mult: dict[str, float] = {}
    corr_scale: float = Field(1.0, ge=0.0, le=1.0)


class BetaIn(BaseModel):
    alpha: float = Field(1.0, gt=0)
    beta: float = Field(1.0, gt=0)
    successes: float = Field(0, ge=0)
    trials: float = Field(0, ge=0)
    level: float = Field(0.9, gt=0, lt=1)


class NormalIn(BaseModel):
    prior_mean: float
    prior_sd: float = Field(..., gt=0)
    observation: float
    noise_sd: float = Field(..., gt=0)


def _templates() -> dict[str, dict]:
    out = {}
    for p in sorted((ROOT / "templates" / "companies").glob("*.yaml")):
        if not p.name.startswith("_"):
            cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
            out[cfg["ticker"]] = cfg
    return out


@lru_cache(maxsize=16)
def _driver_set(ticker: str):
    cfg = _templates()[ticker]
    raw = sec.load_history(cfg["cik"], ROOT / "data" / "cache" / "sec")
    h = prepare_history(raw, cfg.get("history_start"), cfg.get("mask_growth_before"))
    pri = None
    pp = ROOT / "results" / "priors" / "driver_priors.json"
    if pp.exists():
        from ..forecast.drivers import DriverPrior
        d = json.loads(pp.read_text(encoding="utf-8"))["payload"]
        pri = {k: DriverPrior(np.asarray(v["mean"]), np.asarray(v["beta_cov"]), v["a"], v["source"]) for k, v in d.items()}
    return fit_drivers(h, priors=pri)


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__, "model_version": MODEL_VERSION,
            "templates": sorted(_templates()), "results_present": (ROOT / "results" / "experiments.json").exists(),
            "wrds_panel_present": (ROOT / "data" / "processed" / "events.parquet").exists()}


@app.get("/companies")
def companies():
    out = []
    for t, cfg in _templates().items():
        p = ROOT / "results" / "templates" / f"{t}.json"
        fq = json.loads(p.read_text(encoding="utf-8"))["payload"]["forecast_quarter"] if p.exists() else None
        out.append({"ticker": t, "name": cfg["name"], "sector": cfg.get("sector"), "forecast_quarter": fq})
    return out


@app.get("/companies/{ticker}")
def company(ticker: str):
    p = ROOT / "results" / "templates" / f"{ticker.upper()}.json"
    if not p.exists():
        raise HTTPException(404, f"no template summary for {ticker}; run scripts/build_templates.py")
    return json.loads(p.read_text(encoding="utf-8"))


@app.post("/simulate")
def simulate(body: SimulateIn):
    t = body.ticker.upper()
    if t not in _templates():
        raise HTTPException(404, f"unknown ticker {t}")
    try:
        ds = _driver_set(t)
    except Exception as e:  # network / cache problems
        raise HTTPException(503, f"could not load SEC history: {e}") from e
    rng = np.random.default_rng(body.seed)
    sim = ds.simulate(body.n, rng, shift=body.shift, sd_mult=body.sd_mult, corr_scale=body.corr_scale)
    out = income_statement(sim)
    res = {"ticker": t, "n": body.n, "quantiles": {}, "expectations": []}
    for k in ("revenue", "gross_margin", "operating_margin", "ebitda", "eps_gaap", "fcf"):
        v = out[k][np.isfinite(out[k])]
        res["quantiles"][k] = dict(zip(["q05", "q25", "q50", "q75", "q95"], np.quantile(v, [0.05, 0.25, 0.5, 0.75, 0.95]).tolist()))
    for e in body.expectations:
        if e.measure not in out:
            raise HTTPException(422, f"unknown measure {e.measure}")
        v = out[e.measure]
        p = float(np.mean(v > e.value))
        res["expectations"].append({"measure": e.measure, "value": e.value, "kind": e.kind, "p_above": p,
                                    "mc_se": float(np.sqrt(p * (1 - p) / body.n))})
    return res


@app.post("/conjugate/beta-binomial")
def beta_binomial(body: BetaIn):
    if body.successes > body.trials:
        raise HTTPException(422, "successes > trials")
    post = BetaBinomial(body.alpha, body.beta).update(body.successes, body.trials)
    lo, hi = post.interval(body.level)
    hlo, hhi = post.interval(body.level, kind="hpd")
    return {"posterior": {"alpha": post.alpha, "beta": post.beta}, "mean": post.mean, "p_next": post.prob_success(),
            "equal_tailed": [lo, hi], "hpd": [hlo, hhi],
            "log_evidence": BetaBinomial(body.alpha, body.beta).log_marginal_likelihood(body.successes, body.trials)}


@app.post("/conjugate/normal")
def normal(body: NormalIn):
    post = NormalKnownVariance(body.prior_mean, body.prior_sd, 1.0).update_measurement(body.observation, body.noise_sd)
    w = (1 / body.noise_sd ** 2) / (1 / body.prior_sd ** 2 + 1 / body.noise_sd ** 2)
    return {"posterior_mean": post.mean, "posterior_sd": post.sd, "weight_on_observation": w}


@app.get("/experiments")
def experiments():
    p = ROOT / "results" / "experiments.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"payload": []}


@app.get("/results/{section}")
def results(section: str):
    allowed = {"beat", "surprise", "reaction", "decision", "sensitivity", "samplers", "priors", "templates", "drivers",
               "guidance", "pricing"}
    if section not in allowed:
        raise HTTPException(404, f"section must be one of {sorted(allowed)}")
    folder = ROOT / "results" / section
    if not folder.exists():
        raise HTTPException(404, "no results yet")
    return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))
            if not p.name.endswith(".meta.json")}
