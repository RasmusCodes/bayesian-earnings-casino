"""Company templates as the terminal runs them: the shipped SEC history, the population priors and the same seed.

``templates/companies/<T>.yaml`` configures a company, ``templates/data/<T>_history.csv`` is the quarterly history
from SEC XBRL filings that ``scripts/build_templates.py`` fitted, and ``results/priors/driver_priors.json`` holds the
population priors (cross-sectional medians and covariances of about 1,000 companies' driver coefficients; aggregates
only). With these and :data:`TEMPLATE_SEED`, the command line and the API reproduce the probabilities shown in the
terminal (``web/data/templates.json``). ``refresh=True`` reads the SEC filings instead (network, or the cache in
``data/cache/sec``), which picks up quarters reported since the templates were built.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..data.csv_provider import load_history_csv
from .drivers import DriverPrior, DriverSet, fit_drivers
from .scenario import prepare_history

__all__ = ["ROOT", "TEMPLATE_SEED", "template_configs", "load_population_priors", "template_history",
           "template_drivers"]

ROOT = Path(__file__).resolve().parents[3]
TEMPLATE_DIR = ROOT / "templates"
PRIORS_PATH = ROOT / "results" / "priors" / "driver_priors.json"
SEC_CACHE = ROOT / "data" / "cache" / "sec"
TEMPLATE_SEED = 20261201                    # the seed web/data/templates.json was built with


def template_configs() -> dict[str, dict]:
    """Every ``templates/companies/*.yaml`` (files starting with ``_`` are examples), keyed by upper-case ticker."""
    out = {}
    for p in sorted((TEMPLATE_DIR / "companies").glob("*.yaml")):
        if not p.name.startswith("_"):
            cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
            out[str(cfg["ticker"]).upper()] = cfg
    return out


def load_population_priors(path: str | Path = PRIORS_PATH) -> dict[str, DriverPrior] | None:
    """The population priors of the driver regressions, or None when the file is absent (then the drivers fall back
    to weakly informative defaults)."""
    p = Path(path)
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))["payload"]
    return {k: DriverPrior(np.asarray(v["mean"]), np.asarray(v["beta_cov"]), v["a"], v["source"]) for k, v in d.items()}


def template_history(cfg: dict, refresh: bool = False, cache: str | Path = SEC_CACHE) -> tuple[pd.DataFrame, str]:
    """A template company's prepared quarterly history and where it came from: the shipped CSV unless ``refresh`` is
    set or there is none (a company added with a YAML file only), else the SEC filings."""
    csv = TEMPLATE_DIR / "data" / f"{str(cfg['ticker']).upper()}_history.csv"
    if csv.exists() and not refresh:
        raw, source = load_history_csv(csv), f"templates/data/{csv.name}"
    else:
        from ..data import sec
        raw, source = sec.load_history(cfg["cik"], cache), "SEC XBRL filings"
    return prepare_history(raw, cfg.get("history_start"), cfg.get("mask_growth_before")), source


def template_drivers(ticker: str, refresh: bool = False, population_priors: bool = True) -> DriverSet:
    """The fitted driver set of a template company, as in the terminal (shipped history, population priors)."""
    cfgs = template_configs()
    t = ticker.upper()
    if t not in cfgs:
        raise KeyError(f"no template {t}; templates: {', '.join(sorted(cfgs))}")
    h, _ = template_history(cfgs[t], refresh=refresh)
    return fit_drivers(h, priors=load_population_priors() if population_priors else None)
