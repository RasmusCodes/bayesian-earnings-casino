"""Population priors for the driver regressions (needs the WRDS Compustat pull).

For each driver: fit every S&P company's last 24 quarters (ending at or before --as-of) by least squares and keep
the cross-sectional median and robust covariance of the coefficients. Writes results/priors/driver_priors.json
(aggregate statistics only). Without WRDS the templates fall back to the weakly informative default priors.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bec.data.compustat import fundq_histories  # noqa: E402
from bec.export.writer import write_json  # noqa: E402
from bec.forecast.drivers import DEFAULT_SPECS, population_prior  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default="2026-09-30")
    a = ap.parse_args()
    hists = fundq_histories(ROOT / "data" / "raw" / "wrds")
    cut = pd.Timestamp(a.as_of)
    hs = [h[h.period_end <= cut] for h in hists.values()]
    out = {}
    for spec in DEFAULT_SPECS:
        pr = population_prior(hs, spec)
        out[spec.name] = {"regressors": list(spec.regressors), "mean": np.asarray(pr.m).tolist(),
                          "beta_cov": np.asarray(pr.beta_cov).tolist(), "a": pr.a, "source": pr.source,
                          "sd": np.sqrt(np.diag(pr.beta_cov)).tolist()}
        print(f"{spec.name:18s} {pr.source:28s} mean {np.round(pr.m, 3).tolist()} sd {np.round(np.sqrt(np.diag(pr.beta_cov)), 3).tolist()}")
    write_json(ROOT / "results" / "priors" / "driver_priors.json", "driver_priors", out, experiment_id="PRIORS-compustat",
               config={"as_of": a.as_of, "window_quarters": 24, "min_obs": 12}, provenance=["compustat"],
               result_kind="in_sample")


if __name__ == "__main__":
    main()
