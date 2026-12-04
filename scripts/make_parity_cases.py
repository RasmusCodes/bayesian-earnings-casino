"""Reference values for the JavaScript engine (web/engine.js), computed with SciPy / NumPy / the Python package.

Writes web/test/parity_cases.json and web/test/parity_cases.js. Deterministic functions must match to tight
tolerances; Monte Carlo summaries of each company template must match the Python run within Monte Carlo error.
Checked by web/test/parity.html (browser) and tests/js/parity.mjs (Node, in CI).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from scipy import special, stats  # noqa: E402

from bec.forecast.accounting import income_statement  # noqa: E402
from bec.inference.conjugate import BetaBinomial, DirichletMultinomial, NormalKnownVariance  # noqa: E402
from bec.inference.montecarlo import nearest_correlation  # noqa: E402


def main() -> None:
    cases = []
    for x in (0.3, 1.0, 2.5, 7.25, 40.0):
        cases.append({"fn": "lgamma", "args": [x], "expect": float(special.gammaln(x)), "tol": 1e-10})
    for x, a, b in ((0.2, 2, 5), (0.7, 9.9, 4.1), (0.95, 0.5, 0.5)):
        cases.append({"fn": "betaPdf", "args": [x, a, b], "expect": float(stats.beta.pdf(x, a, b)), "tol": 1e-9})
    for z in (-3.0, -1.0, 0.0, 0.5, 2.2):
        cases.append({"fn": "normCdf", "args": [z], "expect": float(stats.norm.cdf(z)), "tol": 3e-7})
    for x, df, loc, sc in ((0.5, 4, 0.0, 1.0), (-2.0, 2.5, 0.3, 1.7), (1.0, 30, 0.0, 0.5)):
        cases.append({"fn": "tPdf", "args": [x, df, loc, sc], "expect": float(stats.t.pdf(x, df, loc, sc)), "tol": 1e-9})
    A = np.array([[4.0, 1.2, 0.4, 0.0], [1.2, 3.0, 0.2, 0.5], [0.4, 0.2, 2.0, 0.3], [0.0, 0.5, 0.3, 1.5]])
    cases.append({"fn": "cholesky", "args": [A.tolist()], "expect": np.linalg.cholesky(A).tolist(), "tol": 1e-12})
    bad = np.array([[1.0, 0.9, -0.6], [0.9, 1.0, 0.9], [-0.6, 0.9, 1.0]])
    cases.append({"fn": "nearestCorrelation", "args": [bad.tolist()], "expect": nearest_correlation(bad).tolist(), "tol": 1e-5})
    d = {"revenue": [100.0, 250.0, 80.0], "gross_margin": [0.4, 0.55, 0.3], "opex": [20.0, 60.0, 30.0], "da": [5.0, 9.0, 2.0],
         "nonop": [-2.0, 3.0, -1.0], "tax_rate": [0.25, 0.18, 0.21], "shares": [10.0, 20.0, 5.0], "capex": [4.0, 8.0, 3.0],
         "other_cash": [1.0, -2.0, 0.5]}
    o = income_statement({k: np.asarray(v) for k, v in d.items()})
    cases.append({"fn": "incomeStatement", "args": [d], "expect": {k: o[k].tolist() for k in ("ebit", "ebitda", "net_income", "eps_gaap", "fcf", "operating_margin")}, "tol": 1e-12})
    nn = NormalKnownVariance(13000.0, 400.0, 1.0).update_measurement(13442.0, 250.0)
    cases.append({"fn": "normalUpdate", "args": [13000.0, 400.0, 13442.0, 250.0], "expect": {"mean": nn.mean, "sd": nn.sd}, "tol": 1e-9})
    bb = BetaBinomial(9.9, 4.1).update(7, 10)
    cases.append({"fn": "betaBinomialUpdate", "args": [9.9, 4.1, 7, 10], "expect": {"a": bb.alpha, "b": bb.beta}, "tol": 1e-12})
    # Dirichlet-multinomial (guidance revisions): predictive and one-sequence evidence, incl. fractional counts
    for alpha, counts in (((2.1, 4.3, 3.0), (1.0, 5.0, 7.0)), ((0.7, 1.9, 1.4), (2.6, 0.4, 3.3))):
        dm = DirichletMultinomial(alpha)
        cases.append({"fn": "dirichletPredictive", "args": [list(alpha), list(counts)],
                      "expect": dm.update(counts).mean.tolist(), "tol": 1e-12})
        cases.append({"fn": "dirichletLogMarginal", "args": [list(counts), list(alpha)],
                      "expect": dm.log_marginal_likelihood(counts, ordered=True), "tol": 1e-10})
    # Monte Carlo parity against the shipped Python template runs
    tpl = json.loads((ROOT / "web" / "data" / "templates.json").read_text(encoding="utf-8"))["payload"]["companies"]
    mc = []
    for t, c in tpl.items():
        s = c["scenarios"]
        mc.append({"ticker": t, "n": 20000, "median_revenue": s["quantiles"]["revenue"]["q50"],
                   "median_eps": s["quantiles"]["eps_gaap"]["q50"],
                   "iqr_eps": s["quantiles"]["eps_gaap"]["q75"] - s["quantiles"]["eps_gaap"]["q25"],
                   "p_above": [{"measure": e["measure"], "value": e["value"], "p": e["p_above"]} for e in s["expectations"]]})
    out = {"deterministic": cases, "monte_carlo": mc}
    (ROOT / "web" / "test").mkdir(parents=True, exist_ok=True)
    (ROOT / "web" / "test" / "parity_cases.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    (ROOT / "web" / "test" / "parity_cases.js").write_text("window.PARITY_CASES = " + json.dumps(out) + ";\n", encoding="utf-8")
    print(f"{len(cases)} deterministic cases, {len(mc)} companies")


if __name__ == "__main__":
    main()
