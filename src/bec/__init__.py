"""Bayesian Earnings Casino.

Probabilistic earnings forecasting and scenario simulation. The package is organised by what you would want to learn
or use, not by library:

* ``bec.inference``  - the mathematics, implemented from scratch with NumPy/SciPy: conjugate updating, credible
  intervals, Monte Carlo, Metropolis-Hastings, Gibbs sampling, Hamiltonian Monte Carlo, MCMC diagnostics,
  hierarchical models, Bayesian regression and model comparison.
* ``bec.forecast``   - drivers of a company's quarter (revenue, gross margin, operating expenses, ...) combined into
  revenue / EBITDA / EPS / free-cash-flow distributions, beat-miss probabilities against an expectation, guidance,
  valuation by scenario and sensitivity analysis.
* ``bec.reaction``   - announcement-window returns and a Bayesian model of how prices react to surprises; kept apart
  from the outcome forecasts on purpose.
* ``bec.data``       - providers (CSV import, SEC XBRL, optional WRDS, synthetic data with known answers).
* ``bec.research``   - chronological splits, scoring rules, calibration, experiments and the decision test.
* ``bec.export``     - standardized JSON/CSV outputs with provenance for other tools.
"""
from __future__ import annotations

__version__ = "0.1.0"

#: Version stamped into every exported result. Bump when a model's maths or defaults change, so stored outputs can
#: be traced to the code that produced them.
MODEL_VERSION = "bec-0.1.0"

__all__ = ["__version__", "MODEL_VERSION"]
