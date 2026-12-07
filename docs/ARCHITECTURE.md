# Architecture

```
                 public                                   licensed (local only)
  SEC XBRL --> data/sec.py --+            WRDS --> data/wrds.py --> data/raw/wrds/*.parquet
  your CSV --> data/csv_provider.py      |                                   |
  synthetic --> data/synthetic.py        |                 data/panel.py (point-in-time events)
                                         v                                   |
                       forecast/drivers.py (Bayesian NIG regressions,        v
                         population priors from data/compustat.py)   research/beat_models.py    (A: B0-B5)
                                         |                           research/surprise_models.py (B, C: S0-S2)
                       forecast/scenario.py (copula simulation,      reaction/model.py           (E: R0-R2)
                         accounting.py, expectations, sensitivity,   research/decision.py        (F: F0-F2)
                         valuation)                                  research/metrics.py (scores, bootstrap)
                                         |                                   |
                                         +--------> export/writer.py <-------+
                                                  (envelope: provenance, versions, ids)
                                                         |
                             results/*.json, *.csv  -->  scripts/export_web.py  -->  web/ (terminal)
                                                         |
                                             api/app.py (FastAPI), cli.py

  inference/  conjugate, intervals, montecarlo, mh, gibbs, hmc, models, diagnostics, hierarchical,
              regression, compare (WAIC / PSIS-LOO), compare_libs (NumPyro / ArviZ, optional)
```

**Separation of concerns.** `inference` knows nothing about finance; `forecast` knows nothing about I/B/E/S or CRSP;
`research` and `reaction` never import the web code; outcome forecasting (A-D) and market reaction (E) are separate
modules joined only in the decision test (F).

**Press releases (section K).** `data/releases.py` indexes EDGAR 8-K item 2.02 filings, matches them to
announcements and turns the EX-99 exhibits into text with the standard library; `scripts/fetch_releases.py` runs it
(resumable, throttled), and `reaction/tone.py` scores the text with the Loughran-McDonald word lists for
`run_research.py tone_sp500`. The release cache stays local (`data/raw/releases/`).

**Templates.** `forecast/templates.py` loads a template company the way the terminal runs it: the shipped SEC history
in `templates/data/`, the population priors in `results/priors/driver_priors.json` and the templates' seed. `bec
simulate`, the API and `scripts/build_templates.py` all use it, and `tests/test_templates.py` checks that the command
line reproduces every probability the terminal shows.

**Determinism.** Every stochastic step takes an explicit seed (`numpy.random.default_rng`, `SeedSequence.spawn` for
chains). Re-running a section reproduces its outputs exactly.

**Point in time.** Population-level parameters are re-estimated at each calendar-year start from events announced
before it; a company's own record updates through every announcement before the forecast origin; nothing dated after
the origin enters a forecast. Tests in `tests/test_research.py` check the origin rule on toy data.

**Optional dependencies.** Core: NumPy, SciPy, pandas, PyArrow (Parquet), PyYAML. Research: scikit-learn, matplotlib,
requests. Comparisons: NumPyro/JAX, ArviZ. WRDS: SQLAlchemy, psycopg2. API: FastAPI, uvicorn. The terminal is plain
JavaScript with no build step (the hosting site's convention), type-checked with `// @ts-check` comments.
