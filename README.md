# Bayesian Earnings Casino

**Distributions of company results, not point estimates.** A probabilistic earnings research platform: Bayesian
driver models simulate a company's next quarter thousands of times, compare it with expectations, carry it into a
valuation, and explain which assumption matters. The research half asks, on **44,005 S&P 500 earnings
announcements (2004-2025)** with I/B/E/S consensus and CRSP returns, whether Bayesian models predict *outcomes*
better than simple baselines, how prices *react*, and whether any of it improves trading decisions - with every
hypothesis pre-registered before the validation and test years were touched.

It is also a course: every algorithm - conjugate updating, credible intervals, Monte Carlo, Metropolis-Hastings,
Gibbs sampling, Hamiltonian Monte Carlo, MCMC diagnostics, hierarchical models, Bayesian regression and model
comparison, proper scoring rules - is derived step by step in [`docs/tutorial`](docs/tutorial/00_index.md),
implemented from scratch in NumPy/SciPy, and checked against a production library (SciPy, scikit-learn, ArviZ,
NumPyro).

**Live terminal:** <https://rasmuscodes.github.io/projects/earnings-casino/> - the engine runs in your browser.

## Findings (pre-registered; out of sample, test period 2019-2025 unless stated)

| | Hypothesis | Result |
|---|---|---|
| H1 | Hierarchical beta-binomial beats the pooled base rate (EPS beats, log loss) | **supported**: 0.5347 vs 0.5630, difference -0.028 [-0.033, -0.023] |
| H2 | Bayesian logistic regression with features (HMC) beats the hierarchical rate | **supported**: 0.5047 vs 0.5347, -0.030 [-0.034, -0.026]; AUC 0.725 |
| H3 | That model is calibrated (slope interval contains 1, ECE <= 0.02) | **not supported**: slope 1.15 [1.09, 1.21] - a little too timid; ECE 0.026 |
| H4 | Hierarchical Student-t beats pooled Student-t for revenue surprises (CRPS) | **supported**: -0.00205 [-0.00226, -0.00182], about 7% lower; 80% intervals cover 79.7% |
| H5 | Consensus x (1 + predicted surprise) is more accurate than consensus (revenue) | **supported**: MAPE 3.47% vs 3.66%, median APE 1.85% vs 2.06% |
| H6 | Student-t errors beat normal errors for announcement returns (log score) | **supported**: +0.050 [0.035, 0.070] per event |
| H7 | Realised news explains announcement returns out of sample | **supported**: R^2 6.3% |
| H8 | Trading the probabilistic forecast earns a positive net return | **not supported**: net Sharpe 0.56, t 1.43 (p 0.08) |
| H9 | Probabilistic beats point-forecast trading | **not supported**: Sharpe difference +0.31 [-0.18, 0.77] |
| HG1 | Hierarchical Dirichlet-multinomial beats the pooled mix (guidance revisions: lower / maintain / raise, log loss) | **supported**: 0.9941 vs 1.0435, -0.049 [-0.055, -0.044] |
| HG2 | Bayesian ordered logit with features (HMC) beats that hierarchy | **supported**: 0.9810 vs 0.9941, -0.013 [-0.023, -0.003] |
| HJ1 | The predictable part of a guidance revision still moves the announcement return (two-sided) | **supported, barely, in the "over-anticipated" direction**: -0.79 pp per unit [-1.58, -0.003] |
| HJ2 | Prices react less to the predictable part of a revision than to its surprise | **supported**: -2.74 pp [-3.60, -1.93] |
| HJ3 | HJ1 on 2005-2014, years no forecast had touched (7,538 updates) | **not supported**, as expected in advance: -0.54 pp [-1.18, +0.03], Holm p 0.067 |
| HJ4 | HJ2 on 2005-2014 | **supported**: -2.22 pp [-2.89, -1.58] |
| HT1 | Press-release tone improves the reaction model's predictions (log score; every S&P 500 release, 13,567 test announcements) | **supported**: +0.00068 [+0.00007, +0.00129] per announcement, Holm p 0.014 |
| HT2 | Tone lowers the reaction model's squared error (out-of-sample R^2) | **supported**: out-of-sample R^2 6.56% -> 6.66%, +0.10 pp [+0.02, +0.18] |
| HT3 | Tone against the company's own earlier releases improves it too | **supported**, against the stated expectation: +0.00056 [+0.00016, +0.00096] |

HG1-HG2 come from an addendum pre-registered before any guidance-revision model was fitted; HJ1-HJ2 from a second
addendum committed before any return was related to a revision; HJ3-HJ4 from a third, committed before any forecast
existed for 2005-2014, which also fixed the pooled 2005-2025 estimate as the headline; HT1-HT3 from a fourth,
committed before any earnings release outside the exploratory semiconductor sample was downloaded.

What it means:

* **Outcomes are predictable; reactions to the predictable part are not.** The best beat model ranks quarters well
  (AUC 0.72) and a company-specific bias correction improves on the consensus itself - but the correlation between
  the expected and the realised announcement return is **0.002**. The market already prices a company's habit of
  beating. Long-short announcement trading on the forecasts did not clear costs reliably; no edge is claimed.
* **Partial pooling helped, but the data wanted less of it.** The hierarchical model beat complete pooling (H1), yet a
  company's own record with a short memory (1-3 year half-life) did better still, and a weak prior (worth 2 quarters)
  beat the empirical-Bayes prior (worth about 14). Company beat propensities drift; a stationary hierarchy
  underestimates how different companies are *now*. The hyperprior itself did not matter (full Bayes = empirical Bayes
  to four decimals with ~900 companies).
* **Guidance revisions follow habits, and analysts see them coming.** Across 4,443 fiscal-year EPS guidance updates
  (2019-2025), a raise was followed by another raise 60% of the time (47% of all updates were raises). The same
  pooling lesson held: the hierarchy beat one market-wide mix (HG1), but a company's own record with a 3-year memory
  did better still. The balance of upward and downward analyst revisions was the strongest feature. Dropping the
  ordered structure gave the best model (multinomial logit 0.958 vs ordered logit 0.981): a company's habit and its
  beat record make raises likelier without making cuts rarer, which one slope along lower < maintain < raise cannot
  express.
* **The predictable part of a revision is priced, if anything slightly more than priced.** Split each revision into
  what the model forecast three days earlier and the surprise. Across all 14,978 out-of-sample updates (2005-2025, the
  pre-registered headline), the announcement return moves with the surprise (+1.80 percentage points per unit of
  direction, interval +1.67 to +1.94) and not with the forecastable part (-0.61, interval -1.03 to -0.19). A quarter
  of that negative number is the forecast's own timidity: realised directions move 1.09 per unit of forecast, which
  alone gives -0.17 in a market that prices exactly what it knows. The rest, -0.44 (-0.86 to -0.02), is the plain
  slope of the return on the forecast, only just outside noise. On 2005-2014 alone the estimate is -0.54 and not
  significant (HJ3); without 2008-2009 it is -0.15. Analysts' consensus already sits above the previous guidance for
  about four in five of the likeliest raisers. Buying the likeliest raisers and shorting the likeliest cutters lost
  money in both periods (net Sharpe -0.59 in 2005-2014, -0.70 in 2019-2025).
* **Management tone adds a little, and it takes the whole S&P 500 to see it.** Loughran-McDonald tone of 39,342
  earnings releases (SEC 8-K item 2.02, 2004-2025): a release one standard deviation more positive goes with about
  +17 bp of announcement return given the numbers and guidance (interval +11 to +23 bp), the same in the fitting and
  the test years. Out of sample it lifts R^2 from 6.56% to 6.66% (HT1-HT3); in six of seven robustness checks the
  gain's interval includes zero, while the coefficient stays positive in all seven. The semiconductor-only study
  (1,458 announcements) pointed the same way but could not tell its +36 bp from zero. The words arrive with the
  numbers, so this is how prices read a release, not a trade.
* **Heavy tails are the default.** Surprises and announcement returns need Student-t errors (fitted degrees of
  freedom 2-5); normal models are badly calibrated in the tails (PIT distance 0.18 vs 0.04 for revenue).
* **Bayesian and penalised regression coincide at this sample size.** B4 (HMC, priors) and B5 (scikit-learn L2) give
  identical log loss to four decimals; Bayes pays off in the small-data pieces - single companies, short histories.

Full write-up: [`reports/RESEARCH_REPORT.md`](reports/RESEARCH_REPORT.md). Pre-registration:
[`reports/PREREGISTRATION.md`](reports/PREREGISTRATION.md) (committed as `47a3ac9` before any model saw 2015-2025)
and its four addenda: guidance revisions [`reports/PREREGISTRATION_ADDENDUM_GUIDANCE.md`](reports/PREREGISTRATION_ADDENDUM_GUIDANCE.md)
(`286ea64`), their pricing [`reports/PREREGISTRATION_ADDENDUM_PRICING.md`](reports/PREREGISTRATION_ADDENDUM_PRICING.md) (`e832388`),
the same pricing test on 2005-2014 [`reports/PREREGISTRATION_ADDENDUM_PRICING_EARLY.md`](reports/PREREGISTRATION_ADDENDUM_PRICING_EARLY.md) (`810dda6`)
and management tone in every S&P 500 earnings release [`reports/PREREGISTRATION_ADDENDUM_TONE.md`](reports/PREREGISTRATION_ADDENDUM_TONE.md) (`3b58663`).

## Company templates

AAOI, FTAI, CAT, COHR and NFLX ship as templates built from **SEC XBRL filings only** (public data): quarterly history,
Bayesian driver posteriors (population priors from ~1,000 companies), 20,000 scenarios of 2026 Q4, probabilities
against expectations, sensitivity and a scenario-linked valuation. Expectations are **company guidance where it is
public** (Netflix's Q4 2026 outlook) and otherwise a labelled naive benchmark - **no analyst consensus is shipped or
fabricated**; type your own in the terminal or import it from CSV. Example: P(Netflix Q4 2026 revenue > $13.442B
guidance) = 0.52, P(EPS > $0.67 guidance) = 0.69; gross margin explains 53% of its EPS uncertainty. Add any company
with a 5-line YAML file (`templates/companies/_TEMPLATE.yaml`): `bec simulate <TICKER>` then reads its SEC filings,
and `scripts/build_templates.py` adds it to the terminal.

## Quick start

```bash
python -m venv .venv && .venv/Scripts/activate      # Windows; source .venv/bin/activate elsewhere
pip install -r requirements.txt && pip install --no-deps -e .
pytest                                              # 85 tests, synthetic and public data only
bec synthetic-demo                                  # beat, reaction, decision, guidance and pricing code, planted answers
bec simulate NFLX --expect revenue=13442 eps_gaap=0.67   # P = 0.522 and 0.688, the terminal's numbers
bec beta 9.9 4.1 --record 7/10                      # conjugate beat-rate update
bec serve                                           # local API at http://127.0.0.1:8882/docs
python -m http.server 8881 --directory web          # the terminal, offline
```

Without WRDS, `bec synthetic-demo` runs the beat models, the reaction model and decision test, the guidance-revision
models and the pricing regression end to end on a synthetic panel whose answers are known. The reaction model must
recover a planted reaction, and the decision test must find an edge only in a market that ignores what the forecast
knows. In the pricing regression the market either prices what it knows (b_e = 0) or, with `--market naive`, treats
every revision as news (b_e = b_u); the demo also shows how a timid forecast pushes b_e below zero.

Rebuilding the research needs your own WRDS account (`pip install -r requirements-wrds.txt`):
`scripts/pull_wrds.py` -> `build_panel.py` -> `run_research.py all` (then `guidance`, `pricing`, `guidance_early` and
`pricing_early`; `drivers` and `tone` are the exploratory sections) -> `fetch_releases.py all` (public SEC 8-K press
releases; set `BEC_SEC_USER_AGENT`) -> `run_research.py tone_sp500` -> `build_priors.py` -> `build_templates.py` ->
`export_web.py` -> `make_parity_cases.py`. Everything is seeded and resumable; `docs/DATA.md` documents every rule.

## Status

**What works**, from the repository alone:
* The maths engine and the tutorial: every algorithm is checked against SciPy, scikit-learn, ArviZ or NumPyro, or
  against an exact answer (85 tests; CI on Python 3.12 and 3.13).
* Scenarios for the five templates. The terminal, `bec simulate` and the API agree exactly because they use the same
  shipped SEC histories, population priors and seed (`tests/test_templates.py`). The browser engine matches the Python
  code on 51 reference checks.
* The pre-registered study, sections A-K: aggregate results in `results/`, the write-up in the report.
  `bec synthetic-demo` runs the research code end to end on synthetic panels with planted answers.

**What needs your own access:** rebuilding the study from raw data needs a WRDS account (I/B/E/S, CRSP, Compustat),
and the tone study downloads about 40,000 press releases from SEC EDGAR.

**What I chose not to build:**
* React/TypeScript and Plotly. The terminal is plain JavaScript with its own SVG charts (hover tooltips, no build
  step, `// @ts-check` type checking), the convention of the site that hosts it, and its engine is parity-tested
  against the Python code.
* PyTorch. No part of this gains from a neural network; the models are small Bayesian ones whose posteriors are
  derived and checked by hand.
* DuckDB. The panel of 44,005 announcements fits in memory; it is stored as Parquet and read with pandas.
* An upload for your own company in the terminal, which runs the five templates. Other companies run through
  `bec simulate --history your.csv`, the API, or a YAML template that `scripts/build_templates.py` adds to the terminal.

## What is in the repository

| Path | Contents |
|---|---|
| `src/bec/inference/` | conjugate models, intervals, Monte Carlo and copulas, Metropolis-Hastings, Gibbs (incl. hierarchical Student-t), HMC, gradients, diagnostics, hierarchical grids, regression, WAIC / PSIS-LOO, NumPyro / ArviZ comparisons |
| `src/bec/forecast/` | accounting identities, Bayesian driver models, scenario engine, sensitivity, valuation, template loader |
| `src/bec/research/`, `src/bec/reaction/` | beat models B0-B5, surprise models S0-S2, guidance-revision models G0-G5 and their pricing test, reaction models R0-R2, decision test F0-F2, scoring rules and bootstrap |
| `src/bec/data/` | WRDS provider (optional), point-in-time panel, SEC XBRL loader, SEC 8-K press-release fetcher, Compustat priors, CSV import, synthetic panels |
| `src/bec/export/`, `src/bec/api/`, `src/bec/cli.py` | provenance-stamped JSON/CSV, FastAPI service, command line |
| `web/` | the research terminal (plain JavaScript engine + SVG charts; parity-tested against Python) |
| `docs/` | tutorial (12 chapters, 14 figures), architecture, data, APIs and output schemas |
| `reports/` | pre-registration and research report |
| `results/` | aggregate results with provenance (no vendor rows); `experiments.json` registry; `rts_experiments.json` |
| `templates/` | company templates (YAML), SEC histories (CSV), CSV import templates |

**Not in the repository:** I/B/E/S, CRSP and Compustat rows (licensed; `data/raw/` is git-ignored), per-event
predictions (`results/private/`), the SEC caches (XBRL facts and 8-K press releases). Published numbers are
aggregates computed from them.

## Integration

`project.json` (package, entry points, schemas, pipelines) and `rts.yaml` + `results/rts_experiments.json` (the
RTS quant terminal SDK) make the project machine-discoverable; every exported file carries timestamp, package and
model version, git commit, experiment id, config hash and data provenance ([`docs/API.md`](docs/API.md)). Nothing
here requires the central platform to run.

## Limitations

* I/B/E/S "street" actuals and consensus can be on different bases for a minority of firms (the trimmed tails of the
  surprise distributions), and the consensus used is the last *monthly* snapshot at least three days before the
  announcement, not the final pre-announcement consensus.
* Announcement times are I/B/E/S's; CAR[-1,+1] (correlation 0.92 with the headline window) guards against timing errors.
* GICS sectors are current, not point-in-time (grouping only).
* Templates use GAAP figures from XBRL; companies report non-GAAP EPS that consensus usually follows - enter the
  matching basis. XBRL quirks per company are documented in each YAML file.
* The valuation is an illustration of how outcome uncertainty propagates (explicit, editable dials), not a price target.
* Transaction costs are quoted half-spreads plus 2 bp; the index hedge is assumed costless; no capacity analysis.

MIT licence. Built by RasmusCodes.
