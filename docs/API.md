# APIs and output schemas

Three ways to use the project from other tools: the Python package, a local HTTP API, and the exported files. The
web terminal uses a fourth, the JavaScript engine.

## Python

```python
import numpy as np
from bec.inference.conjugate import BetaBinomial
BetaBinomial(9.9, 4.1).update(7, 10).prob_success()            # 0.704

from bec.forecast.scenario import Expectation, prepare_history, run
from bec.forecast.templates import TEMPLATE_SEED, load_population_priors, template_drivers
ds = template_drivers("NFLX")              # shipped SEC history + population priors: the terminal's model
res = run(ds, n=20000, seed=TEMPLATE_SEED, expectations=[Expectation("revenue", 13442, "guidance")])
res["expectations"][0]["p_above"]                               # 0.522, as in the terminal
sim = ds.simulate(10000, np.random.default_rng(0), shift={"rev_growth": 0.03}, sd_mult={"gross_margin": 1.5})

from bec.data.csv_provider import load_history_csv              # your own company
from bec.forecast.drivers import fit_drivers
ds = fit_drivers(prepare_history(load_history_csv("my_history.csv")), priors=load_population_priors())
```

The command line does the same: `bec simulate NFLX --expect revenue=13442` (add `--refresh` to read the latest SEC
filings instead of the shipped history, `--default-priors` for weakly informative priors, `--history my.csv` for your
own company).

## HTTP API (`uvicorn bec.api.app:app` or `bec serve`)

| Method | Path | Body / result |
|---|---|---|
| GET | `/health` | version, model version, templates, whether results / the WRDS panel are present |
| GET | `/companies` | `[{ticker, name, sector, forecast_quarter}]` |
| GET | `/companies/{ticker}` | the `bec.template_summary` document |
| POST | `/simulate` | `{ticker, n, seed, expectations: [{measure, value, kind}], shift: {driver: delta}, sd_mult: {driver: k}, corr_scale}` -> quantiles and `p_above` with Monte Carlo s.e.; the terminal's model (shipped history, population priors), default seed 20261201 |
| POST | `/conjugate/beta-binomial` | `{alpha, beta, successes, trials, level}` -> posterior, mean, `p_next`, equal-tailed and HPD intervals, log evidence |
| POST | `/conjugate/normal` | `{prior_mean, prior_sd, observation, noise_sd}` -> posterior mean/sd, weight on the observation |
| GET | `/experiments` | the experiment registry |
| GET | `/results/{section}` | stored outputs of beat, surprise, drivers, reaction, decision, sensitivity, samplers, guidance, pricing, priors, templates |

Interactive documentation at `/docs` when the server runs. Driver names: `rev_growth, gross_margin, opex_growth,
da_ratio, nonop_ratio, tax_rate, share_growth, capex_ratio, other_cash_ratio`.

## Exported files

Every JSON file has this envelope (CSV files carry it in a sibling `<name>.meta.json`, plus `columns` and `rows`):

```json
{
  "schema": "bec.<kind>", "schema_version": "1.0",
  "generated_at": "2026-12-01T06:19:41Z", "package_version": "0.1.0", "model_version": "bec-0.1.0",
  "git_commit": "<sha>", "experiment_id": "EXP-A-eps_beat", "config": {...}, "config_sha256": "...",
  "data_provenance": [{"key": "ibes", "source": "...", "licence": "licensed; only derived statistics are published"}],
  "result_kind": "out_of_sample | in_sample | synthetic | live",
  "payload": {...}
}
```

| Schema | File | Payload |
|---|---|---|
| `bec.beat_summary` | `results/beat/<target>.json` | `selection` (validation choices), `periods.{validation,test,extension}.<model>` = `{n, base_rate, mean_p, log_loss, brier, reliability, resolution, uncertainty, ece, auc, cal_intercept, cal_slope, cal_slope_lo, cal_slope_hi, reliability_table[]}`, `by_year[]`, `hypotheses` (H1-H3 for eps_beat), `b3_hyper[]`, `b4_fits{year: diagnostics}` |
| `bec.beat_metrics` | `results/beat/<target>_metrics.csv` | one row per (period, model) |
| `bec.surprise_summary` | `results/surprise/<rev\|eps\|gm>.json` | `periods.<period>.<S0\|S1\|S2>` = `{n, crps, log_score, pit_ks, cover80, cover95, pit_hist, mean_pred_mean}`, `hypotheses` (H4, H5), `s1_fits`, `s2_fits` (yearly hyperparameters) |
| `bec.reaction_summary` | `results/reaction/reaction.json` | test scores of R0-R2, out-of-sample R^2, `coefficients_train[]`, `coefficients_test_refit[]` (`feature, mean, lo, hi, std_effect`), `eps_response_curve`, H6, H7 |
| `bec.tone_study` | `results/reaction/tone_study.json` | exploratory semiconductor tone study (section E): `variants.<name>` = `{test_log_score, oos_r2, coef_train, coef_full_sample}`, `log_score_gain_tone`, `log_score_gain_abnormal_tone`, correlations with the surprises |
| `bec.tone_sp500` | `results/reaction/tone_sp500.json` | section K (addendum 4): `sample_flow`, `variants.<numbers only \| numbers + tone \| numbers + abnormal tone>` = `{test_log_score, test_mse, oos_r2, nu_median_full, coef_train, coef_full_sample, coef_test_refit}` (coefficients `{mean, lo, hi, per_sd_bp}` per sd of tone), `hypotheses` (HT1-HT3: bootstrap `{estimate, lo, hi, p_le_0, n_blocks}`, Holm `{p_holm, reject}`, `supported`; HT2 adds `r2_gain`, `r2_gain_lo`, `r2_gain_hi`), `correlations_with_net_tone`, `by_year[]`, `test_deciles[]`, `robustness.<check>` = `{n_train, n_test, log_score_gain, r2_gain, coef_train}`, training standardisation of tone |
| `bec.release_match` | `results/reaction/release_match.json` | 8-K item 2.02 match and fetch report: `announcements, with_cik, matched, match_rate, gap_days{gap: n}, by_year[]` (`announcements, with_cik, matched, match_rate, fetched, with_release_text, with_100_words`), `exhibit_types`, `fetch_status` |
| `bec.decision_summary` | `results/decision/decision.json` | `strategies.<F0\|F1\|F2>` = `{n_trades, mean_daily_net, sharpe_net, nw_t, p_one_sided, log_growth_per_year, hit_rate, ...}`, `cumulative`, `deciles`, H8, H9 |
| `bec.guidance_revision_summary` | `results/guidance/guidance_revisions.json` | section I: `selection`, `periods.<period>.<G0..G5>` (log loss, Brier, accuracy, ECE, reliability), `hypotheses` (HG1, HG2), `descriptive` (transitions), `by_year[]`, `g3_hyper[]`, `g4_fits{year}`, `library_check` |
| `bec.guidance_pricing_summary` | `results/pricing/guidance_pricing.json` | section J, 2019-2025: `main` = `{n, n_weeks, r2, intercept, b_e, b_u, diff, anticipated}` (each `{estimate, lo, hi, lower_95, upper_95, p_two_sided, boot_sd, ...}`), `hypotheses` (HJ1, HJ2), `robustness`, `descriptive` (quintiles, trading rule, implied revision, drift), `winsor_bounds_pct`, `quintile_cutoffs` |
| `bec.guidance_pricing_early_summary` | `results/pricing/guidance_pricing_early.json` | addendum 3: the same fields for 2005-2014 with `hypotheses` (HJ3, HJ4); `pooled` (2005-2025, the headline) and `by_period`; `period_difference_2005_2014_minus_2019_2025`; `calibration.<period>` = `{slope, b_e_implied_by_calibration, gap, anticipated_minus_slope, ...}`; `forecasts` (reproduction check, 2005-2014 log losses, G4 diagnostics); `consistency_with_section_j` |
| `bec.prior_sensitivity` | `results/sensitivity/prior_sensitivity.json` | per target and hyperprior: test log loss, Brier, ECE, difference vs empirical Bayes |
| `bec.sampler_comparison` | `results/samplers/sampler_comparison.json` | eight schools (exact grid, Gibbs, HMC centred / non-centred, NumPyro NUTS) and the beat regression (HMC, centred post-hoc, Laplace, NumPyro) |
| `bec.driver_priors` | `results/priors/driver_priors.json` | per driver: regressors, prior mean, absolute coefficient covariance |
| `bec.template_summary` | `results/templates/<T>.json` | history, driver posteriors (prior and posterior mean/sd per coefficient, NIG parameters), copula correlation, scenario quantiles and histograms, expectations with `p_above`, sensitivity, valuation |
| `bec.experiment_registry` | `results/experiments.json` | list of `{experiment_id, schema, file, generated_at, model_version, git_commit, result_kind, data_provenance}` |

`rts.yaml` (manifest) and `results/rts_experiments.json` follow the RTS quant terminal SDK, so the project is
discovered with its hypotheses, out-of-sample status and costs stated rather than inferred. `project.json` describes
the package, entry points, schemas and data needs for any other tool.

## JavaScript engine (`web/engine.js`, global `BEC`)

`simulateCompany(company, {n, seed, shift, sdMult, corrScale, paramUncertainty})`, `incomeStatement(drivers)`,
`valuation(sim, outcomes, company, dials)`, `sensitivity(sim, y, drivers)`, `betaBinomialUpdate`, `normalUpdate`,
`mhStep`, `hmcStep`, `essOneChain`, plus distributions and linear algebra. `company` is one entry of
`web/data/templates.json`. Parity with Python: `web/test/parity.html`, `node tests/js/parity.mjs` (47 checks).
