# Pre-registration

Written 2026-11-28, before any model was fitted to, or evaluated on, the validation (2015-2018) or test
(2019-2025) announcements. Committed to git before the research scripts run; the commit hash is the timestamp.

## What had been seen before writing this

* The panel checks printed, for **every** year 2004-2025 (test years included): the number of S&P 500
  announcements, the share of EPS beats, revenue beats and gross-margin misses, and the mean announcement return.
  EPS beat rates drift upward (about 66% in 2004 to 77% in 2025). That observation motivated including discounted
  (recency-weighted) variants below; the validation period, not the test period, chooses among them.
* On training data only (2004-2014): company beat rates are over-dispersed relative to binomial noise (variance
  ratio 3.2 for EPS, 2.7 revenue, 3.6 gross-margin misses), moderately persistent (first-half vs second-half
  correlation 0.32 / 0.18 / 0.25), and surprises are extremely heavy-tailed (revenue surprise kurtosis about 1,460).

No forecasting model had been fitted to anything when this was written.

## Data and sample

* WRDS pulls of 2026-11-27 (38 tables, 9,316,585 rows; `data/raw/wrds/manifest.json`): I/B/E/S unadjusted EPS
  actuals and monthly consensus (fpi 6), level measures (revenue SAL, gross margin GRM, EBITDA EBI) from the
  adjusted tables (not per-share, so unaffected by splits), company guidance (`det_guidance`), CRSP `dsf_v2` daily
  returns to 2025-12-31 and the S&P 500 index (`dsp500_v2`), Compustat quarterly, CCM links. Code: `bec/data/wrds.py`
  (sha256 prefix b654d0f9087f6759) and `bec/data/panel.py` (4981e0c056233d45).
* Events: quarterly announcements by companies in the S&P 500 on the announcement date (point in time;
  survivorship-free membership from CRSP), USD. Forecast origin = the latest monthly consensus snapshot dated at
  least 3 calendar days before the announcement.
* Per measure, an event enters that measure's sample when the consensus has at least 2 estimates. EPS events whose
  share basis changed between the snapshot and the announcement (`split_flag`) are dropped.
* Periods by announcement date: **train** 2004-01-01..2014-12-31, **validation** 2015-01-01..2018-12-31,
  **test** 2019-01-01..2025-12-31. Announcements from 2026 (I/B/E/S data to August 2026) form an outcome-only
  extension that is reported but not part of any hypothesis.
* Walk-forward: models are re-estimated at the start of each calendar year from events announced before that date.
  A company's own record (beats, past surprises) is updated through every announcement before the origin.

## A. Beat / miss probabilities

Targets: EPS beat (actual > consensus mean; **primary**), revenue beat, gross-margin miss, EBITDA beat.

| Model | Description |
|---|---|
| B0 | 0.5 |
| B1 | pooled base rate, Beta(1,1)-binomial over all earlier events, half-life h in {none, 3y, 1y} chosen on validation |
| B2 | company's own record only, Beta(1,1) (Laplace rule), half-life chosen on validation from the same set |
| B3 | hierarchical beta-binomial: population Beta(alpha, beta) by empirical Bayes each year from discounted company records (companies with >= 4 earlier events), company posterior predictive; half-life from {none, 5y, 3y, 2y} chosen on validation |
| B4 | Bayesian logistic regression with sector random intercepts (non-centred), fitted by this project's HMC; features: B3's logit, dispersion, 3-month consensus revision, up/down revision balance, log analyst count, log market cap, quarter guidance vs consensus (+ missing indicator), last quarter's outcome |
| B5 | scikit-learn L2 logistic regression on the same features, C in {0.01, 0.1, 1, 10} chosen on validation |

Primary metric: log loss. Also Brier score (with Murphy decomposition), expected calibration error (10 equal-count
bins), AUC, calibration intercept and slope.

* **H1**: test log loss of B3 < B1 for EPS beats.
* **H2**: test log loss of B4 < B3 for EPS beats.
* Test for H1/H2: per-event log-loss differences, block bootstrap by calendar week (2,000 resamples); supported if
  the one-sided 95% upper bound of the mean difference is below zero after Holm adjustment across H1 and H2.
* **H3** (calibration): B4 on test has a calibration-slope 95% interval that contains 1 and ECE <= 0.02.
* Secondary, no hypothesis: the same comparisons for revenue beats, gross-margin misses and EBITDA beats.

## B. Surprise distributions

Targets: revenue surprise (actual/consensus - 1; **primary**), EPS surprise / price, gross-margin surprise (pp).
Evaluation samples are trimmed identically for every model: |revenue surprise| <= 0.5, |EPS surprise / price| <= 0.1,
|GM surprise| <= 10 pp (drop rates reported).

| Model | Description |
|---|---|
| S0 | pooled normal (expanding window) |
| S1 | pooled Student-t (location, scale, degrees of freedom by maximum likelihood each year) |
| S2 | hierarchical Student-t: company locations shrunk toward the population, company scales shrunk on the log scale, fitted by Gibbs sampling with Metropolis steps; predictive integrates over the posterior |

Metrics: CRPS (primary), log score, PIT uniformity (KS distance), 80% and 95% interval coverage.

* **H4**: test CRPS of S2 < S1 for revenue surprises (same bootstrap, one-sided 5%).

## C. Accuracy against consensus

Revenue point forecast = consensus x (1 + median of S2's predictive surprise), compared with the consensus mean.

* **H5**: test mean absolute percentage error of the S2-adjusted forecast < the consensus's (paired, block bootstrap,
  one-sided 5%).

## D. Driver-based financial model (exploratory)

For test events with at least 16 quarters of Compustat history available at the origin, compare revenue CRPS of
(i) the driver model alone (history only), (ii) consensus + S2 surprise distribution, and (iii) a precision-weighted
Bayesian fusion of (i) and (ii). Reported without a hypothesis.

## E. Market reaction (kept separate from A-D)

Target: market-adjusted return CAR[0,+1] around the reaction day (announcements at or after 16:00 react the next
session). Features (winsorised at the training 1st/99th percentiles): EPS surprise / price and revenue surprise,
each split into positive and negative parts; gross-margin surprise; guidance news released with the announcement
(next-quarter revenue and EPS guidance vs the consensus at that moment; fiscal-year EPS guidance vs consensus),
with missing indicators; pre-announcement run-up CAR[-21,-2]; dispersion; 3-month revision. Fitted on 2004-2018,
evaluated on 2019-2025 *conditional on the realised news* (explaining reactions, not forecasting them).

| Model | Description |
|---|---|
| R0 | unconditional Student-t |
| R1 | linear regression, normal errors (conjugate normal-inverse-gamma) |
| R2 | linear regression, Student-t errors (Gibbs, degrees of freedom sampled) |

* **H6**: test log predictive density of R2 > R1 (block bootstrap, one-sided 5%).
* **H7**: R2's out-of-sample R^2 of the predictive mean on test > 0 (block bootstrap, one-sided 5%).
* Descriptive: coefficients with 95% credible intervals in train vs test periods.
* Exploratory, no hypothesis: management commentary - Loughran-McDonald net tone of the earnings press release,
  on the subsample of semiconductor companies whose 8-K releases are available locally.

## F. Do probabilistic forecasts improve decisions?

At the close before the reaction day, take a position in the stock hedged with the S&P 500 and exit at the close of
reaction day +1 (return = CAR[0,+1]). Expected returns come from the A/B forecasts pushed through the reaction model
fitted on pre-test data; announcement-time guidance news is unknown at entry and set to its training mean.

| Strategy | Rule |
|---|---|
| F0 | long every announcer (earnings-announcement premium baseline) |
| F1 | point forecast: plug the mean predicted surprises into the reaction model; long/short one unit if the expected return exceeds costs |
| F2 | probabilistic: expected return integrates the (asymmetric) reaction over the predictive surprise distribution by Monte Carlo; size = 0.25 x Kelly (mean / predictive variance), capped at one unit; trade only if the expected return exceeds costs |

Costs: round trip = 2 x (quoted half-spread at the origin + 2 bp); the index hedge is assumed costless (stated).
Daily book return = average over open positions (zero when none). Metrics: mean daily net return, annualised Sharpe,
Newey-West t (5 lags), log growth.

* **H8**: F2's mean daily net return on test > 0 (Newey-West t, one-sided 5%).
* **H9**: F2's net Sharpe > F1's (block bootstrap by week, one-sided 5%).

Stated expectation before running: H8 and H9 are probably rejected, because a company's tendency to beat is public
and likely priced.

## G. Prior sensitivity and H. sampler comparison (descriptive)

* B3 and S2 re-run on test with alternative hyperpriors: empirical Bayes (default), full Bayes on a grid with the
  BDA (alpha + beta)^(-5/2) hyperprior, a strong fixed concentration (alpha + beta = 100) and a weak one (2).
* Samplers on the eight-schools model and on one training window of B4: this project's HMC, Gibbs/Metropolis
  where applicable, and NumPyro NUTS - posterior summaries, R-hat, ESS per second.

## Reporting rules

All pre-registered results are reported whatever their sign. Validation-period selections are recorded with their
validation scores. Anything not listed here is labelled exploratory.
