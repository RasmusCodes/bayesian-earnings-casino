# Pre-registration addendum: guidance revisions (section I)

Written 2026-12-03, before any guidance-revision model was fitted or scored. Committed to git before the code that
runs it; the commit hash is the timestamp. The original pre-registration (`PREREGISTRATION.md`, commit `47a3ac9`)
covers sections A-H; this addendum adds the one forecasting target from the project brief that it did not cover.

## What had been seen

* Training-period counts only (2004-2014, S&P 500 members): 8,283 announcements at which a company updated its
  fiscal-year EPS guidance relative to earlier guidance for the same fiscal year - 39% raised, 43% maintained,
  18% lowered - across 453 companies.
* Fiscal-year EPS guidance news (guidance vs consensus) was already a feature of the reaction model (section E), whose
  coefficients are reported. No model of the *direction* of revisions had been fitted, and no validation- or test-period
  revision outcome had been looked at.

## Target and sample

At an announcement where the company issues fiscal-year EPS guidance (I/B/E/S `det_guidance`, issued within a day of
the announcement) and had earlier guidance for the same fiscal year, the change in the guidance midpoint:
**raise** (> +$0.005), **maintain** (within +-$0.005), **lower** (< -$0.005). S&P 500 members at the announcement;
forecast origin three days before it; periods as in the main study: train 2004-2014, validation 2015-2018,
**test 2019-2025**, outcome-only extension 2026.

## Models

| Model | Description |
|---|---|
| G0 | uniform, 1/3 each |
| G1 | pooled Dirichlet(1,1,1)-multinomial over earlier S&P revisions, re-estimated each year; half-life in {none, 3y} chosen on validation |
| G2 | company's own earlier revisions, Dirichlet(1,1,1) prior; half-life in {none, 3y} chosen on validation |
| G3 | hierarchical Dirichlet-multinomial: population concentration vector by empirical Bayes (maximum Dirichlet-multinomial marginal likelihood over companies' discounted counts, companies with >= 3 earlier revisions), re-estimated each year; company posterior predictive; half-life in {none, 3y} chosen on validation |
| G4 | Bayesian ordered logit (lower < maintain < raise) fitted each year by this project's HMC, features known at the origin: G3's expected direction (P(raise) - P(lower)), the company's own EPS-beat rate (3-year half-life), 3-month consensus EPS revision, up/down revision balance, dispersion, log market cap |
| G5 | scikit-learn multinomial logistic regression on G4's features (no ordering), C in {0.1, 1, 10} chosen on validation |

Primary metric: multiclass log loss. Also the multiclass Brier score, accuracy, and expected calibration error of
P(raise) and of P(lower).

* **HG1**: test log loss of G3 < G1.
* **HG2**: test log loss of G4 < G3.
* Test: per-event log-loss differences, block bootstrap by calendar week (2,000 resamples); supported if the one-sided
  95% upper bound is below zero after Holm adjustment across HG1 and HG2.

Stated expectation: HG1 is likely (companies have guidance habits - some raise every quarter), HG2 plausible (analysts
revise toward guidance before it changes). G5 vs G4 is descriptive: does the ordering assumption cost anything?

## Reporting rules

Reported whatever the sign, with validation selections and their validation scores. Anything else is exploratory.
