# Pre-registration addendum 2: is the predictable part of a guidance revision priced? (section J)

Written 2026-12-04, before any stock return was related to a guidance-revision forecast or to the realised direction
of a revision. Committed to git before the code that runs it; the commit hash is the timestamp. It answers the
question that section I (`PREREGISTRATION_ADDENDUM_GUIDANCE.md`, commit `286ea64`) left open: section I showed that
revisions are partly predictable from public information; this section asks whether the market already knows.

## What had been seen

* Section I: per-event forecasts of the revision (lower / maintain / raise) from G0-G5 for 2015-2026 and their scores.
  G5 (multinomial logistic regression) had the best validation log loss (0.9727) and the best test log loss
  (0.9578). Section I used no returns.
* Section E: realised guidance news moves prices - fiscal-year EPS guidance relative to the consensus at that moment
  carried +0.75% of CAR[0,+1] per standard deviation (2004-2018 fit). That feature compares guidance with the
  consensus, not with the previous guidance; the revision direction was never used there.
* Section F: expected announcement returns built from the beat and surprise forecasts were uncorrelated with realised
  returns (0.002); guidance news was set to its training mean there.
* No return of a guidance-update event has been tabulated by revision direction or by any section I forecast.

## Sample

Section I's events - S&P 500 members at the announcement that issue fiscal-year EPS guidance within a day of it and
had earlier guidance for the same fiscal year - that have CAR[0,+1] in CRSP. Primary period: **test 2019-2025**. The
validation years 2015-2018 are reported as a second out-of-sample period. 2026 has no CRSP returns and is excluded.

## Variables

* Realised direction **d** = -1 (lower), 0 (maintain), +1 (raise), as in section I.
* Predictable part **E[d] = P(raise) - P(lower)** from G5, the model with the best validation log loss in section I,
  made at the forecast origin (three days before the announcement) from models refitted at each year start.
* Unexpected part **u = d - E[d]**.
* Return: CAR[0,+1] (stock minus S&P 500 over the reaction day and the next session) in percent, winsorised at the
  1st and 99th percentiles of the CAR[0,+1] of the 2004-2018 guidance-update events (pre-test returns, already used
  by section E).

## Model and hypotheses

Least squares: **CAR = a + b_e E[d] + b_u u + e**. If the predictable part of the revision is in the price before the
announcement, b_e = 0 (nothing predictable is left to react to) while b_u > 0. If the market reacted to the realised
direction as though nothing had been predictable (a naive market), b_e = b_u.

* **HJ1**: b_e is not zero - the predictable part still moves the announcement price (incompletely or excessively
  priced). Two-sided.
* **HJ2**: b_e < b_u - the market reacts less to the predictable part of a revision than to its surprise. One-sided.
* Inference: block bootstrap by calendar week of the announcement (2,000 resamples), as in sections A-I. HJ1 is
  supported if the 95% interval of b_e excludes zero, HJ2 if the one-sided 95% upper bound of b_e - b_u is below
  zero, each after Holm adjustment across HJ1 and HJ2 (bootstrap p-values; two-sided for HJ1).
* Reported with both: the share of the reaction that was anticipated, 1 - b_e / b_u, with its bootstrap interval.

Stated expectation: HJ1 not supported (public information about the coming news should already be in the price, as
for beats in section F); HJ2 supported.

## Robustness (fixed now, reported whatever they show)

1. CAR[-1,+1] instead of CAR[0,+1].
2. Unwinsorised CAR[0,+1].
3. Adding the quarter's own news: EPS surprise / price and revenue surprise, each split into positive and negative
   parts and winsorised at the 2004-2018 1st/99th percentiles (as in section E).
4. E[d] from G2 (the company's own record only, no analyst information) and from G4 (ordered logit).
5. The validation years 2015-2018.
6. Raises and cuts separately: CAR = a + c_r P(raise) + c_l P(lower) + b_r (1[raise] - P(raise))
   + b_l (1[lower] - P(lower)).

## Descriptive (no hypothesis)

* Mean CAR[0,+1] and mean realised direction by quintile of E[d] (cutoffs from the 2015-2018 G5 forecasts).
* A trading rule: at the close before the reaction day, long one unit of the stock against the S&P 500 when E[d] is in
  the top quintile, short one unit in the bottom quintile, exit at the close of the next session; costs and daily book
  as in section F (2 x (quoted half-spread + 2 bp); net Sharpe, Newey-West t).
* The analysts' implied revision, (consensus at the announcement - previous guidance midpoint) / price: its
  correlation with E[d] and its mean by quintile of E[d] - how much of the predictable revision the consensus holds.
* Exploratory: CAR[+2,+61] regressed on E[d] and u (does either predict the next three months?).

## Reporting rules

Reported whatever the sign, with every robustness check above. Anything else is exploratory.
