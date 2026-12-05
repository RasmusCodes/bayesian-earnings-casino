# Pre-registration addendum 3: the section J test on 2005-2014 (HJ3, HJ4)

Written 2026-12-05, before any G4 or G5 guidance-revision forecast existed for 2005-2014 and before any 2005-2014
return was related to a revision, its direction or a forecast. Committed to git before the code that runs it; the
commit hash is the timestamp.

**Why.** Section J (`PREREGISTRATION_ADDENDUM_PRICING.md`, commit `e832388`; results `67bb347`) found that the
announcement return follows the surprise in a guidance revision (b_u = +1.95 percentage points per unit of direction)
and not its predictable part, whose coefficient came out slightly negative: b_e = -0.79, 95% interval -1.58 to -0.003.
HJ1 was therefore supported only at the margin, and three of its six robustness checks put zero inside the interval.
The remedy for a fragile estimate is more data that nobody has looked at. CRSP returns start in 2004, and section I's
forecasting code refits its models at each year start from earlier revisions only, so the same forecasts can be made
for the years before 2015.

## What had been seen

* Everything listed in addendum 2, and section J's results for 2015-2025 (main test, robustness, descriptive tables).
* For 2005-2014: the number of guidance updates per year (table below); section I's training-period shares (39%
  raised, 43% maintained, 18% lowered in 2004-2014) and its training-period transition table; section E's reaction
  model, fitted on 2004-2018 with guidance-versus-consensus news (never the revision direction); section J's
  winsorisation bounds, which are percentiles of the 2004-2018 CAR[0,+1] of guidance-update events.
* Section I's run also produced G1-G3 forecasts for 2004-2014 as by-products (kept in a private file). They were never
  scored or related to returns. No G4 or G5 forecast exists for these years.
* No 2005-2014 return has been tabulated by revision direction or by any forecast.

## Sample

Section I's events (S&P 500 members at the announcement that issue fiscal-year EPS guidance within a day of it and had
earlier guidance for the same fiscal year) with CAR[0,+1] in CRSP, announced in **2005-2014**: every year before 2015
in which section I's own rule lets G5 be refitted (at least 500 earlier S&P-member revisions). 2004 has no earlier
revisions with a forecastable record, so it drops out by that rule.

| | 2005 | 2006 | 2007 | 2008 | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 | total |
|---|---|---|---|---|---|---|---|---|---|---|---|
| updates with CAR[0,+1] | 793 | 835 | 740 | 742 | 671 | 729 | 735 | 764 | 768 | 761 | 7,538 |

## Forecasts

E[d] = P(raise) - P(lower) from **G5**, with the settings section I selected on its validation years: C = 10, and the
G3 direction feature with a 3-year half-life. G5 is refitted at each year start on earlier S&P-member revisions with
exactly section I's code (`predict_g5`). For robustness: G2 (the company's own record, 3-year half-life) and G4 (the
ordered logit fitted by this project's HMC, with section I's settings and seed rule).

The settings were chosen on 2015-2018 revision outcomes (log loss), that is, on later years. The three G5 settings
scored within 0.0001 of each other there, and no return entered any choice.

Check before anything else: recomputing G5 for 2015-2026 with the same code must reproduce section I's stored
forecasts (largest absolute difference below 1e-6). Otherwise the run stops.

## Hypotheses

Same model as section J, **CAR = a + b_e E[d] + b_u u + e**, on 2005-2014:

* **HJ3**: b_e is not zero in 2005-2014 (two-sided) - the claim of HJ1 on the earlier years.
* **HJ4**: b_e < b_u in 2005-2014 (one-sided) - the claim of HJ2 on the earlier years.
* Inference as in section J: block bootstrap by calendar week of the announcement (2,000 resamples). HJ3 is supported
  if the 95% interval of b_e excludes zero, HJ4 if the one-sided 95% upper bound of b_e - b_u is below zero, each after
  Holm adjustment across HJ3 and HJ4.

Power: in 2019-2025 the bootstrap standard deviation of b_e was 0.40 with 4,443 updates; with 7,538 it should be near
0.31. If the true b_e were the 2019-2025 estimate (-0.79), HJ3 would be supported about three times in four; if b_e is
zero, a false "supported" has a 5% chance.

Stated expectation, as in addendum 2: HJ3 not supported (b_e = 0) and HJ4 supported.

## Pre-specified summaries (not hypotheses)

* **Pooled estimate** over every out-of-sample year with returns, 2005-2025 (2005-2014, the validation years 2015-2018
  and the test years 2019-2025; 14,978 updates), same model and bootstrap. From now on this is the project's headline
  estimate of b_e, whatever it shows.
* **Do the periods agree?** b_e(2005-2014) - b_e(2019-2025), with an interval from independent weekly bootstraps of
  the two periods (their weeks do not overlap).
* **Is the forecast calibrated?** The slope of d on E[d] (least squares, weekly bootstrap) in each period. A forecast
  that is too timid (slope above 1) makes b_e negative mechanically, by about b_u (1 - slope), even in a market that
  prices everything it knows. Reported next to b_e.

## Robustness (2005-2014; fixed now, reported whatever they show)

1. CAR[-1,+1] instead of CAR[0,+1].
2. Unwinsorised CAR[0,+1].
3. Adding the quarter's own news (EPS and revenue surprises, split into positive and negative parts, as in section J).
4. E[d] from G2 and from G4.
5. Raises and cuts separately (section J's split model).
6. Excluding 2008-2009.

## Descriptive (no hypothesis)

As in section J, for 2005-2014: mean CAR[0,+1] and mean realised direction by quintile of E[d] (section J's cutoffs,
from the 2015-2018 forecasts); the long-top / short-bottom-quintile trading rule after costs; the analysts' implied
revision (correlation with E[d], median by quintile); exploratory CAR[+2,+61]. Also the log losses of G2, G4 and G5 in
2005-2014 (how predictable revisions were then; not a test).

## Reporting rules

Reported whatever the sign, with every check above. The README, report, page and terminal will show HJ3-HJ4 next to
HJ1-HJ2 and lead with the pooled estimate. Anything else is exploratory.
