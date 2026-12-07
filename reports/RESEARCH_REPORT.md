# Research report: Bayesian earnings forecasts, reactions and decisions

*Pre-registered in `reports/PREREGISTRATION.md` (git commit `47a3ac9`, 2026-11-28) before any model was fitted to the
validation (2015-2018) or test (2019-2025) announcements. Section 9 (guidance revisions) was pre-registered separately
in `reports/PREREGISTRATION_ADDENDUM_GUIDANCE.md` (commit `286ea64`, 2026-12-03) before any revision model was fitted,
and section 10 (whether the predictable part of a revision is priced) in `reports/PREREGISTRATION_ADDENDUM_PRICING.md`
(commit `e832388`, 2026-12-04) before any return was related to a revision, with its replication on 2005-2014 in
`reports/PREREGISTRATION_ADDENDUM_PRICING_EARLY.md` (commit `810dda6`, 2026-12-05) before any forecast for those years
existed. Section 12 (management tone in every S&P 500 earnings release) was pre-registered in
`reports/PREREGISTRATION_ADDENDUM_TONE.md` (commit `3b58663`, 2026-12-06) before any release outside the exploratory
semiconductor sample was downloaded. Everything below is reported whatever its sign.*

## 1. Data and design in one page

* **Sample.** Quarterly announcements by companies in the S&P 500 on the announcement date (CRSP membership,
  survivorship-free), 2004-2025: 44,005 events, 957 companies. I/B/E/S street EPS, revenue (SAL), gross margin (GRM) and
  EBITDA (EBI) actuals and monthly consensus snapshots; I/B/E/S company guidance; CRSP daily returns and quotes;
  Compustat quarterly for priors. 2026 announcements (to August) form an outcome-only extension.
* **Forecast origin.** The latest consensus snapshot dated at least three days before the announcement. Population
  parameters are re-estimated at each calendar-year start from earlier events; a company's own record includes every
  earlier announcement.
* **Splits.** Train 2004-2014, validation 2015-2018 (all choices), test 2019-2025 (run once with the frozen design).
* **Scores.** Log loss (primary), Brier with Murphy decomposition, ECE, AUC, calibration slope; CRPS, log score, PIT
  and interval coverage for distributions. Differences are tested with a block bootstrap over calendar weeks
  (2,000 resamples); H1/H2 are Holm-adjusted.

Base rates move: S&P 500 companies beat the EPS consensus in 60-74% of announcements before 2018 and 71-83% since
(77% in 2025). Revenue beats range 44-78% by year, gross-margin misses 39-55%.

## 2. Beat and miss probabilities (section A)

Test period 2019-2025, S&P 500 members, common sample (every model has a forecast):

| Model | EPS beat LL | AUC | ECE | slope | Revenue beat LL | Gross-margin miss LL | EBITDA beat LL |
|---|---|---|---|---|---|---|---|
| B0 coin | 0.6931 | 0.500 | 0.251 | - | 0.6931 | 0.6931 | 0.6931 |
| B1 pooled rate (half-life 1y) | 0.5630 | 0.497 | 0.033 | - | 0.6417 | 0.6921 | 0.6340 |
| B2 company only (half-life 3y / 1y) | 0.5315 | 0.675 | 0.046 | 0.92 | 0.6090 | 0.6406 | 0.5857 |
| B3 hierarchical beta-binomial (EB) | 0.5347 | 0.669 | 0.041 | 1.41 | 0.6172 | 0.6571 | 0.5908 |
| **B4 Bayesian logistic, sector effects, HMC** | **0.5047** | **0.725** | 0.026 | 1.15 | **0.5814** | **0.6331** | **0.5688** |
| B5 logistic regression (scikit-learn) | 0.5047 | 0.725 | 0.026 | 1.14 | 0.5815 | 0.6332 | 0.5688 |

n = 13,978 (EPS), 13,906 (revenue), 8,811 (gross margin), 13,123 (EBITDA). Validation choices: half-lives B1 1y,
B2 3y (EPS) / 1y (others), B3 5y (EPS, revenue) / 3y (gross margin, EBITDA); B5 C = 10 (EPS) / 0.1.

* **H1 supported.** B3 - B1 = -0.0283 [-0.0330, -0.0234], Holm p < 0.001.
* **H2 supported.** B4 - B3 = -0.0299 [-0.0336, -0.0265], Holm p < 0.001.
* **H3 not supported.** B4's calibration slope 1.151 [1.091, 1.211] excludes 1 (forecasts a little too timid) and
  ECE 0.026 exceeds 0.02. On the other three targets B4's ECE is 0.011-0.042 and its slope 1.05.

**What drives a beat** (B4, standardised features, fit on 2004-2025 for the 2026 forecasts): the company's own
propensity (B3 logit, +0.41), the balance of upward over downward analyst revisions in the past month (+0.38), last
quarter's outcome (+0.18), lower dispersion (-0.12), size (+0.08), quarter guidance above consensus (+0.04 with a
+0.06 presence effect); sector intercepts spread little (tau 0.12 on the logit scale).

**Not anticipated in the pre-registration: the company-only rate beat the hierarchy.** B2 (Beta(1,1) prior on the
company's own discounted record) beat B3 on every target in both validation and test, and B3's calibration slope of
1.4-1.5 says it shrinks too much. The prior-sensitivity study (section G) confirms it: weaker pooling helps.

## 3. Surprise distributions and accuracy against consensus (sections B, C)

Test period, trimmed identically for all models (|revenue surprise| <= 50%, |EPS surprise / price| <= 0.1,
|gross-margin surprise| <= 10 pp; 0.5%, 0.4% and 3.5% of events removed):

| Surprise | Model | CRPS | log score | 80% cover | 95% cover | PIT KS |
|---|---|---|---|---|---|---|
| revenue (n 13,855) | S0 normal | 0.03021 | 1.358 | 89.2% | 94.4% | 0.177 |
| | S1 Student-t | 0.02854 | 1.680 | 78.8% | 94.3% | 0.073 |
| | **S2 hierarchical t** | **0.02649** | **1.834** | 79.7% | 94.1% | 0.038 |
| EPS / price (n 13,965) | S0 | 0.00223 | 3.830 | 94.5% | 97.1% | 0.289 |
| | S1 | 0.00175 | 4.715 | 77.6% | 95.2% | 0.110 |
| | **S2** | **0.00165** | **4.871** | 77.6% | 92.2% | 0.056 |
| gross margin, pp (n 8,433) | S0 | 1.122 | -2.195 | 85.0% | 92.6% | 0.096 |
| | S1 | 1.098 | -2.044 | 76.3% | 93.9% | 0.034 |
| | **S2** | **1.035** | **-1.925** | 75.4% | 92.5% | 0.035 |

* **H4 supported.** Revenue CRPS S2 - S1 = -0.00205 [-0.00226, -0.00182] (7.2% lower). Also lower for EPS
  (-0.000103 [-0.000113, -0.000094]) and gross margin (-0.063 [-0.072, -0.053]).
* **H5 supported.** Consensus x (1 + S2 median surprise): mean absolute percentage error 3.47% vs 3.66% for the
  consensus mean (difference -0.19 pp [-0.22, -0.15]); median 1.85% vs 2.06%.

Fitted population (2019 refit, revenue): mean company surprise +0.85% with spread 1.0 pp across companies, company
noise scales spread by a factor of e^0.67 around 2.8%, tails t with 3 degrees of freedom. Consensus is biased low on
average and the bias is company-specific and persistent enough to be learned.

## 4. Driver models (section D, exploratory)

The driver regressions of the scenario engine use population priors estimated on Compustat (998-1,002 companies per
driver: e.g. revenue-growth persistence 0.67 +- 0.21, operating leverage 0.32 +- 0.32, tax rate 0.225 +- 0.08).

The exploratory test: for 11,975 test-period announcements with at least 16 quarters of revenue history, a
history-only revenue driver (log year-over-year growth, AR(1), conjugate NIG on the last 24 quarters announced before
the origin, weakly informative prior - the Compustat prior would leak because it was estimated with data through 2026)
against the consensus-based S2 distribution and a precision-weighted fusion of the two:

| Revenue forecast, test 2019-2025 | CRPS (fraction of consensus) | mean absolute error |
|---|---|---|
| history-only driver model | 0.0858 | 10.1 pp |
| consensus (point) | - | 3.87 pp |
| consensus + S2 surprise distribution | **0.0274** | **3.65 pp** |
| fusion of the two (independent Gaussian measurements) | 0.0341 | - |

The driver model is three times worse than consensus. Fusing it in *hurts* (+0.0067 [0.0033, 0.0111]): its own
predictive variance understates its real error, so precision weighting gives it 29% of the weight it does not earn.
Bayesian forecast combination is only as good as the measurement variances fed into it - those must be estimated from
out-of-sample errors (and errors of the two sources are correlated), not taken from each model's internal posterior.
This is why the scenario engine treats consensus or guidance as the anchor and the driver model as the structure
that explains *why* an outcome lands where it does.

## 5. Market reaction (section E)

Target CAR[0,+1] (stock minus S&P 500, reaction day and next session). Fitted 2004-2018 (29,743 events), evaluated
on 2019-2025 (13,979) conditional on the realised news:

| Model | log score | CRPS | PIT KS |
|---|---|---|---|
| R0 unconditional t | 1.3907 | 0.0336 | 0.035 |
| R1 normal regression | 1.3715 | 0.0326 | 0.039 |
| R2 t regression (nu about 5) | **1.4212** | 0.0327 | 0.041 |

* **H6 supported.** R2 - R1 log score +0.050 [0.035, 0.070].
* **H7 supported.** Out-of-sample R^2 6.3% (bootstrap interval of the squared-error gain excludes zero).

Standardised effects (coefficient x feature sd, train fit; test refit in brackets): EPS beat +0.88% (+0.61%),
fiscal-year EPS guidance vs consensus +0.75% (+0.71%), EPS miss +0.50% (+0.35%), next-quarter EPS guidance +0.48%
(+0.33%), next-quarter revenue guidance +0.39% (+0.52%), revenue miss +0.21%, revenue beat +0.16% (+0.28%), gross-margin
surprise +0.08% (+0.14%), pre-announcement run-up -0.11% (reversal), 3-month revision -0.10%. The intercept is
-0.40% (-0.28%): meeting expectations exactly is mildly disappointing. Guidance carries about as much as the
quarter itself, and the coefficients are stable across the two periods.

**Management commentary (exploratory, pre-registered as such).** Loughran-McDonald net tone of the earnings press
release, 100 x (positive - negative words) / words after removing table rows, contact lines and safe-harbour
paragraphs, for the semiconductor companies whose 8-K item 2.02 releases are cached locally (3,170 releases, 52
companies). Matched to 1,458 announcements of 27 companies in the panel (filing accepted within a day of the
announcement date; 891 in 2009-2018, 567 in 2019-2025), the reaction model R2 was refitted with and without tone:

| R2 on the semiconductor subsample | test log score | out-of-sample R^2 | tone effect per sd, train [95%] | full sample [95%] |
|---|---|---|---|---|
| numbers and guidance only | 1.0657 | 6.48% | - | - |
| + net tone | 1.0657 | 6.45% | +23 bp [-19, +63] | +36 bp [-1, +78] |
| + abnormal tone (vs the company's earlier releases) | 1.0650 | 6.39% | +0 bp [-42, +47] | +0 bp [-35, +34] |

Out-of-sample gain in log score from tone: -0.00006 [-0.0037, +0.0038]; from abnormal tone -0.0007 [-0.0038, +0.0026].
Tone is almost uncorrelated with the surprises (0.02 with EPS, 0.02 with revenue) and only weakly with guidance news
(0.09), so it is not a restatement of the numbers - but in this sample it adds no explanatory power out of sample.
The point estimate (more positive releases, slightly better reactions) is in the direction the literature reports;
with 891 training events the interval is about +-40 bp per standard deviation, too wide to separate a real effect of
that size from zero. Section 12 repeats the test, pre-registered, on every S&P 500 announcement since August 2004.

## 6. Do probabilistic forecasts improve decisions? (section F)

Hold the stock against the S&P 500 from the close before the reaction day to the close of the next session; expected
returns from the section A/B forecasts pushed through R2 (fitted 2004-2018 only); guidance news set to its training
mean. Costs 2 x (quoted half-spread + 2 bp), 7.2 bp on average.

| Strategy | trades | net Sharpe | Newey-West t | hit rate |
|---|---|---|---|---|
| F0 long every announcer | 13,979 | -0.36 | -0.94 | 49.6% |
| F1 point forecast | 10,897 | 0.25 | 0.69 | 49.4% |
| F2 probabilistic, quarter-Kelly | 10,551 | 0.56 | 1.43 | 49.6% |

* **H8 not supported** (p = 0.077). **H9 not supported**: F2 - F1 Sharpe +0.31 [-0.18, 0.77].
* The diagnosis is clean: the correlation between expected and realised announcement returns is 0.002 (F2) and
  -0.002 (F1); by decile of expected return, realised returns are flat. The asymmetric reaction makes
  E[g(s)] exceed g(E[s]) by 6 bp on average (Jensen), but neither tracks what happens.

Reading: knowing that a company will probably beat is worth nothing if everyone knows it. The surprise that moves
prices is relative to the expectation the market actually holds (often above the published consensus), and the
forecasts of beats are built from public information that is already in that expectation.

## 7. Prior sensitivity (section G)

Hierarchical beta-binomial on test (log loss; ECE in brackets):

| Hyperprior | EPS beat | Revenue beat |
|---|---|---|
| empirical Bayes (default) | 0.5347 (0.041) | 0.6172 (0.037) |
| full Bayes on a grid, (alpha + beta)^-5/2 | 0.5347 (0.041) | 0.6172 (0.037) |
| fixed concentration 100 (heavy pooling) | 0.5550 (0.075) | 0.6316 (0.057) |
| fixed concentration 2 (light pooling) | **0.5309** (0.034) | **0.6150** (0.032) |
| exploratory: EB with 1-year half-life | 0.5542 (0.062) | 0.6352 (0.050) |
| reference: company only, 1-year half-life | 0.5384 (0.071) | 0.6090 (0.045) |

With about 900 companies the choice between empirical and full Bayes is immaterial; the pooling *strength* is not.
Light pooling beats the estimated strength on both targets, consistent with drifting propensities: a stationary
hierarchy measures the spread of long-run average beat rates, which is narrower than the spread of current ones.
A natural next model is a dynamic hierarchy (a random walk in each company's log-odds).

## 8. Samplers (section H)

Eight schools with a half-Cauchy(5) prior on tau; exact grid posterior mu 7.81, E[tau] 3.64:

| Sampler | E[mu] | E[tau] | R-hat (tau) | ESS (tau) | ESS / s | divergences |
|---|---|---|---|---|---|---|
| own HMC, non-centred | 7.81 | 3.62 | 1.000 | 6,499 | 1,157 | 0 |
| own HMC, centred | 7.91 | 4.20 | 1.018 | 210 | 7 | 121 |
| NumPyro NUTS (incl. JIT compile) | 7.92 | 3.64 | 1.000 | 4,641 | 115 | 2 |
| own Gibbs (uniform tau prior; exact 7.93 / 6.58) | 8.08 | 6.79 | 1.011 | 665 | 749 | - |

The centred sampler cannot enter the funnel's neck: it overstates tau and diverges. On the beat regression
(2004-2014 window, 21,717 events, 9 features, 12 sector intercepts) this project's HMC and NumPyro agree on every coefficient to
three decimals (NumPyro 93 s, min ESS 3,934; this project's HMC 215 s, min ESS 1,640, max R-hat 1.006); the Laplace approximation
without sector effects is close. In the pre-registered walk-forward, B4 was refitted with short runs (2 chains x 400
draws) and its population intercept parameters showed R-hat up to 1.2; predictions were unaffected (B4 = B5 to four
decimals) and longer runs converge, so this is reported as a run-length warning, not a model failure.

## 9. Guidance revisions: lower, maintain or raise? (section I, pre-registered addendum)

**Target.** At an announcement where a company issues fiscal-year EPS guidance (I/B/E/S, within a day of the
announcement) and had earlier guidance for the same fiscal year, the change in the midpoint: raise (> +$0.005),
maintain, or lower (< -$0.005). 22,169 such updates, 16,704 by S&P 500 members. Training 2004-2014: 8,283 updates,
39.2% raised, 43.1% maintained, 17.7% lowered. Test 2019-2025: 4,443 updates, 46.8% raised, 34.1% maintained, 19.1%
lowered - with 31% lowered in 2020 and 69% raised in 2021. Forecasts use information dated three days before the
announcement. Models (details in the addendum and `docs/tutorial/12_guidance_revisions.md`): G0 one third each; G1 one
market-wide Dirichlet mix; G2 the company's own record with a Dirichlet(1,1,1) prior; G3 the hierarchical
Dirichlet-multinomial with an empirical-Bayes population prior; G4 a Bayesian ordered logit fitted yearly by this
project's HMC on G3's expected direction, the company's EPS-beat rate and the consensus features; G5 scikit-learn's
multinomial logistic regression on the same features (no ordering).

Test period 2019-2025, S&P 500 members (n = 4,443, 326 calendar weeks):

| Model | Validation choice | log loss | Brier | accuracy | ECE raise | ECE lower |
|---|---|---|---|---|---|---|
| G0 one third each | - | 1.0986 | 0.6667 | 19.1% | 0.135 | 0.142 |
| G1 pooled mix | 3-year half-life | 1.0435 | 0.6317 | 46.8% | 0.061 | 0.048 |
| G2 company only | 3-year half-life | 0.9693 | 0.5791 | 53.4% | 0.030 | 0.029 |
| G3 hierarchical Dirichlet-multinomial | 3-year half-life | 0.9941 | 0.5962 | 53.3% | 0.051 | 0.026 |
| G4 ordered logit, own HMC | - | 0.9810 | 0.5860 | 53.3% | 0.038 | 0.039 |
| G5 multinomial logit (scikit-learn) | C = 10 | **0.9578** | **0.5730** | **54.6%** | 0.026 | 0.026 |

Validation log loss (2015-2018, n = 2,997) behind the choices: G1 1.0505 (no discounting 1.0555), G2 0.9806 (1.0051),
G3 0.9960 (0.9988), G5 0.9727 at every C; G4 0.9862.

| | Hypothesis | Result |
|---|---|---|
| HG1 | test log loss G3 < G1 | **supported**: -0.0494 [-0.0546, -0.0442], one-sided 95% bound -0.0449, Holm p < 0.001 |
| HG2 | test log loss G4 < G3 | **supported**: -0.0131 [-0.0233, -0.0026], one-sided 95% bound -0.0043, Holm p 0.0055 |

Descriptive comparisons (not hypotheses): company only minus hierarchy G2 - G3 = -0.0248 [-0.0335, -0.0166]; no
ordering minus ordering G5 - G4 = -0.0232 [-0.0298, -0.0170]; G4 - G1 = -0.0626 [-0.0728, -0.0517].

What it means:

* **Guidance habits are real.** On the test years a raise was followed by another raise 60% of the time (47% of all
  updates were raises) and a cut by another cut 30% of the time (19% overall); in training, 56% and 32%. A company's own
  record with a 3-year memory cuts the log loss by 0.074 against one market-wide mix.
* **Pooling helped, but the data again wanted less of it.** The hierarchy beat the market-wide mix (HG1), yet the
  company's own record did better still. The empirical-Bayes prior was worth 16-32 updates during the test years
  (2025: Dirichlet(4.15, 6.65, 9.48)), so a company with eight (discounted) earlier updates got only a fifth to a
  third of the weight on its own record. It is the beat-rate lesson of section 7 again: habits drift and differ more than a
  stationary population prior allows.
* **Analysts see revisions coming.** G4's coefficients per standard deviation (2019 fit, posterior sd about 0.02): the
  balance of upward and downward analyst revisions +0.47, the company's habit +0.26, its EPS-beat rate +0.19,
  dispersion -0.10, size +0.07, the size of the 3-month consensus revision 0.00. They barely move across the twelve
  yearly refits (up/down balance 0.46-0.51).
* **The ordering costs more than it saves.** Dropping the ordered (proportional-odds) structure gave the best model.
  Exploratory unordered coefficients on the 2019 training window (`scripts/guidance_exploratory.py`, per sd, raise vs
  maintain / lower vs maintain): analysts' up/down balance +0.39 / -0.35 behaves as a scale, but the habit (+0.35 /
  +0.07) and the beat rate (+0.30 / +0.06) make raises likelier without making cuts rarer, size makes cuts rarer
  without making raises likelier (-0.02 / -0.17), and dispersion makes both changes rarer (-0.17 / -0.08). An ordered
  model has to give each feature one slope along the whole scale. It also under-forecast cuts (mean P(lower) 15.2%
  against 19.1% observed).
* **Samplers.** The yearly G4 fits (2 chains x 400 draws) had max R-hat 1.005-1.014, min bulk ESS 213-460 and no
  divergences. On the 2019 training window (11,280 updates) 4 chains x 1,000 draws of this project's HMC and NumPyro NUTS
  on the same model agree within 0.065 posterior sd on every coefficient (cutpoint c1 -1.6626 vs -1.6624; NumPyro 81 s
  including compilation, this project's HMC 425 s on a shared machine).
* **2026 extension** (435 updates, 54% raised, 12% lowered; outcome only): G2 0.8638, G5 0.8653, G4 0.8936, G3 0.8986,
  G1 0.9732 - the same ranking, with worse calibration (ECE of P(raise) 0.09-0.14) as the raise share reached a new high.

Whether the predictable part of a revision is already in the price is the subject of section 10.

## 10. Is the predictable part of a guidance revision priced? (section J, pre-registered addenda 2 and 3)

**Design.** Two pre-registrations: `reports/PREREGISTRATION_ADDENDUM_PRICING.md` for the test years 2019-2025,
committed before any return was related to a revision, and `reports/PREREGISTRATION_ADDENDUM_PRICING_EARLY.md` for
2005-2014, committed before any G4 or G5 forecast existed for those years, after the first test came out supported
only at the margin. The second also fixed the pooled 2005-2025 estimate as the headline, whatever it showed. Each
guidance update's realised direction d (-1 lower, 0 maintain, +1 raise) splits into the part G5 could forecast three
days earlier, E[d] = P(raise) - P(lower), and the surprise u = d - E[d]. Least squares of the announcement return on
both: CAR[0,+1] = a + b_e E[d] + b_u u, in percentage points, winsorised at the 2004-2018 1st/99th percentiles
(-15.7%, +14.4%), with a weekly block bootstrap (2,000 resamples). If the market already holds the predictable part,
b_e = 0; if it ignored it, b_e = b_u. G5 was chosen for its best validation log loss in section 9. For 2005-2014 it was
refitted at each year start with the same code and settings, from earlier revisions only (recomputing it for
2015-2026 reproduced section 9's stored forecasts exactly).

**Headline: every out-of-sample year with returns, 2005-2025** (14,978 updates, 985 weeks):

| | estimate | 95% interval |
|---|---|---|
| b_u, reaction to the surprise | +1.80 | [+1.67, +1.94] |
| b_e, reaction to the predictable part | -0.61 | [-1.03, -0.19] |
| b_e - b_u | -2.41 | [-2.87, -1.96] |
| share anticipated, 1 - b_e / b_u | 134% | [111%, 157%] |
| G5's calibration slope k (least squares of d on E[d]) | 1.09 | [1.03, 1.15] |
| b_e implied by that calibration, b_u (1 - k) | -0.17 | [-0.27, -0.06] |
| the rest, g = b_e - b_u (1 - k) | -0.44 | [-0.86, -0.02] |

**Why the calibration rows.** In any sample, least squares with an intercept gives exactly

  b_e = b_u (1 - k) + g,

where k is the slope of d on E[d] and g is the slope of CAR on E[d] alone. (The normal equation for E[d] reads
Cov(CAR, E[d]) = b_e Var(E[d]) + b_u Cov(u, E[d]), and Cov(u, E[d]) = (k - 1) Var(E[d]).) A market that prices what
it knows, CAR = a + b (d - E_m), and knows at least what the forecast knows has g = 0, so b_e = b_u (1 - k): a
forecast that is too timid (k > 1) makes b_e negative with nothing mispriced, and the share anticipated equals k
rather than 1. G5 is a little timid, which explains about a quarter of b_e. The remaining g = -0.44 says that companies
expected to raise do slightly worse at the announcement than companies expected to cut, which a market pricing exactly
what it knows would not show. Its interval only just excludes zero (p 0.04).

**By period:**

| Period | n | b_e [95%] | b_u | anticipated | calibration slope k | g [95%] |
|---|---|---|---|---|---|---|
| 2005-2014 (addendum 3) | 7,538 | -0.54 [-1.18, +0.03] | 1.67 | 133% | 1.03 | -0.50 [-1.11, +0.09] |
| 2015-2018 (validation) | 2,997 | -0.65 [-1.40, +0.19] | 1.93 | 134% | 1.30 | -0.08 [-0.83, +0.71] |
| 2019-2025 (addendum 2) | 4,443 | -0.79 [-1.58, -0.003] | 1.95 | 141% | 1.09 | -0.61 [-1.35, +0.16] |
| **pooled 2005-2025** | 14,978 | **-0.61 [-1.03, -0.19]** | 1.80 | 134% | 1.09 | -0.44 [-0.86, -0.02] |

The periods agree: b_e(2005-2014) - b_e(2019-2025) = +0.25 [-0.70, +1.16] (independent weekly bootstraps; the two
periods share no week). The reaction to the surprise was a little smaller in the earlier years (b_u difference -0.28
[-0.61, +0.06]). In 2015-2018 the forecast's timidity (k = 1.30) accounts for almost all of b_e.

| | Hypothesis | Result |
|---|---|---|
| HJ1 | b_e is not zero, 2019-2025 (two-sided) | **supported, at the margin**: -0.79 [-1.58, -0.003], Holm p 0.048 |
| HJ2 | b_e < b_u, 2019-2025 | **supported**: -2.74 [-3.60, -1.93], one-sided 95% bound -2.03, Holm p < 0.001 |
| HJ3 | b_e is not zero, 2005-2014 (two-sided) | **not supported**: -0.54 [-1.18, +0.03], Holm p 0.067 |
| HJ4 | b_e < b_u, 2005-2014 | **supported**: -2.22 [-2.89, -1.58], one-sided 95% bound -1.71, Holm p < 0.001 |

The stated expectation was "not supported" for HJ1 and HJ3 and "supported" for HJ2 and HJ4. HJ1 came out supported by
the pre-registered rule, but barely: the bootstrap p of 0.048 carries a Monte Carlo error of about +-0.005, and
week-clustered standard errors (a check added after that run) give p 0.043. HJ3 came out as expected. With the pooled
estimate: the predictable part of a revision earns no positive announcement return in any period and a slightly
negative one overall, about a quarter of which is the forecast's timidity.

Robustness, all fixed in the addenda (b_e, CAR in percentage points per unit of direction):

| Specification | 2005-2014 | 2019-2025 |
|---|---|---|
| **pre-registered**: G5, CAR[0,+1] winsorised | -0.54 [-1.18, +0.03] | -0.79 [-1.58, -0.003] |
| CAR[-1,+1] | -0.52 [-1.15, +0.16] | -0.58 [-1.35, +0.19] |
| unwinsorised CAR[0,+1] | -0.57 [-1.27, +0.12] | -0.83 [-1.66, -0.01] |
| adding the quarter's EPS and revenue surprises | -1.11 [-1.66, -0.50] | -1.35 [-2.12, -0.61] |
| E[d] from G2 (the company's own record only) | +0.23 [-0.38, +0.80] | -0.68 [-1.58, +0.22] |
| E[d] from G4 (ordered logit) | -0.50 [-1.10, +0.15] | -0.90 [-1.73, -0.08] |
| excluding 2008-2009 | -0.15 [-0.75, +0.46] | - |

The estimate is negative in 12 of 13 cells, but 8 of the 13 intervals include zero. On 2005-2014 it leans on the crisis years
(-0.15 without 2008-2009) and turns positive with the company's own record as the forecast (G2). Holding the quarter's
own surprises fixed makes it more negative in both periods. The anticipated share on 2005-2014 is 109-188% across the
specifications, except G2 (85%).

Raises and cuts separately: an unexpected cut costs -1.73 [-2.07, -1.40] in 2005-2014 and -2.56 [-3.01, -2.14] in
2019-2025, an unexpected raise earns +1.63 [+1.36, +1.92] and +1.49 [+1.11, +1.89]. The predictable parts (P(raise):
-0.49 [-1.45, +0.52] and -1.25 [-3.20, +0.73]; P(lower): +0.68 [-1.86, +3.14] and -0.16 [-3.59, +3.21]) are too noisy
to say which side carries the negative b_e.

Descriptive, quintiles of E[d] with cutoffs from the validation years (more test-period updates fall in the top
quintile because raises became more common after 2018):

| Quintile | mean E[d] | raised | lowered | mean CAR[0,+1] (se) | consensus above previous guidance | n |
|---|---|---|---|---|---|---|
| **2005-2014** | | | | | | |
| 1 | -0.07 | 20% | 31% | +0.25% (0.14) | 39% | 1,483 |
| 2 | 0.13 | 29% | 21% | +0.10% (0.12) | 58% | 1,590 |
| 3 | 0.23 | 37% | 16% | -0.27% (0.13) | 66% | 1,431 |
| 4 | 0.34 | 47% | 15% | -0.14% (0.14) | 75% | 1,455 |
| 5 | 0.53 | 62% | 9% | -0.05% (0.12) | 84% | 1,579 |
| **2019-2025** | | | | | | |
| 1 | -0.10 | 19% | 34% | +0.20% (0.20) | 42% | 716 |
| 2 | 0.13 | 29% | 26% | +0.07% (0.23) | 49% | 564 |
| 3 | 0.24 | 41% | 22% | +0.16% (0.23) | 54% | 599 |
| 4 | 0.35 | 49% | 17% | -0.08% (0.19) | 68% | 866 |
| 5 | 0.54 | 66% | 11% | -0.29% (0.14) | 77% | 1,698 |

How predictable revisions were in 2005-2014 (descriptive; S&P members with all three forecasts, n 7,539): log loss
G2 0.9901, G5 0.9911, G4 1.0002, against 1.0986 for one third each. In the earlier years the company's own record did
as well as the model with features, which pulled ahead from 2015 (G5 0.9727 vs G2 0.9806 in 2015-2018, 0.9578 vs
0.9693 in 2019-2025; section 9).

What it means:

* **The market prices the forecastable part of guidance, over 21 years.** Prices move with the surprise in a revision
  (+1.80 percentage points per unit of direction, pooled) and not positively with what public information predicted,
  in any period. The same holds for beats (section 6): the habit that makes a revision predictable is public, and the
  price already reflects it.
* **"More than priced" is mostly not about the market.** The share anticipated is above 100% in every period, which
  this section first read as a market whose bar for a likely raiser sits above the model's. Part of it is the forecast:
  G5 is slightly timid (k = 1.09 pooled, 1.30 in 2015-2018), and a timid forecast makes b_e negative in a market that
  prices exactly what it knows. The remainder, g = -0.44 pooled, is marginal, and on 2005-2014 it leans on 2008-2009.
  This is a reading, not a test: compensation for risk or other news correlated with E[d] would give the same sign.
* **Analysts lean the same way.** The consensus at the announcement already sits above the previous guidance for
  77-84% of the top quintile and 39-42% of the bottom one (rank correlation of the implied revision with E[d] 0.31 in
  2005-2014 and 0.27 in 2019-2025; median implied revision -2.8 to +5.8 and -1.7 to +2.2 bp of the share price from
  bottom to top quintile).
* **Not worth trading.** Going long the top quintile and short the bottom one against the S&P 500 over the two
  reaction days (descriptive, not a hypothesis) lost in both periods: 2005-2014, 3,062 trades, net Sharpe -0.59
  (Newey-West t -1.86), gross -0.36, mean round-trip cost 0.103%; 2019-2025, 2,414 trades, net Sharpe -0.70 (t -1.85),
  gross -0.57, cost 0.069%. In both periods the longs returned less than the shorted stocks (-0.06% vs +0.27% and
  -0.31% vs +0.19%).
* **No drift either** (exploratory): CAR[+2,+61] on the same two parts gives b_u +0.13 [-0.20, +0.46] (2005-2014) and
  -0.10 [-0.64, +0.45] (2019-2025), and b_e -1.28 [-2.55, +0.04] and +0.46 [-1.22, +2.04]: opposite signs, both
  intervals including zero.
* **Context** (exploratory): mean CAR[0,+1] was -1.87% after a cut (n 1,392), -0.26% after a maintain (3,207) and
  +1.12% after a raise (2,939) in 2005-2014; -2.53% (849), -0.11% (1,513) and +0.97% (2,081) in 2019-2025.

## 11. Outcome-only extension: 2026 announcements

January-August 2026 announcements by companies in the S&P 500 at the end of 2025 (CRSP membership ends there and is
carried forward). No model or choice ever saw these quarters. Outcome scores only (no CRSP returns or prices, so no
EPS-surprise-per-price scores).

| Target (base rate) | n | B1 pooled | B2 company | B3 hierarchical | B4 HMC | AUC (B4) |
|---|---|---|---|---|---|---|
| EPS beat (79.1%) | 1,442 | 0.5155 | 0.4801 | 0.4849 | **0.4631** | 0.734 |
| revenue beat (75.4%) | 1,437 | 0.5729 | 0.5469 | 0.5522 | **0.5272** | 0.722 |
| gross-margin miss (44.9%) | 777 | 0.6897 | **0.5871** | 0.6245 | 0.5917 | 0.755 |
| EBITDA beat (69.3%) | 1,366 | 0.6166 | 0.5549 | 0.5573 | **0.5303** | 0.751 |

Revenue-surprise distributions: CRPS S0 0.0279, S1 0.0264, **S2 0.0238**, with S2's 80%/95% intervals covering
83.6%/96.5% (slightly conservative); gross margin S2 1.067 vs S1 1.168. The ranking of the test period holds. Beat
rates reached new highs (79% for EPS) and calibration errors widened (B4 ECE 0.045 for EPS beats), the familiar cost
of a drifting base rate.

## 12. Management tone in every S&P 500 earnings release (section K, pre-registered addendum 4)

The semiconductor study in section 5 could not tell an effect of a few tens of basis points from zero. Addendum 4
(`3b58663`) fixed the same test for every S&P 500 announcement since 8-K item 2.02 began on 23 August 2004, before
any of the new releases was downloaded; the code (`0ba0257`) followed it.

**Data.** Section E's reaction sample from 2004-08-23 to 2025-12-31: 42,294 announcements by 943 companies. Each is
paired, through the company's current Compustat CIK, with the original 8-K listing item 2.02 that EDGAR accepted
between 3 days before and 6 days after the I/B/E/S announcement date (New York time; the closest filing, one filing
per announcement): 39,734 announcements (93.9%), 95% of them filed on the announcement date itself. The release is
the filing's EX-99.1 exhibit (else the next EX-99 in a fixed order), turned into text with the standard library.
All 39,734 filings were downloaded (39,824 requests, none failed); 39,362 contain a release with text and 39,342
(99.0% of the matched) a release of at least 100 words once table rows, contact lines and safe-harbour paragraphs are
removed. The pre-run data check asked for 90% of matched announcements in every year; the lowest was 95.1% (2004):

| | 2004 | 2005 | 2006 | 2007 | 2008 | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| announcements | 534 | 1,965 | 1,950 | 1,973 | 1,981 | 1,978 | 1,981 | 1,978 | 1,990 | 1,984 | 1,993 |
| matched to an 8-K | 472 | 1,733 | 1,731 | 1,764 | 1,802 | 1,825 | 1,849 | 1,833 | 1,847 | 1,847 | 1,863 |
| release of 100+ words | 449 | 1,662 | 1,679 | 1,723 | 1,771 | 1,799 | 1,830 | 1,818 | 1,835 | 1,831 | 1,850 |
| share of matched | 95.1% | 95.9% | 97.0% | 97.7% | 98.3% | 98.6% | 99.0% | 99.2% | 99.4% | 99.1% | 99.3% |

| | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| announcements | 2,001 | 1,999 | 2,002 | 2,006 | 1,997 | 1,997 | 2,003 | 1,996 | 1,998 | 1,995 | 1,993 |
| matched to an 8-K | 1,871 | 1,885 | 1,898 | 1,915 | 1,922 | 1,929 | 1,945 | 1,935 | 1,953 | 1,957 | 1,958 |
| release of 100+ words | 1,859 | 1,875 | 1,891 | 1,903 | 1,913 | 1,923 | 1,940 | 1,927 | 1,951 | 1,955 | 1,958 |
| share of matched | 99.4% | 99.5% | 99.6% | 99.4% | 99.5% | 99.7% | 99.7% | 99.6% | 99.9% | 99.9% | 100.0% |

Matching is weakest in 2004-2008 (88-91%): a company that now files under a new CIK (Alphabet, Disney, Medtronic)
loses its earlier filings. The addendum stated this and it was not repaired.

**Test.** Section E's R2 (Student-t regression on the surprises, guidance and controls, features winsorised at the
training 1st and 99th percentiles; Gibbs, 1,500 draws after 500) is fitted on 2004-08-23 to 2018 (25,775
announcements) and scored on 2019-2025 (13,567 announcements in 352 weeks; 901 companies in all), conditional on the
realised news. (a) numbers and guidance only; (b) (a) + net tone, Loughran-McDonald 100 x (positive - negative words)
/ words, standardised on the training years (mean +0.03, sd 0.87); (c) (a) + abnormal tone, net tone minus the mean
of the company's earlier releases (at least four; 91% of announcements have one), standardised the same way (mean
-0.09, sd 0.63), with its presence indicator.

| R2 on every analysed announcement | test log score | out-of-sample R^2 | tone per sd, fitted 2004-2018 [95%] | fitted 2004-2025 | refitted on 2019-2025 |
|---|---|---|---|---|---|
| (a) numbers and guidance only | 1.42249 | 6.56% | - | - | - |
| (b) + net tone | 1.42317 | 6.66% | +16.7 bp [+10.6, +23.0] | +17.9 bp [+11.9, +23.9] | +17.7 bp [+7.3, +28.7] |
| (c) + abnormal tone | 1.42305 | 6.64% | +10.3 bp [+3.3, +17.0] | +14.1 bp [+8.3, +20.0] | +19.5 bp [+9.0, +30.1] |

| | Hypothesis | Result |
|---|---|---|
| HT1 | (b) beats (a) in test log score | **supported**: +0.00068 [+0.00007, +0.00129] per announcement, Holm p 0.014 |
| HT2 | (b)'s predictive mean has a lower squared error than (a)'s | **supported**: out-of-sample R^2 +0.10 percentage points [+0.02, +0.18], Holm p 0.013 |
| HT3 | (c) beats (a) in test log score | **supported**: +0.00056 [+0.00016, +0.00096], Holm p 0.0075 |

Differences per test announcement, block bootstrap over the 352 weeks; p is the share of resamples whose mean gain is
at or below zero (0.014, 0.0065, 0.0025), Holm-adjusted across the three. The stated expectation was "supported" for
HT1 and HT2 and "not supported" for HT3, because abnormal tone had a coefficient of zero in the semiconductor sample;
HT3 came out supported. HT1's gain is about what the addendum's power calculation gives for an effect of 17 bp
(0.0006).

Robustness, all fixed in the addendum (net tone against (a), each on its own test announcements; p as above, single
checks without adjustment):

| Check | fitted / scored | log-score gain [95%] | p | R^2 gain | tone per sd, fitted [95%] |
|---|---|---|---|---|---|
| 1. matches within one day of the announcement | 25,408 / 13,537 | +0.00056 [-0.00005, +0.00118] | 0.0335 | +0.10 pp | +16.9 bp [+10.4, +23.5] |
| 2. CAR[-1,+1] | 25,775 / 13,567 | +0.00086 [+0.00011, +0.00164] | 0.0070 | +0.15 pp | +19.1 bp [+12.6, +25.3] |
| 3. R1 (normal errors) | 25,775 / 13,567 | +0.00052 [-0.00012, +0.00120] | 0.0580 | +0.10 pp | +22.5 bp [+15.0, +30.0] |
| 4. positive and negative word shares | 25,775 / 13,567 | +0.00041 [-0.00017, +0.00101] | 0.0775 | +0.09 pp | positive +12.2 bp [+6.2, +18.1], negative -11.8 bp [-18.1, -5.3] |
| 5. fitted 2004-2014, scored 2015-2018 | 18,247 / 7,528 | +0.00064 [-0.00012, +0.00141] | 0.0500 | +0.15 pp | +17.8 bp [+10.1, +25.1] |
| 6. uncleaned release | 25,775 / 13,567 | +0.00031 [-0.00016, +0.00080] | 0.0995 | +0.06 pp | +12.1 bp [+5.7, +18.3] |
| 7. without the 25 companies of the exploratory study | 24,867 / 13,083 | +0.00048 [-0.00011, +0.00108] | 0.0605 | +0.09 pp | +15.5 bp [+9.4, +22.1] |

The coefficient stays positive with an interval above zero in all seven: 15-23 bp per standard deviation, 12 bp on the
uncleaned release (tables and boilerplate dilute the words), and positive and negative words weigh about equally. The
out-of-sample gain is less sturdy: every estimate is positive (+0.00031 to +0.00086), but only the one-day match and
CAR[-1,+1] have p below 0.05, and only CAR[-1,+1]'s interval excludes zero. With a standard error of about 0.0003 on
a gain of about 0.0006, single checks landing either side of 0.05 is what to expect.

**Pre-specified summaries (no hypothesis).** Tone is nearly uncorrelated with the news in the same release (Pearson,
all 39,342 announcements): 0.04 with the EPS surprise, 0.03 with the revenue surprise, 0.02 with next-quarter revenue
guidance and 0.01 with fiscal-year EPS guidance against the consensus. Test period by decile of net tone:

| net-tone decile (training cutoffs) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| test announcements | 1,284 | 1,652 | 1,684 | 1,525 | 1,572 | 1,369 | 1,345 | 1,227 | 1,147 | 762 |
| mean tone (training sd) | -1.73 | -0.93 | -0.56 | -0.30 | -0.08 | +0.13 | +0.34 | +0.58 | +0.91 | +1.68 |
| mean CAR[0,+1] | -0.56% | -0.23% | -0.21% | -0.21% | +0.14% | -0.14% | +0.11% | -0.06% | +0.12% | +0.34% |
| mean residual of (a) | -0.61% | -0.41% | -0.37% | -0.33% | +0.01% | -0.25% | -0.11% | -0.30% | -0.06% | +0.10% |
| standard error | 0.18 | 0.15 | 0.15 | 0.14 | 0.15 | 0.16 | 0.17 | 0.17 | 0.19 | 0.23 |

From the least to the most positive tenth of releases the mean residual rises from -0.61% to +0.10%, unevenly in
between. Fewer test releases fall in the top decile than in the bottom one: releases have become less positive.

| | 2004 | 2005 | 2006 | 2007 | 2008 | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| releases | 449 | 1,662 | 1,679 | 1,723 | 1,771 | 1,799 | 1,830 | 1,818 | 1,835 | 1,831 | 1,850 |
| mean net tone | +0.18 | +0.23 | +0.16 | +0.12 | -0.03 | -0.35 | +0.00 | +0.08 | +0.02 | +0.04 | +0.07 |
| standard deviation | 1.02 | 0.96 | 0.91 | 0.88 | 0.97 | 0.93 | 0.95 | 0.88 | 0.85 | 0.83 | 0.82 |
| share net positive | 59% | 61% | 60% | 57% | 50% | 35% | 51% | 53% | 51% | 52% | 53% |
| median words | 1,890 | 1,911 | 2,087 | 2,135 | 2,169 | 2,193 | 2,219 | 2,316 | 2,318 | 2,284 | 2,307 |

| | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| releases | 1,859 | 1,875 | 1,891 | 1,903 | 1,913 | 1,923 | 1,940 | 1,927 | 1,951 | 1,955 | 1,958 |
| mean net tone | -0.02 | -0.04 | +0.03 | +0.11 | +0.03 | -0.20 | -0.03 | -0.05 | -0.09 | -0.08 | -0.07 |
| standard deviation | 0.80 | 0.77 | 0.77 | 0.74 | 0.72 | 0.76 | 0.75 | 0.75 | 0.76 | 0.75 | 0.76 |
| share net positive | 47% | 46% | 50% | 57% | 51% | 39% | 47% | 45% | 44% | 45% | 46% |
| median words | 2,390 | 2,589 | 2,605 | 2,851 | 2,771 | 2,871 | 2,927 | 2,912 | 2,852 | 2,814 | 2,858 |

Tone dips in downturns (2009: mean -0.35, 35% of releases net positive; 2020: -0.20 and 39%) and has run lower since
2019 than before 2008. Releases grew longer (median words after cleaning) and more uniform in tone.

**What it means.** The words of an earnings release carry information that its numbers and guidance do not, and
prices use it: a release one standard deviation more positive goes with about 17 bp more CAR[0,+1] given the surprises
and guidance, the same in the fitting years, over all years and in the test years alone. That is about the size of a
revenue surprise's effect and a fifth of an EPS beat's (section 5). Out of sample the improvement is small (R^2 from
6.56% to 6.66%) and visible only at this scale: the semiconductor study's estimates (+23 bp fitted, +36 bp over all
years) pointed the same way with intervals more than six times as wide. Tone measured against the company's own
earlier releases helps too (HT3), which the addendum did not expect. A release delivers the numbers and the words at
the same moment, so this describes how prices read a release, not a signal available before it; no trading claim
follows.

## 13. Deviations, failures and what is not done

* **Data fixes after pre-registration** (no effect on 2004-2025): the 2026 extension needed CRSP membership and the
  CRSP-I/B/E/S link carried forward past 2025-12-31 (both end there); the 2004-2025 panel is byte-for-byte the same
  sample (44,005 events).
* **B4 run length**: see section 8.
* **Run after the main sections** (both exploratory, as pre-registered): the driver-vs-consensus comparison (section D;
  default prior instead of the Compustat prior to avoid look-ahead) and the press-release tone study (section 5). The
  tone study includes semiconductor announcements whether or not the company was in the S&P 500 at the time (the
  cached releases set the sample), and matches companies through their current Compustat CIK.
* **Section I (guidance revisions)**: the code was written after the addendum (`286ea64`). A pipeline smoke test
  (prediction years 2016, 2019 and 2026 only; HMC with 2 chains x 100 draws) printed scores for the 2019 test year
  before the full run: on that year alone HG1 held and HG2 did not (G4 0.9758 vs G3 0.9775). Nothing was changed
  between the smoke test and the full run. The full run started from the working tree and its code was committed as
  `eebe329` while it ran; the only source edit in between was a docstring. The results file records the later head
  `68cba33`, which changed only package metadata. The proportional-odds check (`scripts/guidance_exploratory.py`) was
  written after the results and is exploratory.
* **Section J (pricing of revisions)**: the code was committed (`b97d362`) after the addendum (`e832388`) and before
  the single run. Before committing, the code path was checked on placebo returns (every CAR replaced by random
  noise), which shows no result. Added after the run, not pre-registered: week- and company-clustered standard errors
  for b_e (p 0.043 and 0.014) as a check on the bootstrap, and the median of the analysts' implied revision next to its
  pre-registered mean. The mean is meaningless here: three of 4,308 test-period updates imply a revision of more than
  50% of the share price (the largest 958 times the price), where guidance and consensus are on different bases.
* **Section J on 2005-2014 (addendum 3)**: the addendum (`810dda6`) was committed before any G4 or G5 forecast existed
  for those years, and the code (`2197c88`) after it and before any run. The forecast step, which involves no returns,
  ran first; its check found the recomputed 2015-2026 G2, G3 and G5 forecasts identical to section 9's (largest
  difference 0). The test code was then dry-run on placebo returns (every CAR replaced by noise, outputs discarded) and
  run once on real returns. That run reproduced section J's 2015-2025 estimates, winsorisation bounds and quintile
  cutoffs exactly. Noticed after the run, not pre-registered: the gap between b_e and b_u (1 - k) is algebraically the
  slope of CAR on E[d] alone (it matched to six decimals). This is a property of least squares, not an extra test. The
  G4 forecasts for 2009 rest on a fit with R-hat 1.046 and bulk ESS 71 at section 9's run length (2 chains x 400
  draws; every other year R-hat <= 1.017, ESS >= 212); G4 enters only as a robustness check.
* **Section K (management tone, addendum 4)**: the addendum (`3b58663`) was written after the exploratory study
  (section 5) and after seeing filing metadata only (item 2.02 filing counts, filing-to-announcement gaps and match
  rates, all in the addendum). The code (`0ba0257`) followed it and preceded the download. Three fixes were committed
  before the real run, each found by a placebo run with noise returns or by the word-count data check, none involving
  a real return: an empty comparison could have counted as support, and robustness check 7 did not find the
  exploratory release cache from a git worktree (`c4575b9`); 8-Ks filed jointly by two registrants (111 accessions,
  e.g. Southern Company with Southern Company Gas) are listed under both CIKs, and re-attaching the item list after
  the match repeated 101 of the 39,734 matches (`c8e8a54`, which also reports HT2's interval in R^2 units; the match
  itself and the download were unaffected); and fits now stop if a feature is constant in the fitting rows but not in
  the scored ones, which a placebo with an early split produced for gross-margin data, absent before 2006-07
  (`d96af28`). The placebo runs on the partial download computed tone, against noise, before the data check on the full
  download; nothing in the extraction changed after them. The real run (`d96af28`) ran once. Not as planned: the
  download ran as a background task of the working session rather than a detached process (3 hours 21 minutes at 3.3
  requests a second; nothing failed, so the retry passes the addendum allowed were not needed). Companies are matched
  through their current Compustat CIK, as the addendum states: WRDS's historical CIK link could not be reached (one
  connection attempt timed out and was not retried), so the CIK changes stay unrepaired.
* **Known biases**: current (not point-in-time) GICS sectors in B4's sector effects; I/B/E/S announcement times;
  monthly rather than final consensus. Costs ignore the index hedge.
* **What would change the conclusions**: a forecast that uses information *not* already public at the origin
  (channel checks, alternative data) - the decision test shows that public-information beat forecasts are priced.
