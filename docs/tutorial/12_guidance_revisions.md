# 12. Three outcomes: Dirichlet-multinomial habits and the ordered logit

The project brief asks for a probabilistic model of **guidance revisions**. When a company updates its full-year
EPS guidance it does one of three things: **lower** it, **maintain** it, or **raise** it. This chapter builds the
two models used for that question (section I of the research, pre-registered in
`reports/PREREGISTRATION_ADDENDUM_GUIDANCE.md`):

* the **Dirichlet-multinomial**, the three-outcome version of the beta-binomial (chapters 2 and 8): every company
  has its own habit, shrunk toward the population's;
* the **ordered logit**: one score built from features, cut into three ordered outcomes, sampled by this project's HMC
  (chapter 6).

## Intuition

Some companies guide conservatively and then raise almost every quarter; others maintain until the last quarter;
a few cut repeatedly. A company's own record is the obvious forecast, but a record of four updates is noisy. The
hierarchical answer is the same as for beat rates: treat each company's probabilities as a draw from a population
distribution, learn that distribution from all companies, and let each company's record pull its own forecast away
from the population mix in proportion to how much evidence it has.

The ordered logit asks a different question: given what is known three days before the announcement (the habit,
how often the company beats, how analysts have been revising), how far along the scale lower < maintain < raise
should it be expected to land?

## The Dirichlet-multinomial

**Model.** Company $i$ has probabilities $\theta_i = (\theta_{i1}, \theta_{i2}, \theta_{i3})$ on the simplex with
$\theta_i \sim \mathrm{Dir}(\alpha)$, density $\frac{\Gamma(A)}{\prod_k\Gamma(\alpha_k)}\prod_k \theta_k^{\alpha_k - 1}$,
$A = \sum_k \alpha_k$. Its updates are independent draws, so a sequence with counts $c_i$ ($n_i = \sum_k c_{ik}$) has
probability $\prod_k \theta_{ik}^{c_{ik}}$.

**Posterior.** Multiply prior by likelihood: $\prod_k \theta_k^{\alpha_k + c_k - 1}$, the kernel of
$\mathrm{Dir}(\alpha + c)$. Conjugacy again: the prior acts like $\alpha_k$ earlier updates of type $k$.

**Predictive.** The next update is of type $k$ with probability
$E[\theta_k \mid c] = \dfrac{\alpha_k + c_k}{A + n}$.
With no record it is the population mix $\alpha/A$; with a long record it tends to the company's own shares
$c/n$. The weight on the company's record is exactly $n/(n + A)$, so $A$, the **concentration**, is "how many
updates the population prior is worth".

**Evidence (marginal likelihood).** Integrate $\theta$ out using the Dirichlet normalising constant:

$$p(c \mid \alpha) = \int \prod_k \theta_k^{c_k}\,\mathrm{Dir}(\theta \mid \alpha)\,d\theta
= \frac{\Gamma(A)}{\Gamma(A + n)}\prod_k \frac{\Gamma(\alpha_k + c_k)}{\Gamma(\alpha_k)} .$$

This is the probability of one *ordered* sequence. SciPy's `dirichlet_multinomial.logpmf` counts every ordering, so it
adds $\log n! - \sum_k \log c_k!$, a constant that does not involve $\alpha$ (tested in
`tests/test_guidance.py::test_dirichlet_multinomial_evidence_matches_scipy`).

**Empirical Bayes.** Choose $\alpha$ to maximise the evidence of all companies' records,
$\sum_i \log p(c_i \mid \alpha)$. Optimising over $\log\alpha$ keeps $\alpha$ positive with no constraints. The
gradient, if you want it, is
$\partial/\partial\alpha_k = \sum_i[\psi(A) - \psi(A + n_i) + \psi(\alpha_k + c_{ik}) - \psi(\alpha_k)]$ with $\psi$ the
digamma function; the code lets L-BFGS-B difference it numerically from three starting concentrations (2, 8, 30)
because the problem has only three parameters. With $K = 2$ the model *is* the beta-binomial, and the fit reproduces
`beta_binomial_empirical_bayes` to four digits (tested).

**Discounting.** Habits drift, so older updates are down-weighted by $2^{-\Delta t/h}$. Counts become fractional;
nothing breaks, because they enter only through Gamma functions. The half-life $h \in \{\infty, 3\text{ years}\}$ is
chosen on the validation years.

**Point in time.** At each calendar-year start the population $\alpha$ is refitted from updates announced before it
(companies with at least three); a company's own counts include only updates announced before the forecast origin.
`research/guidance_models.py::pit_counts` does this with one cumulative sum per company: with times $t$ measured in
years from 2000, $\sum_{i: t_i < \text{origin}} y_i e^{-\lambda(t - t_i)} = e^{-\lambda t}\sum_{i: t_i < \text{origin}} y_i e^{\lambda t_i}$,
so a `searchsorted` on the announcement dates finds every company's record in one pass (tested against brute force
and against the beat models' counter).

## The ordered logit

**Latent-variable derivation.** Imagine a continuous "guidance pressure" $y^* = x^\top\beta + \varepsilon$ with a
standard logistic $\varepsilon$, and cutpoints $c_1 < c_2$: the company lowers if $y^* \le c_1$, raises if
$y^* > c_2$, and maintains in between. Then

$$P(y \le k \mid x) = P(\varepsilon \le c_k - x^\top\beta) = \sigma(c_k - x^\top\beta), \qquad \sigma(a) = \frac{1}{1 + e^{-a}},$$

so $P(\text{lower}) = \sigma(a_1)$, $P(\text{maintain}) = \sigma(a_2) - \sigma(a_1)$ and $P(\text{raise}) = 1 - \sigma(a_2)$
with $a_k = c_k - \eta$, $\eta = x^\top\beta$. There is no intercept: the cutpoints absorb it. One coefficient vector
serves both cutpoints (the *proportional-odds* assumption), which is what makes the model ordered.

**Unconstrained parameters.** HMC needs $\mathbb{R}^d$, so the code samples $(\beta, c_1, u)$ with
$c_2 = c_1 + e^u$. The priors are placed directly on these coordinates: $\beta_j \sim N(0, 1)$ (features are
standardised), $c_1 \sim N(0, 2.5^2)$, $u \sim N(0, 1)$, so the gap $c_2 - c_1$ is log-normal and no Jacobian term is
needed.

**A numerically stable likelihood.** The middle outcome is the dangerous one. When both $a_1$ and $a_2$ are large,
$\sigma(a_1)$ and $\sigma(a_2)$ both round to 1, $F_2 - F_1$ becomes 0 and $\log 0 = -\infty$. Rewrite the difference
with $\Delta = a_2 - a_1 = e^u$:

$$\sigma(a_2) - \sigma(a_1) = \frac{e^{a_2} - e^{a_1}}{(1 + e^{a_1})(1 + e^{a_2})} = \sigma(a_1)\,(1 - \sigma(a_2))\,(e^{\Delta} - 1),$$

so $\log P(\text{maintain}) = -\operatorname{softplus}(-a_1) - \operatorname{softplus}(a_2) + \log\operatorname{expm1}(\Delta)$,
with $\operatorname{softplus}(x) = \log(1 + e^x)$ evaluated by `np.logaddexp(0, x)`. No probability is ever subtracted.
The last term is evaluated as $\Delta + \log(1 - e^{-\Delta})$, which does not overflow for large $\Delta$. The test
`test_ordered_logit_gradient_probabilities_and_stability` puts a "maintain" at $\eta = -40$ ($a_1 = 40$,
$a_2 = 40.1$): the exact log probability is about $-42.35$, the naive $\log(F_2 - F_1)$ is $\log 0$ (clipped at
$10^{-300}$, about $-691$), and the stable form matches the exact value to $10^{-9}$.

**Gradients.** Using $\frac{d}{da}\operatorname{softplus}(a) = \sigma(a)$, with $F_k = \sigma(a_k)$:

| outcome | $\log$-likelihood | $\partial\ell/\partial\eta$ |
|---|---|---|
| lower | $-\operatorname{softplus}(-a_1)$ | $-(1 - F_1)$ |
| maintain | $-\operatorname{softplus}(-a_1) - \operatorname{softplus}(a_2) + \log\operatorname{expm1}(\Delta)$ | $F_1 + F_2 - 1$ |
| raise | $-\operatorname{softplus}(a_2)$ | $F_2$ |

Then $\partial\ell/\partial\beta = X^\top(\partial\ell/\partial\eta)$. Raising $c_1$ moves both cutpoints, which is the
same as lowering every $\eta$, so $\partial\ell/\partial c_1 = -\sum_i \partial\ell_i/\partial\eta_i$. Only $a_2$ and
$\Delta$ depend on $u$:
$\partial\ell/\partial u = \Delta\,[\sum_{\text{maintain}} (1/(1 - e^{-\Delta}) - F_2) - \sum_{\text{raise}} F_2]$.
Add the log-prior gradients ($-\beta$, $-c_1/2.5^2$, $-u$). Finite differences agree to $2\times10^{-7}$
(`check_gradient`).

**Posterior predictive.** Class probabilities are averaged over posterior draws,
$\hat P(y = k \mid x) = \frac1S\sum_s P(y = k \mid x, \beta^{(s)}, c^{(s)})$, which carries parameter uncertainty into
the forecast. With 8,000-16,000 training updates the posterior is tight, so this differs little from plugging in the
posterior mean.

## Implementation and library checks

| Piece | Code | Check |
|---|---|---|
| Evidence, EB | `inference/hierarchical.py::dirichlet_multinomial_log_marginal`, `dirichlet_multinomial_empirical_bayes` | `scipy.stats.dirichlet_multinomial`; K = 2 equals the beta-binomial EB; recovers a known $\alpha$ from 3,000 synthetic companies |
| Ordered logit | `inference/models.py::ordered_logit` | finite differences; maximum-likelihood recovery of known $(\beta, c_1, c_2)$; NumPyro NUTS with `OrderedLogistic` on the same model (`compare_libs.nuts_ordered_logit`, `test_ordered_logit_matches_numpyro`) |
| Point-in-time counts | `research/guidance_models.py::pit_counts` | brute force; equals `beat_models.company_counts` in the two-outcome case |
| Browser engine | `web/engine.js::dirichletPredictive`, `dirichletLogMarginal` | parity cases from `scripts/make_parity_cases.py` (including fractional counts) |

**Known-answer example.** 400 synthetic companies with $\theta_i \sim \mathrm{Dir}(3, 4, 1.5)$ and 3-30 updates each give an
empirical-Bayes estimate of about $(3.3, 4.4, 1.7)$, concentration 9.4 against a true 8.5. The concentration is the
hardest part to pin down because it is learned only from how much companies *differ*. 3,000 synthetic ordered-logit
observations with $\beta = (0.8, -0.5, 0)$, $c = (-0.7, 0.9)$ give HMC posterior means $(0.81, -0.51, 0.00)$ and
$(-0.68, 0.90)$ (posterior sd about 0.04) with no divergences, matching the maximum a posteriori fit to 0.005.

The figure uses a larger population: 12,000 synthetic companies with habits drawn from $\mathrm{Dir}(1.5, 3.5, 3.0)$
(lower, maintain, raise) and 0-15 earlier updates each, from which empirical Bayes recovers $(1.6, 3.7, 3.1)$. Left:
under a flat Dirichlet(1,1,1) prior a company's raise probability follows its few updates; the population prior pulls
it toward the population's 0.37. Middle: the hierarchy has the lowest expected log loss on the next update at every
record length. With no record it matches the pooled mix (1.04); the company-only forecast starts at $\log 3 = 1.099$
and still trails at fifteen updates. Right: computed naively as $\log(F_2 - F_1)$, the log-probability of "maintain"
breaks down once both logistic CDFs round to one (a linear score below about -36 with cutpoints 0 and 0.1), while the
softplus form in the table above stays exact.

![Dirichlet-multinomial shrinkage, the value of a record, and a stable ordered-logit likelihood](../figures/11_guidance.png)

## In the research (section I)

Test years 2019-2025, 4,443 updates by S&P 500 members (47% raised, 34% maintained, 19% lowered). Log loss, lower is
better; guessing one third each scores $\log 3 = 1.0986$:

| Model | log loss |
|---|---|
| G1 one market-wide mix | 1.0435 |
| G3 hierarchical Dirichlet-multinomial (this chapter) | 0.9941 |
| G4 ordered logit, sampled by this project's HMC (this chapter) | 0.9810 |
| G2 the company's own record, Dirichlet(1,1,1) prior | 0.9693 |
| G5 multinomial logistic regression, no ordering (scikit-learn) | **0.9578** |

* **Both pre-registered hypotheses held**: the hierarchy beat the market-wide mix (HG1) and the ordered logit beat the
  hierarchy (HG2).
* **The population prior was too strong.** The empirical-Bayes concentration was 16-32 in the test years, so with the
  weight $n/(n + A)$ a company with eight (discounted) earlier updates put only a fifth to a third of the weight on its
  own record. A flat Dirichlet(1,1,1) prior, worth three updates, did better: companies' habits differ more than a
  stationary population distribution allows, the same lesson as for beat rates (chapter 11).
* **The ordering cost about 0.023 in log loss** (G5 against G4). A company's habit and its beat record make raises
  likelier without making cuts rarer, while the analysts' balance of upward and downward revisions does push along the
  whole scale. Proportional odds is the right structure when one latent pressure drives the outcome; here at least
  two do.
* **The samplers agree.** On the 2019 training window this project's HMC and NumPyro's NUTS give the same posterior
  within 0.065 posterior standard deviations on every coefficient.

Full results, transitions and calibration: `reports/RESEARCH_REPORT.md`, section 9.

## Is the predictable part priced? (section J)

A forecast of the revision is only worth money if the market has not made the same forecast. The test splits each
realised direction $d \in \{-1, 0, +1\}$ into the part the model expected and the surprise,

$$d = E[d] + u, \qquad E[d] = P(\text{raise}) - P(\text{lower}),$$

and regresses the announcement return on both:

$$\mathrm{CAR} = a + b_e\,E[d] + b_u\,u + e .$$

Two benchmarks pin down the reading. A market that already holds the predictable part reacts only to the surprise:
$b_e = 0$. A market that ignored the forecast reacts to the realised direction whatever was expected:
$\mathrm{CAR} = a + b\,d = a + b\,E[d] + b\,u$, so $b_e = b_u$. The **share anticipated** $1 - b_e/b_u$ is 0 for the
naive market and 1 for a market that holds the predictable part.

**A timid forecast moves $b_e$ by itself.** The benchmark $b_e = 0$ assumes the forecast is calibrated. Write $k$ for
its calibration slope, the least-squares slope of $d$ on $E[d]$; $k > 1$ means realised directions spread out more than
the forecast says (a timid forecast). The normal equation for $E[d]$ in the regression above reads
$\mathrm{Cov}(\mathrm{CAR}, E[d]) = b_e \mathrm{Var}(E[d]) + b_u \mathrm{Cov}(u, E[d])$, and
$\mathrm{Cov}(u, E[d]) = \mathrm{Cov}(d, E[d]) - \mathrm{Var}(E[d]) = (k - 1)\,\mathrm{Var}(E[d])$, so in any sample

$$b_e = b_u\,(1 - k) + g, \qquad g = \frac{\mathrm{Cov}(\mathrm{CAR}, E[d])}{\mathrm{Var}(E[d])},$$

with $g$ the slope of the return on $E[d]$ alone. If the market prices what it knows,
$\mathrm{CAR} = a + b\,(d - E_m)$, and knows at least what the forecast knows, then $d - E_m$ is uncorrelated with
$E[d]$: $g = 0$ and $b_e = b_u (1 - k)$, so the share anticipated equals $k$, not 1. A timid forecast makes $b_e$
negative with nothing mispriced. Only $g$, the part of $b_e$ that calibration does not explain, says the market
anticipated more ($g < 0$) or less ($g > 0$) than it could know (`research/guidance_pricing.py::calibration_check`,
which bootstraps $k$ and $g$ from the same resampled weeks).

**Known-answer example.** `bec synthetic-demo` plants a market that prices what it knows ($b_u = 2$; revision habits
from a Dirichlet population, tilted by a public consensus signal) and runs the regression with three forecasts: the
true probabilities ($k$ 0.98, $b_e$ +0.06 $[-0.18, 0.28]$), G5 ($k$ 0.98, $b_e$ -0.06 $[-0.32, 0.20]$), and the truth
shrunk halfway to its average ($k$ 1.97, $b_e$ -1.84 $[-2.29, -1.30]$, against $b_u (1 - k) = -1.88$, so
$g = +0.04$). With `--market naive` the synthetic market treats every revision as news and $b_e$ comes out at
$b_u = 2$ for every forecast, with a positive $g$ (`tests/test_synthetic_guidance.py`).

The figure repeats the exercise on a larger panel (400 companies, 21,032 revisions) and slides the forecast from
overconfident to timid by mixing the true $E[d]$ with its average (weights 1.6 down to 0.4, so $k$ runs from 0.63 to
2.53). Left: where the market prices what it knows, $b_e$ follows $b_u (1 - k)$ the whole way, from +0.71 to -3.26;
where it treats revisions as news, $b_e$ stays near $b_u = 2.03$ (from +1.96 to +1.74). Middle: the calibration of the
true and the timid forecast. Right: $g$ alone, the slope of the return on the true $E[d]$: -0.06 in the first market,
+1.94 in the second.

![b_e against the calibration slope, calibration, and g in the two markets](../figures/14_timid_forecast.png)

**Inference without refitting on re-stacked rows.** Returns of announcements in the same week move together, so the
bootstrap resamples whole calendar weeks. Least squares needs only $X^\top X$ and $X^\top y$, and both are sums over
weeks: a resample that draws week $w$ $k_w$ times has $X^\top X = \sum_w k_w X_w^\top X_w$ and
$X^\top y = \sum_w k_w X_w^\top y_w$. Computing the per-week sums once turns each of the 2,000 refits into a 3 x 3
solve (`research/guidance_pricing.py::bootstrap_ols`, tested against a regression on the re-stacked rows).

**What the data said** (CAR[0,+1] in percentage points). Over every out-of-sample year with returns, 2005-2025
(14,978 updates; the pooled estimate was pre-registered as the headline): $b_u = +1.80$ $[1.67, 1.94]$ and
$b_e = -0.61$ $[-1.03, -0.19]$, a share anticipated of 1.34. G5 is a little timid, $k = 1.09$ $[1.03, 1.15]$, which
accounts for $b_u (1 - k) = -0.17$; the rest, $g = -0.44$ $[-0.86, -0.02]$, is marginal. Period by period $b_e$ was
-0.54 in 2005-2014 (interval $[-1.18, 0.03]$, so the pre-registered replication HJ3 was not supported, as expected),
-0.65 in 2015-2018 and -0.79 in 2019-2025 (interval $[-1.58, -0.003]$); the periods agree. Prices react to the
surprise and not to the forecastable part. Buying the likeliest raisers and shorting the likeliest cutters lost money
in both 2005-2014 and 2019-2025 (net Sharpe -0.59 and -0.70). Same lesson as for beats in chapter 11: public
information about the coming news is already in the price. Details: `reports/RESEARCH_REPORT.md`, section 10.

## Assumptions and limits

* **Exchangeable updates within a company**, apart from the discounting. A company that changed its guidance policy
  (a new CFO, a switch to annual-only guidance) breaks this; the half-life is the only protection.
* **One habit per company, whatever the macro weather.** 2020 (31% lowered) and 2021 (69% raised) show that the year
  matters as much as the company. Neither the Dirichlet models nor the population prior can see a recession coming; only
  the ordered logit's consensus-revision features can respond to it.
* **Proportional odds.** The same $\beta$ shifts both cutpoints. Model G5 (multinomial logistic regression, no ordering)
  is the check on whether that costs anything.
* **The definition of an update.** Fiscal-year EPS guidance in I/B/E/S, issued within a day of the announcement, compared
  with the previous guidance for the same fiscal year; a change of half a cent or less counts as maintained. Companies that
  stop guiding drop out of the sample, so the sample is "companies that kept guiding", not all companies.
