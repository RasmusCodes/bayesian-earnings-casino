# 1. Bayes' rule on earnings questions

## Intuition

Before Netflix reports, you hold a belief about its revenue: a *distribution*, not a number. The report (or
guidance, or a channel check) is evidence. Bayes' rule is the only consistent way to turn a prior belief plus
evidence into an updated belief. "Consistent" has a precise meaning: if you update on two pieces of evidence one
after the other, or both at once, you end up in the same place, and nobody can construct a set of bets that you
would accept and that loses money for you whatever happens (a Dutch book).

## Derivation

From the definition of conditional probability, $p(\theta, x) = p(x \mid \theta)\,p(\theta) = p(\theta \mid x)\,p(x)$.
Divide by $p(x)$:

$$p(\theta \mid x) = \frac{p(x \mid \theta)\,p(\theta)}{p(x)},\qquad p(x) = \int p(x \mid \theta)\,p(\theta)\,d\theta .$$

* $p(\theta)$, the **prior**: what you believed before (for a beat rate, perhaps "companies like this beat about
  70% of the time").
* $p(x \mid \theta)$, the **likelihood**: how probable the observed data are for each value of $\theta$. As a
  function of $\theta$ it is *not* a density - it need not integrate to one.
* $p(\theta \mid x)$, the **posterior**.
* $p(x)$, the **evidence** or marginal likelihood: the prior predictive probability of what you saw. It does not
  depend on $\theta$, so for the *shape* of the posterior one can write
  $p(\theta \mid x) \propto p(x \mid \theta)\,p(\theta)$; for *comparing models* it is everything (chapter 9).

**Sequential updating.** With two conditionally independent observations,
$p(\theta \mid x_1, x_2) \propto p(x_2 \mid \theta)\,p(x_1 \mid \theta)\,p(\theta) \propto p(x_2 \mid \theta)\,p(\theta \mid x_1)$:
yesterday's posterior is today's prior. The code's `history()` methods return this sequence of posteriors.

**Prediction integrates over what you don't know.** The probability of a beat next quarter is not "plug in the
best estimate of the beat rate"; it is

$$P(\text{beat} \mid x) = \int P(\text{beat} \mid \theta)\,p(\theta \mid x)\,d\theta ,$$

the *posterior predictive*. For a beat probability $\theta$ this is just the posterior mean; for anything
non-linear (a margin, a valuation) plugging in the mean is wrong by Jensen's inequality - a theme that returns in
the decision test (chapter 11).

**A worked earnings example.** A company has beaten consensus in 7 of its last 10 quarters. Prior: S&P 500
companies beat about 71% of the time, and company rates spread around that by about 12 percentage points
(chapter 8 estimates this; it corresponds to a Beta(9.9, 4.1) prior). The posterior is Beta(16.9, 7.1), so
$P(\text{next beat}) = 16.9/24 = 0.704$. With a flat Beta(1, 1) prior it would be $8/12 = 0.667$; with no prior at
all ("7 of 10") 0.70. Try it: `bec beta 9.9 4.1 --record 7/10`, or the *Prior to posterior* tab of the terminal.

## Implementation and checks

`bec.inference.conjugate` implements the closed forms; `tests/test_conjugate.py` checks every posterior against a
brute-force grid: evaluate $p(x \mid \theta)p(\theta)$ on 20,000 grid points, normalise with the trapezoidal rule,
and compare means and variances (agreement to $10^{-6}$).

## Assumptions and limits

* The likelihood is a modelling choice. "Beats are independent Bernoulli trials with a fixed rate" ignores that a
  company's beat propensity drifts - the research found exactly this (half-lives of one to three years work best).
* The prior matters when data are few and stops mattering as data accumulate (figure below, right panel). With
  hundreds of companies the *population* prior is itself learned from data (chapter 8).

![Sequential updating of a beat rate](../figures/01_beta_updating.png)

*Left: the posterior after 0, 4, 12 and 24 simulated quarters (true rate 0.8). Right: posterior mean and 90%
credible interval versus the raw frequency - the prior pulls early estimates toward 0.71 and fades as data arrive.*
