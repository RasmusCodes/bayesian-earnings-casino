# 2. Conjugate priors

## Intuition

A prior is *conjugate* to a likelihood when the posterior stays in the prior's family. Updating then becomes
arithmetic on a few numbers, and the posterior predictive and the evidence have closed forms. Conjugate models are
fast enough to run on thousands of companies every quarter and exact enough to serve as answer keys for the MCMC
samplers of later chapters.

## Beta-binomial (beat or miss)

Likelihood of $k$ beats in $n$ quarters: $p(k \mid \theta) = \binom{n}{k}\theta^k(1-\theta)^{n-k}$.
Prior: $\theta \sim \mathrm{Beta}(\alpha, \beta)$, density $\theta^{\alpha-1}(1-\theta)^{\beta-1}/B(\alpha,\beta)$.
Multiply:

$$p(\theta \mid k) \propto \theta^{k}(1-\theta)^{n-k}\cdot\theta^{\alpha-1}(1-\theta)^{\beta-1} = \theta^{\alpha+k-1}(1-\theta)^{\beta+n-k-1},$$

the kernel of $\mathrm{Beta}(\alpha+k, \beta+n-k)$. The posterior mean

$$E[\theta \mid k] = \frac{\alpha + k}{\alpha + \beta + n} = \underbrace{\frac{\alpha+\beta}{\alpha+\beta+n}}_{\text{prior weight}}\cdot\frac{\alpha}{\alpha+\beta} + \frac{n}{\alpha+\beta+n}\cdot\frac{k}{n}$$

is a weighted average of the prior mean and the frequency: the prior is worth $\alpha + \beta$ quarters.

**Evidence.** Integrating the numerator over $\theta$ gives the beta-binomial distribution:

$$p(k) = \binom{n}{k}\frac{B(\alpha+k,\ \beta+n-k)}{B(\alpha,\beta)} .$$

Without the binomial coefficient it is the probability of the *particular* sequence. The test
`test_beta_binomial_predictive_and_evidence` checks a beautiful identity: the probability of a sequence equals the
product of one-step-ahead predictive probabilities (the chain rule), $p(x_1..x_n) = \prod_t p(x_t \mid x_{<t})$.

## Normal with known noise (a measurement of revenue)

Prior $\mu \sim N(m_0, s_0^2)$, data $x_i \mid \mu \sim N(\mu, \sigma^2)$. The log posterior is a quadratic in $\mu$:

$$-\frac{(\mu - m_0)^2}{2s_0^2} - \sum_i\frac{(x_i-\mu)^2}{2\sigma^2} = -\frac{\mu^2}{2}\Big(\frac{1}{s_0^2} + \frac{n}{\sigma^2}\Big) + \mu\Big(\frac{m_0}{s_0^2} + \frac{\sum x_i}{\sigma^2}\Big) + \text{const}.$$

Completing the square: **precisions add** and the mean is precision-weighted,

$$\frac{1}{s_n^2} = \frac{1}{s_0^2} + \frac{n}{\sigma^2},\qquad m_n = s_n^2\Big(\frac{m_0}{s_0^2} + \frac{\sum_i x_i}{\sigma^2}\Big).$$

The terminal uses this to treat company guidance as a noisy measurement of next quarter's revenue (figure, left).
The evidence is a multivariate normal $x \sim N(m_0\mathbf 1, \sigma^2 I + s_0^2\mathbf{1}\mathbf{1}^\top)$; by the matrix
determinant lemma and Sherman-Morrison it reduces to the closed form in `NormalKnownVariance.log_marginal_likelihood`
(checked against `scipy.stats.multivariate_normal`).

## Normal-Inverse-Gamma (unknown mean *and* variance)

The variance of a company's surprises is unknown too. Prior $\mu \mid \sigma^2 \sim N(m, \sigma^2/\kappa)$,
$\sigma^2 \sim \mathrm{IG}(a, b)$. With $\bar x$ and $S = \sum (x_i - \bar x)^2$, the decomposition
$\sum(x_i - \mu)^2 = S + n(\bar x - \mu)^2$ and the same completing-the-square give

$$\kappa_n = \kappa + n,\quad m_n = \frac{\kappa m + n\bar x}{\kappa_n},\quad a_n = a + \frac n2,\quad b_n = b + \frac S2 + \frac{\kappa n(\bar x - m)^2}{2\kappa_n}.$$

Integrating out $\sigma^2$ turns normals into **Student-t** distributions: the mean is $t_{2a_n}(m_n, b_n/(a_n\kappa_n))$
and the next observation $t_{2a_n}(m_n, b_n(\kappa_n+1)/(a_n\kappa_n))$ - heavier-tailed than a normal because the
variance itself is uncertain. Evidence:
$\log p(x) = \log\Gamma(a_n) - \log\Gamma(a) + a\log b - a_n\log b_n + \tfrac12\log(\kappa/\kappa_n) - \tfrac n2\log 2\pi$.

`test_nig_posterior_vs_two_dimensional_grid` integrates the joint posterior on a 701 x 800 grid and recovers the
posterior mean, $E[\sigma^2]$ and the log evidence. `test_nig_equals_regression_with_intercept_only` checks that the
same numbers come out of the regression version (chapter 9) with a column of ones.

## Gamma-Poisson and Dirichlet-multinomial

Counts (e.g. guidance changes per year): $\lambda \sim \mathrm{Gamma}(a, b)$, $x_i \sim \mathrm{Poisson}(\lambda)$ gives
$\lambda \mid x \sim \mathrm{Gamma}(a + \sum x_i, b + n)$ and a negative-binomial predictive. Categories (guidance
raised / maintained / lowered): $\pi \sim \mathrm{Dir}(\alpha)$, counts $c$ give $\mathrm{Dir}(\alpha + c)$; the
evidence matches `scipy.stats.dirichlet_multinomial`.

## Numerical notes

* All evidences are computed on the log scale with `gammaln` / `betaln`; ratios of Gamma functions overflow
  for a few hundred observations otherwise.
* Fractional "counts" are allowed (the discounted beat records of chapter 11 are fractional); the formulas only
  ever see them through Gamma functions.

![Normal-normal and NIG posteriors](../figures/02_normal_nig.png)

*Left: a model prior for revenue, guidance as a measurement, and the precision-weighted posterior. Right: the joint
Normal-Inverse-Gamma posterior of a mean and a standard deviation after 12 observations (truth marked).*
