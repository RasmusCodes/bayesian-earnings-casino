# 8. Hierarchical models

## Intuition

A company has 30 to 90 quarters of history. Judge it alone ("no pooling") and its beat rate is noisy; lump it with
everyone ("complete pooling") and real differences vanish. A hierarchical model gives each company its own parameter
but draws those parameters from a population distribution whose spread is estimated from all companies. The data
decide how much to pool: if companies genuinely differ, the spread is large and each keeps its own estimate; if they
don't, everyone shrinks to the mean.

## The normal-normal model, solved exactly

Eight schools (Rubin 1981; BDA3 5.5) is the canonical example and the test case here: estimated effects $y_j$ with
known standard errors $s_j$,

$$y_j \mid \theta_j \sim N(\theta_j, s_j^2),\qquad \theta_j \sim N(\mu, \tau^2).$$

**Step 1: integrate out $\theta_j$.** Sum of independent normals: $y_j \mid \mu, \tau \sim N(\mu, s_j^2 + \tau^2)$.

**Step 2: integrate out $\mu$** (flat prior). As a function of $\mu$, $\prod_j N(y_j \mid \mu, s_j^2+\tau^2)$ is a
Gaussian bump with precision $V_\mu^{-1} = \sum_j (s_j^2+\tau^2)^{-1}$ and centre $\hat\mu = V_\mu\sum_j y_j/(s_j^2+\tau^2)$.
The integral of a Gaussian bump is its peak height times $\sqrt{2\pi V_\mu}$, so

$$p(\tau \mid y) \propto p(\tau)\,V_\mu^{1/2}\prod_j N(y_j \mid \hat\mu,\ s_j^2 + \tau^2).$$

One dimension: evaluate on a grid and normalise. Then sample exactly by composition: $\tau$ from the grid,
$\mu \mid \tau, y \sim N(\hat\mu, V_\mu)$, and

$$\theta_j \mid \mu, \tau, y \sim N\Big(\frac{y_j/s_j^2 + \mu/\tau^2}{1/s_j^2 + 1/\tau^2},\ \frac{1}{1/s_j^2+1/\tau^2}\Big),$$

a precision-weighted compromise. The **shrinkage factor** $B_j = s_j^2/(s_j^2+\tau^2)$ is the weight on the
population mean: noisy groups shrink more.

`normal_grid_posterior` is the answer key: `test_hmc_and_gibbs_match_exact_eight_schools` requires this project's HMC and
Gibbs sampler to match its $\mu$, median $\tau$ and every $E[\theta_j \mid y]$.

**Empirical Bayes** maximises $p(y \mid \mu, \tau)$ instead of integrating. For eight schools the maximum is at
$\tau = 0$ (complete pooling; tested) even though the full posterior puts substantial mass on $\tau$ of 5-15:
plugging in a point estimate of the spread understates uncertainty when there are few groups. With hundreds of
companies the two agree (the research found identical log loss to four decimals).

## The beta-binomial hierarchy (beat rates)

$k_i \sim \mathrm{Bin}(n_i, p_i)$, $p_i \sim \mathrm{Beta}(\alpha, \beta)$. Integrating out $p_i$ gives
beta-binomial likelihoods, so the hyperparameter posterior is

$$p(\alpha, \beta \mid k) \propto p(\alpha,\beta)\prod_i\frac{B(\alpha + k_i,\ \beta + n_i - k_i)}{B(\alpha, \beta)} .$$

BDA's hyperprior $p(\alpha,\beta) \propto (\alpha+\beta)^{-5/2}$ is uniform on the population mean and on
$(\alpha+\beta)^{-1/2}$ (roughly the population sd). On the coordinates $u = \log(\alpha/\beta)$, $v = \log(\alpha + \beta)$
the Jacobian is $\alpha\beta$ and the posterior is smooth, so `beta_binomial_grid_posterior` evaluates it on a
200 x 200 grid. A company's predictive beat probability is
$E\big[(\alpha+k_i)/(\alpha+\beta+n_i)\mid\text{data}\big]$; a company with no record gets the population mean.

## Centred versus non-centred

The centred parameterisation samples $\theta_j$ directly. When $\tau$ is small the $\theta_j$ are squeezed together:
the posterior is a funnel whose neck is far narrower than its mouth, and no single HMC step size works for both
(divergences, figure right). The **non-centred** form $\theta_j = \mu + \tau\eta_j$, $\eta_j \sim N(0,1)$, makes the
$\eta_j$ a priori independent of $\tau$ and removes the funnel when the data per group are weak. When the data per
group are strong (sectors with thousands of announcements), the centred form is the efficient one - which parameterisation
is right depends on how informative each group's data are.

## In the research

Model B3 is this hierarchy for beat rates, with discounting of old quarters. It beat the pooled base rate (H1). But
its empirical-Bayes pooling strength (prior worth about 14 quarters) proved too strong out of sample: a weak fixed
prior (worth 2 quarters) and a company's own record with a short memory both did better. Company propensities drift,
and a stationary model estimates the spread of long-run averages, which is smaller than the spread of current
propensities. The model was right that companies differ; it underestimated how much, now.

![Hierarchical models](../figures/07_hierarchical.png)

*Left: exact $p(\tau\mid y)$ for eight schools. Middle: shrinkage of each school's estimate. Right: centred HMC (red)
cannot enter the funnel's neck and diverges; non-centred (blue) explores it.*
