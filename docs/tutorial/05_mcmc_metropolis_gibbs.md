# 5. Markov chain Monte Carlo: Metropolis-Hastings and Gibbs

## Why MCMC

Conjugacy runs out quickly: a hierarchical Student-t model of surprises, a logistic regression of beats on
features, a reaction model with heavy-tailed returns - none has a closed-form posterior. MCMC constructs a Markov
chain whose stationary distribution is the posterior $\pi(\theta) \propto p(y\mid\theta)p(\theta)$ and averages
over its path. Only ratios of $\pi$ are ever needed, so the unknown normalising constant never matters.

## Metropolis-Hastings

From the current state $x$ propose $x' \sim q(x' \mid x)$ and accept with probability

$$\alpha(x, x') = \min\Big(1,\ \frac{\pi(x')\,q(x \mid x')}{\pi(x)\,q(x' \mid x)}\Big).$$

**Why it works - detailed balance.** The transition density for $x' \neq x$ is $T(x \to x') = q(x' \mid x)\alpha(x,x')$.
Suppose $\pi(x')q(x\mid x') \le \pi(x)q(x'\mid x)$. Then $\alpha(x, x') = \frac{\pi(x')q(x\mid x')}{\pi(x)q(x'\mid x)}$ and
$\alpha(x', x) = 1$, so

$$\pi(x)T(x\to x') = \pi(x')q(x\mid x') = \pi(x')q(x \mid x')\alpha(x', x) = \pi(x')T(x' \to x).$$

Integrating both sides over $x$ shows $\pi$ is stationary: $\int \pi(x)T(x\to x')dx = \pi(x')$. With a symmetric
random-walk proposal the $q$ terms cancel (Metropolis 1953). The independence sampler in `mh.py` keeps them, to show
what the Hastings correction is for.

**Tuning.** Too small a step: nearly every move accepted, but the chain crawls and successive draws are almost
identical. Too large: proposals land in low-density regions and are rejected. For Gaussian-like targets the optimum
scales the target covariance by $2.38^2/d$ and accepts about 23% of moves (44% in one dimension; Roberts, Gelman &
Gilks 1997). `random_walk_metropolis` adapts the scale (Robbins-Monro on $\log$ scale) and the proposal covariance
(running estimate, Haario et al. 2001) during warm-up only, then freezes them so the kept draws come from a genuine
Markov chain.

![Step size trade-off](../figures/03_mh_tuning.png)

*Random-walk Metropolis on a correlated Gaussian with steps 0.05, 0.5 and 3: acceptance falls as the step grows; the
effective sample size (chapter 7) is best in between.*

## Gibbs sampling

If every full conditional $p(\theta_k \mid \theta_{-k}, y)$ is a standard distribution, draw each block from it in turn.
Each update is a Metropolis-Hastings step with $q = $ the conditional, for which

$$\alpha = \frac{\pi(\theta_k', \theta_{-k})\,p(\theta_k \mid \theta_{-k})}{\pi(\theta_k, \theta_{-k})\,p(\theta_k' \mid \theta_{-k})} = \frac{p(\theta_k' \mid \theta_{-k})p(\theta_{-k})\,p(\theta_k\mid\theta_{-k})}{p(\theta_k\mid\theta_{-k})p(\theta_{-k})\,p(\theta_k'\mid\theta_{-k})} = 1 .$$

Always accepted - but one coordinate at a time, so on a narrow diagonal ridge it zig-zags (figure in chapter 6).

**Three Gibbs samplers in the project** (`bec.inference.gibbs`), with conditionals derived from the joint by
keeping only the terms that involve the block being updated:

1. *Semi-conjugate normal* ($\mu \sim N(m_0, s_0^2)$ and $\sigma^2 \sim \mathrm{IG}(a_0,b_0)$ independent - no closed form
   jointly): $\mu \mid \sigma^2 \sim N$ with precision $1/s_0^2 + n/\sigma^2$; $\sigma^2 \mid \mu \sim \mathrm{IG}(a_0 + n/2,\ b_0 + \tfrac12\sum(x_i-\mu)^2)$.
2. *Hierarchical normal* (chapter 8): $\theta_j$, $\mu$ and $\tau^2$ in turn. With a uniform prior on $\tau$ the
   density of $\tau^2$ is $\propto(\tau^2)^{-1/2}$, so $\tau^2 \mid \theta, \mu \sim \mathrm{IG}\big(\tfrac{J-1}{2}, \tfrac12\sum(\theta_j-\mu)^2\big)$.
3. *Student-t regression* for announcement returns, via the **scale-mixture trick**: $\varepsilon_i \sim t_\nu(0,\sigma^2)$
   is the same as $\varepsilon_i \mid \lambda_i \sim N(0, \sigma^2/\lambda_i)$ with $\lambda_i \sim \mathrm{Gamma}(\nu/2, \nu/2)$.
   Given the $\lambda_i$ the model is a weighted normal regression (conjugate), and
   $\lambda_i \mid \cdot \sim \mathrm{Gamma}\big(\tfrac{\nu+1}{2}, \tfrac{\nu + r_i^2/\sigma^2}{2}\big)$ - outliers get small weights.
   The degrees of freedom are sampled on a grid ("griddy Gibbs").

**Metropolis within Gibbs.** When one block has no standard conditional, give that block a Metropolis step and keep
Gibbs for the rest. `gibbs_hierarchical_t` does this for company log-scales, whose conditional
$-\frac{(u-m)^2}{2\omega^2} - n_i u - \frac{Q_i}{2}e^{-2u}$ is log-concave but not a named distribution. All groups are
updated in one vectorised step with proposal sd $1.7/\sqrt{2n_i + 1/\omega^2}$ (the inverse root curvature at the
mode), giving about 55% acceptance.

## Checks

`tests/test_mcmc.py`: Metropolis on a correlated Gaussian recovers mean and covariance; the semi-conjugate Gibbs
sampler matches a 2-D grid posterior; the t-regression recovers coefficients and $\nu \approx 3$ under $t_3$ noise;
Gibbs on eight schools matches the exact grid posterior of chapter 8. The hierarchical t sampler recovers
$\mu_0, \tau, m, \omega, \nu$ on simulated panels (chapter 11).

## Assumptions and limits

MCMC is asymptotically exact but every finite run is an approximation. Starting points far in the tails, slow
mixing along ridges and multimodality all produce confident-looking wrong answers; chapter 7 is the defence.
