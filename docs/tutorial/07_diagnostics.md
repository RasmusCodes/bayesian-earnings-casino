# 7. MCMC diagnostics

## Effective sample size

MCMC draws are autocorrelated. For a stationary chain with variance $\sigma^2$ and autocorrelations $\rho_t$,

$$\mathrm{var}(\bar\theta) = \frac{\sigma^2}{n}\Big(1 + 2\sum_{t\ge1}\big(1 - \tfrac tn\big)\rho_t\Big) \approx \frac{\sigma^2}{n}\,\tau,\qquad \tau = 1 + 2\sum_{t \ge 1}\rho_t,$$

so the chain is worth $n_{\text{eff}} = n/\tau$ independent draws. For an AR(1) chain with coefficient $\rho$,
$\rho_t = \rho^t$ and $\tau = (1+\rho)/(1-\rho)$: at $\rho = 0.95$ only one draw in 39 counts
(test: estimated ESS within 20% of $n(1-\rho)/(1+\rho)$).

**Estimating $\sum\rho_t$** naively diverges (the sum of noisy tail autocorrelations has variance growing with the
cut-off). Geyer (1992) uses that for reversible chains the pair sums $\Gamma_k = \rho_{2k} + \rho_{2k+1}$ are positive,
decreasing and convex: sum pairs until the first negative one (*initial positive sequence*) and force monotonicity
(*initial monotone sequence*). Autocovariances are computed for all lags at once by FFT (zero-padded to avoid
circular wrap-around), $O(n\log n)$.

**Multiple chains.** With $M$ chains the autocorrelation at lag $t$ is estimated as
$\hat\rho_t = 1 - (W - \frac1M\sum_m \hat\gamma_{m,t})/\widehat{\mathrm{var}}^+$, which also penalises chains that disagree.

## R-hat

Gelman & Rubin compare between-chain and within-chain variance: $B = \frac{n}{M-1}\sum_m(\bar\theta_m - \bar\theta)^2$,
$W = \frac1M\sum_m s_m^2$, $\widehat{\mathrm{var}}^+ = \frac{n-1}{n}W + \frac1nB$, $\hat R = \sqrt{\widehat{\mathrm{var}}^+/W}$.
If the chains explored the same distribution, $\hat R \to 1$.

The modern version (Vehtari, Gelman, Simpson, Carpenter & Bürkner 2021) used here adds:

* **split chains** - each chain cut in half, so a trend inside one chain shows up as disagreement;
* **rank normalisation** - draws replaced by $\Phi^{-1}\big((r - 3/8)/(S + 1/4)\big)$ of their pooled ranks, so heavy
  tails cannot hide non-convergence;
* **folding** - the same on $|\theta - \text{median}|$, which detects chains that agree in location but not in scale.

Report the maximum of the bulk and tail versions; require $\hat R < 1.01$ and bulk and tail ESS above about 400.

## Monte Carlo standard error

$\mathrm{MCSE}(\bar\theta) = \mathrm{sd}/\sqrt{n_{\text{eff}}}$. Quote posterior means to the digits the MCSE supports.

## Check against ArviZ

`test_diagnostics_agree_with_arviz` computes rank-normalised split $\hat R$, bulk ESS and tail ESS with this
project's NumPy code and with ArviZ 1.x on the same AR(1)-plus-t-noise chains: they agree to $10^{-6}$ relative.

## What the diagnostics caught in this project

The pre-registered beat model B4 (logistic regression with *non-centred* sector intercepts) was fitted with short
runs - two chains of 400 draws, twelve times per target - and shows $\hat R$ up to 1.2 for the population mean and
spread of the sector intercepts. With thousands of events per sector the data identify each intercept
$\alpha_g = \mu + \tau\eta_g$ precisely, while $\mu$ and the $\eta_g$ trade off along a ridge, which slows mixing of
those coordinates (the mirror image of the funnel in chapter 8). Predictions depend only on $\alpha_g$ and were
unaffected: B4 equals the non-Bayesian logistic regression to four decimals. The sampler comparison then refits the
same model on the 2004-2014 window with four chains of 1,000 draws: max $\hat R$ 1.006, and a post-hoc centred fit
gives the same intercepts to 0.002 (max $\hat R$ 1.003). The diagnostic was flagging run length, not a broken model -
and it was right to flag it: short runs that *look* fine are how wrong posteriors get published.

![Diagnostics](../figures/06_diagnostics.png)

*Left: autocorrelation and ESS for AR(1) chains against theory. Middle: one chain stuck in the wrong place - R-hat
far above 1. Right: four mixed chains.*
