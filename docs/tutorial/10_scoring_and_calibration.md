# 10. Scoring rules and calibration

## Proper scoring rules

A forecaster states $p$; the event happens ($y = 1$) or not. A scoring rule $S(p, y)$ is **proper** if, when your true
belief is $q$, your expected score $qS(p,1) + (1-q)S(p,0)$ is optimised at $p = q$ - honesty pays.

* **Log loss** $-[y\log p + (1-y)\log(1-p)]$: expected value $-q\log p - (1-q)\log(1-p)$, minimised at $p = q$
  (derivative $-q/p + (1-q)/(1-p) = 0$). Strictly proper; unbounded for confident mistakes.
* **Brier score** $(p - y)^2$: expected value $q(1-p)^2 + (1-q)p^2$, minimised at $p = q$. Bounded.

**Murphy decomposition.** Group forecasts into bins $k$ with mean forecast $\bar p_k$, observed frequency $\bar o_k$,
share $w_k$ and overall rate $\bar o$:

$$\mathrm{BS} = \underbrace{\sum_k w_k(\bar p_k - \bar o_k)^2}_{\text{reliability (calibration error)}} - \underbrace{\sum_k w_k(\bar o_k - \bar o)^2}_{\text{resolution (discrimination)}} + \underbrace{\bar o(1-\bar o)}_{\text{uncertainty}} .$$

(Exact when forecasts are constant within bins; the test checks it to $2\times10^{-3}$ with ten bins.) A constant
forecast at the base rate has zero reliability error and zero resolution - calibrated but useless.

## Calibration

* **Reliability diagram**: observed frequency against forecast, by equal-count bins, with Wilson intervals.
* **Expected calibration error**: $\sum_k w_k|\bar p_k - \bar o_k|$.
* **Calibration slope and intercept**: logistic regression of $y$ on $\mathrm{logit}(p)$. Slope 1, intercept 0 for a
  calibrated forecaster; slope above 1 means forecasts too timid (should be more extreme), below 1 too extreme.
  (Test: shrinking forecasts halfway to 0.5 gives slope above 1.5.)

## Continuous forecasts: CRPS and PIT

For a predictive CDF $F$ and outcome $y$,

$$\mathrm{CRPS}(F, y) = \int_{-\infty}^{\infty}\big(F(x) - \mathbf 1\{x \ge y\}\big)^2dx = E|X - y| - \tfrac12E|X - X'|,$$

with $X, X'$ independent draws from $F$ (the second form follows by writing both squared terms as probabilities and
integrating). It is in the units of $y$, rewards sharpness and calibration together, and reduces to the absolute error
for a point forecast. Closed forms: for $N(\mu,\sigma^2)$, $\sigma[z(2\Phi(z)-1) + 2\phi(z) - 1/\sqrt\pi]$ with $z = (y-\mu)/\sigma$;
for a Student-t (Jordan, Krüger & Lerch 2019)
$\sigma\big[z(2F_\nu(z)-1) + 2f_\nu(z)\frac{\nu+z^2}{\nu-1} - \frac{2\sqrt\nu}{\nu-1}\frac{B(1/2,\nu-1/2)}{B(1/2,\nu/2)^2}\big]$.
From samples, sort the draws and use $E|X-X'| = \frac{2}{m^2}\sum_i(2i - m - 1)x_{(i)}$ (O(m log m)). The test checks both
closed forms against 200,000-400,000 draws to 1-2%.

**Probability integral transform.** If $y \sim F$ then $u = F(y)$ is uniform. A histogram of PIT values that is U-shaped
means intervals too narrow; hump-shaped, too wide; sloped, biased. The research reports the Kolmogorov-Smirnov
distance from uniform and 80%/95% interval coverage.

## Comparing forecasters honestly

Per-event score differences are averaged and their uncertainty estimated by a **block bootstrap** over calendar weeks
(announcements in the same week share news, so they are not independent). Strategy returns use **Newey-West**
standard errors (autocorrelation-robust). Several pre-registered hypotheses in one family are adjusted by **Holm's**
step-down procedure.

![Calibration and CRPS](../figures/09_calibration_crps.png)

*Left: three forecasters with the same information - calibrated, too timid, too extreme - and their log loss and
calibration slope. Right: CRPS is the squared area between the forecast CDF and the outcome's step function.*
