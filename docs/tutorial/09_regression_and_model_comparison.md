# 9. Bayesian regression and model comparison

## Linear regression with a conjugate prior

Model $y = X\beta + \varepsilon$, $\varepsilon \sim N(0, \sigma^2 I)$; prior $\beta \mid \sigma^2 \sim N(m_0, \sigma^2V_0)$,
$\sigma^2 \sim \mathrm{IG}(a_0, b_0)$. The exponent of likelihood x prior is $-\frac{1}{2\sigma^2}Q(\beta)$ with

$$Q = (y - X\beta)^\top(y-X\beta) + (\beta - m_0)^\top V_0^{-1}(\beta - m_0) = (\beta - m_n)^\top V_n^{-1}(\beta - m_n) + y^\top y + m_0^\top V_0^{-1}m_0 - m_n^\top V_n^{-1}m_n,$$

$$V_n = (V_0^{-1} + X^\top X)^{-1},\qquad m_n = V_n(V_0^{-1}m_0 + X^\top y).$$

Matching the remaining $\sigma^2$ terms: $a_n = a_0 + n/2$, $b_n = b_0 + \tfrac12(y^\top y + m_0^\top V_0^{-1}m_0 - m_n^\top V_n^{-1}m_n)$.

* The posterior mean is **ridge regression** with penalty $V_0^{-1}$; as $V_0 \to \infty$ it is least squares
  (tested to $10^{-6}$ against `numpy.linalg.lstsq`).
* The predictive for a new row is $t_{2a_n}\big(x_*^\top m_n, \frac{b_n}{a_n}(1 + x_*^\top V_nx_*)\big)$: wider for
  rows unlike the training data (tested against simulation from the posterior).
* Evidence: $\log p(y) = -\frac n2\log 2\pi + \frac12\log\frac{|V_n|}{|V_0|} + a_0\log b_0 - a_n\log b_n + \log\frac{\Gamma(a_n)}{\Gamma(a_0)}$.

**Numerical stability.** Never invert $X^\top X$: the code Cholesky-factors the posterior precision and solves
triangular systems (`scipy.linalg.cho_solve`), which stays accurate with nearly collinear drivers.

**A trap found while building the driver models.** The conjugate prior scales the coefficient uncertainty with the
noise: $\mathrm{sd}(\beta_j) = \sigma\sqrt{V_{0,jj}}$. For a low-noise series (a capex-to-revenue ratio with
$\sigma = 0.01$) a "vague" $V_0 = 4$ becomes a coefficient prior of sd 0.02 - an accidental dogma about persistence.
`bec.forecast.drivers` therefore stores priors in absolute coefficient units and converts per company with that
company's own noise estimate, $V_0 = \Sigma_\beta/\hat s^2$.

## Logistic regression: Laplace and MCMC

No conjugate prior exists for $P(y=1) = \sigma(x^\top\beta)$. With prior $N(m, s^2)$ per coefficient:

* gradient $g = X^\top(y - \hat p) - (\beta - m)/s^2$, negative Hessian $H = X^\top WX + \mathrm{diag}(1/s^2)$, $W = \mathrm{diag}(\hat p(1-\hat p))$;
* Newton's method $\beta \leftarrow \beta + H^{-1}g$ (iteratively reweighted least squares) finds the mode; the
  **Laplace approximation** is $N(\hat\beta, H^{-1})$ and $\log p(y) \approx \log p(y\mid\hat\beta) + \log p(\hat\beta) + \frac d2\log 2\pi - \frac12\log|H|$;
* predictive probabilities average $\sigma(x^\top\beta)$ over the posterior, approximated by MacKay's probit trick
  $\sigma\big(\mu/\sqrt{1 + \pi v/8}\big)$ or by sampling.

The MAP equals scikit-learn's L2 logistic regression with $C = s^2$ (tested to $10^{-5}$), and the Laplace evidence
matches a brute-force 3-D grid integral to 0.05 nats. Exact posteriors come from HMC (chapter 6).

## Comparing models

**Bayes factors.** Posterior odds = prior odds x $p(y\mid M_1)/p(y\mid M_2)$. The evidence penalises flexibility
automatically: a model that could have explained many datasets spreads its prior predictive thin. Example (tested):
two groups with beat rates 0.80 and 0.45 - "one shared rate" vs "two rates" - the separate model gets posterior
probability above 0.95. Caveat: evidence is sensitive to vague priors on parameters the data barely use.

**Predictive accuracy.** The expected log predictive density for new data, estimated by leave-one-out:

* **WAIC**: $\sum_i \log\frac1S\sum_s p(y_i\mid\theta_s) - \sum_i\mathrm{var}_s\log p(y_i\mid\theta_s)$.
* **PSIS-LOO**: leaving out $y_i$ reweights posterior draws by $r_s \propto 1/p(y_i \mid \theta_s)$, but raw ratios can
  have infinite variance. Pareto smoothing fits a generalized Pareto to the largest $M = \lfloor 3\sqrt{S}\rfloor$
  ratios (Zhang & Stephens 2009 estimator, shape shrunk toward 0.5), replaces them by the fitted distribution's
  expected order statistics, and truncates at the largest raw ratio. The fitted shape $\hat k$ diagnoses each
  observation: above 0.7 the estimate is unreliable (figure: an outlier).

Checks: PSIS-LOO matches *exact* leave-one-out (refit by conjugacy n times) to 0.15 nats on 40 points; matches ArviZ
to $10^{-6}$; and prefers a Student-t over a normal model for $t_{2.5}$ data by more than two standard errors.

For forecasting, though, the honest test is time: fit on the past, score on the future. That is what the research
does (chapter 11); LOO is for checking a model within its training window.

![PSIS k-hat](../figures/10_psis_khat.png)
