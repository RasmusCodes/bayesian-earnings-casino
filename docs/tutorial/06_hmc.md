# 6. Hamiltonian Monte Carlo

## Intuition

Random-walk proposals ignore the shape of the posterior; in $d$ dimensions they need on the order of $d^2$ steps to
cross it. HMC uses the gradient. Picture the negative log posterior as a landscape and the parameters as a puck: give
it a random kick, let it slide for a while under frictionless physics, and take where it stops as the proposal. It
travels far, along the ridge rather than across it, and - in exact physics - lands somewhere with the same total
energy, so the proposal would always be accepted.

## Derivation

Augment $\theta \in \mathbb R^d$ with a momentum $p \sim N(0, M)$ and define the Hamiltonian

$$H(\theta, p) = U(\theta) + K(p),\qquad U = -\log \pi(\theta),\qquad K = \tfrac12 p^\top M^{-1}p .$$

The joint density $e^{-H} = \pi(\theta)\,N(p; 0, M)$ has the posterior as its $\theta$-marginal. Hamilton's equations

$$\dot\theta = \partial H/\partial p = M^{-1}p,\qquad \dot p = -\partial H/\partial\theta = \nabla\log\pi(\theta)$$

have three properties that make them a valid proposal mechanism: they **conserve** $H$
($\dot H = \nabla U\cdot\dot\theta + \nabla K\cdot \dot p = \nabla U\cdot M^{-1}p - M^{-1}p\cdot\nabla U = 0$), they **preserve
volume** in $(\theta, p)$ space (Liouville: the flow is divergence-free), and they are **time-reversible** (negate
the momentum and run back). Volume preservation means no Jacobian term in the acceptance ratio; reversibility gives
detailed balance.

**Leapfrog.** The equations cannot be solved exactly. The leapfrog (Störmer-Verlet) integrator

$$p \leftarrow p + \tfrac\varepsilon2\nabla\log\pi(\theta),\qquad \theta \leftarrow \theta + \varepsilon M^{-1}p,\qquad p \leftarrow p + \tfrac\varepsilon2\nabla\log\pi(\theta)$$

is a composition of shears, each with Jacobian determinant one, so it preserves volume *exactly* and is reversible
- but it conserves $H$ only approximately, with error $O(\varepsilon^2)$ over a fixed time. The Metropolis step
corrects the discretisation exactly: accept with $\min(1, e^{H(\theta_0,p_0) - H(\theta_L,p_L)})$.

**Stability.** On a Gaussian with smallest standard deviation $\sigma_{\min}$, leapfrog is a linear map whose
eigenvalues leave the unit circle when $\varepsilon > 2\sigma_{\min}$: the energy error then grows exponentially
(figure, right) and every proposal is rejected - a **divergence**. This is why badly scaled posteriors need a mass
matrix, and why funnels (where $\sigma_{\min}$ shrinks with $\tau$) defeat any fixed step size.

![Leapfrog](../figures/05_leapfrog_energy.png)

*Left: energy error after a fixed integration time falls with slope 2 in the step size. Right: just below the
stability limit (0.3) the error oscillates; just above (0.46) it explodes.*

## Tuning, as implemented in `bec.inference.hmc`

* **Step size by dual averaging** (Nesterov 2009; Hoffman & Gelman 2014, Alg. 5): push $\log\varepsilon$ so the
  running mean acceptance hits a target (0.8), with iterate averaging for the final value.
* **Diagonal mass matrix** = estimated posterior variances, re-estimated in Stan's doubling windows during warm-up
  (regularised as $\frac{n}{n+5}\hat\sigma^2 + 10^{-3}\frac{5}{n+5}$). With $M^{-1} = \mathrm{diag}(\hat\sigma^2)$ the
  scaled posterior is roughly isotropic: the test on a Gaussian with standard deviations from 0.01 to 100 recovers all
  five to 10% and the adapted inverse mass matches the variances to 35%.
* **Jittered path length**: the number of leapfrog steps is drawn around path length / $\varepsilon$, so the
  trajectory does not resonate with periodic orbits.
* **Divergences** are flagged when the energy error exceeds 1000; **E-BFMI** $= \sum(E_n - E_{n-1})^2/\sum(E_n - \bar E)^2$
  below about 0.3 means the momentum resampling cannot move the chain across energy levels.

The gradients in `bec.inference.models` are derived by hand (e.g. logistic regression:
$\nabla = X^\top(y - \sigma(X\beta)) - (\beta - m)/s^2$; non-centred hierarchical models include the chain rule through
$\theta = \mu + \tau\eta$ and the log-Jacobian of $\tau = e^u$). `test_gradients_match_finite_differences` checks each
to $10^{-5}$.

## Comparison with a production sampler

NumPyro's NUTS (`bec.inference.compare_libs`) chooses the path length itself by building a binary tree of leapfrog
steps until the trajectory starts to turn back (the No-U-Turn criterion) and samples a point along it with
multinomial weights. On the eight-schools model and on the beat-probability regression the posterior summaries agree
with this project's static-path HMC; the sampler comparison report gives R-hat, effective sample size per second and
divergences for both (results/samplers/sampler_comparison.json, shown in the terminal's MCMC lab).

![Gibbs versus HMC](../figures/04_gibbs_vs_hmc.png)

*Left: Gibbs zig-zags along a correlation-0.95 ridge. Right: twelve HMC trajectories cross it in one move each.*
