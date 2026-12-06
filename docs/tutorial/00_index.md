# The mathematics behind the Bayesian Earnings Casino

A course in Bayesian inference, Monte Carlo and MCMC, taught on one practical question: *what is the probability
that a company beats expectations this quarter, and what is that worth?* Every chapter follows the same pattern:

1. **Intuition** - what the method is for and why it works.
2. **Derivation** - the equations, step by step, with nothing skipped that you need to reproduce them.
3. **Implementation** - where the from-scratch NumPy/SciPy code lives (`src/bec/...`).
4. **Check against a production library** - which test compares it with SciPy, scikit-learn, ArviZ or NumPyro.
5. **Assumptions, limits, numerical stability** - where it breaks and how the code guards against it.
6. **A synthetic example with a known answer** - and a figure of the intermediate calculations.

| # | Chapter | Code | Library check |
|---|---|---|---|
| 1 | [Bayes' rule on earnings questions](01_bayes_rule.md) | `inference/conjugate.py` | grid integration |
| 2 | [Conjugate priors](02_conjugate_priors.md) | `inference/conjugate.py` | `scipy.stats` (beta, betabinom, t, multivariate_normal, dirichlet_multinomial) |
| 3 | [Credible intervals](03_credible_intervals.md) | `inference/intervals.py` | sampling, `scipy.optimize` |
| 4 | [Monte Carlo and correlated assumptions](04_monte_carlo.md) | `inference/montecarlo.py` | KS tests vs `scipy.stats` |
| 5 | [Metropolis-Hastings and Gibbs](05_mcmc_metropolis_gibbs.md) | `inference/mh.py`, `inference/gibbs.py` | exact grid posteriors |
| 6 | [Hamiltonian Monte Carlo](06_hmc.md) | `inference/hmc.py`, `inference/models.py` | NumPyro NUTS, JAX gradients |
| 7 | [MCMC diagnostics](07_diagnostics.md) | `inference/diagnostics.py` | ArviZ (exact match) |
| 8 | [Hierarchical models](08_hierarchical_models.md) | `inference/hierarchical.py` | exact grid, NumPyro |
| 9 | [Regression and model comparison](09_regression_and_model_comparison.md) | `inference/regression.py`, `inference/compare.py` | scikit-learn, ArviZ PSIS-LOO |
| 10 | [Scoring rules and calibration](10_scoring_and_calibration.md) | `research/metrics.py` | closed forms vs sampling |
| 11 | [From maths to an earnings model](11_earnings_application.md) | `forecast/*`, `research/*`, `reaction/*` | the pre-registered study |
| 12 | [Three outcomes: Dirichlet-multinomial habits and the ordered logit](12_guidance_revisions.md) | `inference/hierarchical.py`, `inference/models.py`, `research/guidance_models.py`, `research/guidance_pricing.py` | `scipy.stats.dirichlet_multinomial`, NumPyro `OrderedLogistic` |

Notation: $p(\cdot)$ is a density or probability mass, $\theta$ parameters, $y$ or $x$ data,
$N(m, s^2)$ a normal with variance $s^2$, $\mathrm{IG}(a, b)$ an inverse-gamma with shape $a$ and scale $b$
(density $\propto x^{-a-1}e^{-b/x}$), $t_\nu(m, s^2)$ a Student-t with location $m$ and squared scale $s^2$.

Every figure is produced by `python scripts/make_figures.py` from synthetic data, so the tutorial rebuilds
without any licensed data (name figure functions, e.g. `python scripts/make_figures.py fig_reaction_decision`, to
rebuild only those).
