r"""Hierarchical (multilevel) models: exact grid posteriors, empirical Bayes and partial pooling.

Why hierarchical? Each company has only a few dozen quarters. Estimating each company's beat rate or typical
surprise on its own ("no pooling") is noisy; using one number for everyone ("complete pooling") ignores real
differences. A hierarchical model lets the data decide: company parameters are drawn from a population
distribution whose spread :math:`\tau` is itself estimated. Companies with little data are shrunk toward the
population; companies with a long, consistent record keep their own estimate.

Two models are solved here *exactly on a grid*, giving reference answers for Gibbs, our HMC and NumPyro's NUTS:

1. **Normal-normal** (eight schools; BDA3 section 5.4): :math:`y_j \sim N(\theta_j, s_j^2)`,
   :math:`\theta_j \sim N(\mu, \tau^2)`. Integrating out :math:`\theta` and :math:`\mu` analytically leaves a
   one-dimensional posterior for :math:`\tau`:

   .. math:: p(\tau\mid y) \propto p(\tau)\, V_\mu^{1/2} \prod_j N(y_j \mid \hat\mu, s_j^2+\tau^2),\qquad
             V_\mu^{-1} = \sum_j \frac{1}{s_j^2+\tau^2},\quad \hat\mu = V_\mu\sum_j\frac{y_j}{s_j^2+\tau^2}.

   The shrinkage factor :math:`B_j = s_j^2/(s_j^2+\tau^2)` is the weight on the population mean.

2. **Beta-binomial** (rat tumours; BDA3 section 5.3): :math:`k_j \sim \mathrm{Bin}(n_j, p_j)`,
   :math:`p_j \sim \mathrm{Beta}(\alpha,\beta)`, :math:`p(\alpha,\beta) \propto (\alpha+\beta)^{-5/2}`. The
   :math:`p_j` integrate out to beta-binomial terms, leaving a 2-D posterior on
   :math:`(\log(\alpha/\beta), \log(\alpha+\beta))` that a grid handles exactly. This is the model for company
   beat rates.

Empirical Bayes replaces the hyperparameter posterior by its maximum (type-II maximum likelihood): simpler and
usually close, but it understates uncertainty when there are few groups.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, special

__all__ = ["NormalGridPosterior", "normal_grid_posterior", "normal_empirical_bayes", "BetaBinomialGridPosterior",
           "beta_binomial_grid_posterior", "beta_binomial_empirical_bayes", "beta_binomial_log_marginal"]

LOG_2PI = float(np.log(2 * np.pi))


# ------------------------------------------------------------------------------------------------ normal-normal
@dataclass
class NormalGridPosterior:
    tau: np.ndarray            # grid
    weights: np.ndarray        # posterior probabilities on the grid (sum to 1)
    mu_hat: np.ndarray         # E[mu | tau, y] per grid point
    v_mu: np.ndarray           # var[mu | tau, y]
    y: np.ndarray
    s: np.ndarray

    def theta_conditional(self, mu: np.ndarray, tau: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean and variance of theta_j given (mu, tau): precision-weighted average of y_j and mu."""
        prec = 1.0 / self.s ** 2 + 1.0 / tau[..., None] ** 2
        mean = (self.y / self.s ** 2 + mu[..., None] / tau[..., None] ** 2) / prec
        return mean, 1.0 / prec

    def sample(self, n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        idx = rng.choice(self.tau.size, size=n, p=self.weights)
        width = np.gradient(self.tau)[idx]
        tau = np.clip(self.tau[idx] + (rng.uniform(size=n) - 0.5) * width, 1e-12, None)
        # recompute mu-conditional at the jittered tau for exactness within the cell
        sig2 = self.s[None, :] ** 2 + tau[:, None] ** 2
        v_mu = 1.0 / np.sum(1.0 / sig2, axis=1)
        mu_hat = v_mu * np.sum(self.y[None, :] / sig2, axis=1)
        mu = rng.normal(mu_hat, np.sqrt(v_mu))
        m, v = self.theta_conditional(mu, tau)
        theta = rng.normal(m, np.sqrt(v))
        return {"tau": tau, "mu": mu, "theta": theta}

    def posterior_mean_theta(self) -> np.ndarray:
        """E[theta_j | y] by integrating E[theta_j | tau, y] over the tau grid."""
        prec = 1.0 / self.s[None, :] ** 2 + 1.0 / self.tau[:, None] ** 2
        cond = (self.y[None, :] / self.s[None, :] ** 2 + self.mu_hat[:, None] / self.tau[:, None] ** 2) / prec
        return self.weights @ cond

    def shrinkage(self) -> np.ndarray:
        """Posterior mean of B_j = s_j^2 / (s_j^2 + tau^2): 0 = keep own estimate, 1 = pooled completely."""
        B = self.s[None, :] ** 2 / (self.s[None, :] ** 2 + self.tau[:, None] ** 2)
        return self.weights @ B


def _tau_log_prior(tau: np.ndarray, prior: str, scale: float) -> np.ndarray:
    if prior == "uniform":
        return np.zeros_like(tau)
    if prior == "halfcauchy":
        return -np.log1p((tau / scale) ** 2)
    if prior == "halfnormal":
        return -0.5 * (tau / scale) ** 2
    raise ValueError(prior)


def normal_log_marginal_tau(y, s, tau: np.ndarray, mu_prior: tuple[float, float] | None = None):
    """log p(y | tau) (mu integrated out) and the conditional moments of mu, for each tau on a grid."""
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    tau = np.asarray(tau, dtype=float)
    sig2 = s[None, :] ** 2 + tau[:, None] ** 2
    prec_mu = np.sum(1.0 / sig2, axis=1)
    num = np.sum(y[None, :] / sig2, axis=1)
    if mu_prior is not None:
        m0, sd0 = mu_prior
        prec_mu = prec_mu + 1.0 / sd0 ** 2
        num = num + m0 / sd0 ** 2
    v_mu = 1.0 / prec_mu
    mu_hat = v_mu * num
    # the integrand over mu is a Gaussian bump: integral = (value at mu_hat) * sqrt(2 pi V_mu)
    ll = -0.5 * np.sum(LOG_2PI + np.log(sig2) + (y[None, :] - mu_hat[:, None]) ** 2 / sig2, axis=1)
    ll += 0.5 * (LOG_2PI + np.log(v_mu))
    if mu_prior is not None:           # proper prior: add its density at mu_hat (flat prior: improper constant)
        m0, sd0 = mu_prior
        ll += -0.5 * (LOG_2PI + 2 * np.log(sd0) + (mu_hat - m0) ** 2 / sd0 ** 2)
    return ll, mu_hat, v_mu


def normal_grid_posterior(y, s, tau_max: float | None = None, n_grid: int = 4000, tau_prior: str = "uniform",
                          tau_scale: float = 5.0, mu_prior: tuple[float, float] | None = None) -> NormalGridPosterior:
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    if tau_max is None:
        tau_max = 10.0 * max(float(np.std(y)), float(np.max(s)))
    tau = np.linspace(tau_max / n_grid, tau_max, n_grid)
    ll, mu_hat, v_mu = normal_log_marginal_tau(y, s, tau, mu_prior)
    lp = ll + _tau_log_prior(tau, tau_prior, tau_scale)
    w = np.exp(lp - lp.max())
    w /= w.sum()
    return NormalGridPosterior(tau, w, mu_hat, v_mu, y, s)


def normal_empirical_bayes(y, s) -> dict[str, float]:
    """Type-II maximum likelihood (mu_hat, tau_hat) for the normal-normal model."""
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)

    def nll(lt):
        ll, _, _ = normal_log_marginal_tau(y, s, np.array([np.exp(lt)]))
        return -float(ll[0])

    res = optimize.minimize_scalar(nll, bounds=(np.log(1e-6 * (np.std(y) + 1e-12) + 1e-12), np.log(10 * (np.std(y) + np.max(s)))),
                                   method="bounded")
    tau = float(np.exp(res.x))
    _, mu_hat, _ = normal_log_marginal_tau(y, s, np.array([tau]))
    # if the likelihood keeps rising toward tau -> 0, report 0 (complete pooling)
    if nll(np.log(1e-8)) <= res.fun + 1e-9:
        tau = 0.0
    return {"mu": float(mu_hat[0]), "tau": tau}


# ------------------------------------------------------------------------------------------------ beta-binomial
def beta_binomial_log_marginal(k, n, alpha, beta) -> np.ndarray:
    """sum_j log BetaBin(k_j | n_j, alpha, beta) without the binomial coefficients (constant in alpha, beta)."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    alpha = np.asarray(alpha, dtype=float)
    beta = np.asarray(beta, dtype=float)
    a = alpha[..., None]
    b = beta[..., None]
    return np.sum(special.betaln(a + k, b + n - k) - special.betaln(a, b), axis=-1)


@dataclass
class BetaBinomialGridPosterior:
    u: np.ndarray              # log(alpha / beta) grid
    v: np.ndarray              # log(alpha + beta) grid
    weights: np.ndarray        # (len(u), len(v)) posterior probabilities
    k: np.ndarray
    n: np.ndarray

    def hyper_draws(self, size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        flat = self.weights.ravel()
        idx = rng.choice(flat.size, size=size, p=flat)
        iu, iv = np.unravel_index(idx, self.weights.shape)
        du = (self.u[1] - self.u[0]) if self.u.size > 1 else 0.0
        dv = (self.v[1] - self.v[0]) if self.v.size > 1 else 0.0
        u = self.u[iu] + (rng.uniform(size=size) - 0.5) * du
        v = self.v[iv] + (rng.uniform(size=size) - 0.5) * dv
        total = np.exp(v)
        alpha = total * special.expit(u)
        return alpha, total - alpha

    def sample_rates(self, size: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        alpha, beta = self.hyper_draws(size, rng)
        p = rng.beta(alpha[:, None] + self.k[None, :], beta[:, None] + self.n[None, :] - self.k[None, :])
        return {"alpha": alpha, "beta": beta, "p": p, "mean": alpha / (alpha + beta)}

    def predictive_prob(self, k_new=None, n_new=None) -> np.ndarray | float:
        """P(next trial succeeds) for each group: E[(alpha + k_j)/(alpha + beta + n_j) | data].

        With ``k_new, n_new`` it returns the same for a group with that record (a company new to the sample
        has k=n=0 and gets the population mean)."""
        U, V = np.meshgrid(self.u, self.v, indexing="ij")
        total = np.exp(V)
        alpha = total * special.expit(U)
        k = self.k if k_new is None else np.atleast_1d(np.asarray(k_new, dtype=float))
        n = self.n if n_new is None else np.atleast_1d(np.asarray(n_new, dtype=float))
        val = (alpha[..., None] + k) / (total[..., None] + n)
        return np.tensordot(self.weights, val, axes=([0, 1], [0, 1]))


def _bb_log_post(u, v, k, n, hyperprior: str):
    total = np.exp(v)
    alpha = total * special.expit(u)
    beta = total - alpha
    lp = beta_binomial_log_marginal(k, n, alpha, beta)
    if hyperprior == "bda":            # p(alpha, beta) ∝ (alpha + beta)^(-5/2); Jacobian alpha*beta for (u, v)
        lp = lp - 2.5 * v + np.log(alpha) + np.log(beta)
    elif hyperprior == "flat_uv":      # flat on (logit mean, log concentration)
        pass
    elif hyperprior.startswith("conc_"):   # e.g. conc_20: concentration ~ Exponential(mean 20) on log scale, mean ~ U(0,1)
        m = float(hyperprior.split("_")[1])
        mean = special.expit(u)
        lp = lp + (-total / m + v) + np.log(mean) + np.log1p(-mean)
    else:
        raise ValueError(hyperprior)
    return lp


def beta_binomial_grid_posterior(k, n, hyperprior: str = "bda", u_range: tuple[float, float] | None = None,
                                 v_range: tuple[float, float] = (-1.0, 8.0), n_grid: int = 200) -> BetaBinomialGridPosterior:
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    if u_range is None:
        pbar = np.clip(k.sum() / max(n.sum(), 1.0), 0.01, 0.99)
        c = float(special.logit(pbar))
        u_range = (c - 3.0, c + 3.0)
    u = np.linspace(*u_range, n_grid)
    v = np.linspace(*v_range, n_grid)
    U, V = np.meshgrid(u, v, indexing="ij")
    lp = _bb_log_post(U, V, k, n, hyperprior)
    w = np.exp(lp - lp.max())
    w /= w.sum()
    return BetaBinomialGridPosterior(u, v, w, k, n)


def beta_binomial_empirical_bayes(k, n) -> dict[str, float]:
    """Maximum marginal likelihood (alpha, beta) of the beta-binomial."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)

    def nll(z):
        total = np.exp(z[1])
        alpha = total * special.expit(z[0])
        return -float(beta_binomial_log_marginal(k, n, np.array(alpha), np.array(total - alpha)))

    pbar = np.clip(k.sum() / max(n.sum(), 1.0), 0.01, 0.99)
    best = None
    for v0 in (0.5, 2.0, 4.0, 6.0):
        r = optimize.minimize(nll, x0=[special.logit(pbar), v0], method="Nelder-Mead",
                              options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000})
        if best is None or r.fun < best.fun:
            best = r
    total = float(np.exp(best.x[1]))
    alpha = total * float(special.expit(best.x[0]))
    return {"alpha": alpha, "beta": total - alpha, "mean": alpha / total, "concentration": total}


# ------------------------------------------------------------------------------------- Dirichlet-multinomial
def dirichlet_multinomial_log_marginal(counts: np.ndarray, alpha: np.ndarray) -> float:
    r"""Sum over groups of :math:`\log p(c_i \mid \alpha) = \log\Gamma(A) - \log\Gamma(A + n_i) + \sum_k[\log\Gamma(\alpha_k + c_{ik}) - \log\Gamma(\alpha_k)]`
    (sequence probability, no multinomial coefficient - constant in alpha). Counts may be fractional (discounting)."""
    c = np.asarray(counts, dtype=float)
    a = np.asarray(alpha, dtype=float)
    A = a.sum()
    n = c.sum(axis=1)
    return float(np.sum(special.gammaln(A) - special.gammaln(A + n))
                 + np.sum(special.gammaln(a[None, :] + c) - special.gammaln(a[None, :])))


def dirichlet_multinomial_empirical_bayes(counts: np.ndarray) -> dict:
    r"""Type-II maximum likelihood of the population Dirichlet :math:`\alpha` from groups' category counts.

    The K-category generalisation of the beta-binomial hierarchy: each company's category probabilities are drawn
    from :math:`\mathrm{Dir}(\alpha)`; integrating them out leaves Dirichlet-multinomial likelihoods. Optimised over
    :math:`\log\alpha` (unconstrained). The mean :math:`\alpha/\sum\alpha` is the population mix; the concentration
    :math:`\sum\alpha` says how many observations the population prior is worth for a company."""
    c = np.asarray(counts, dtype=float)
    p0 = np.clip(c.sum(axis=0) / max(c.sum(), 1e-12), 0.01, 0.99)
    best = None
    for conc in (2.0, 8.0, 30.0):
        r = optimize.minimize(lambda la: -dirichlet_multinomial_log_marginal(c, np.exp(la)), np.log(p0 * conc),
                              method="L-BFGS-B")
        if best is None or r.fun < best.fun:
            best = r
    a = np.exp(best.x)
    return {"alpha": a, "mean": a / a.sum(), "concentration": float(a.sum()), "log_marginal": float(-best.fun)}
