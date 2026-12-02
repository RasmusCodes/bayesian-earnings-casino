r"""Log densities and hand-derived gradients for the models the samplers are run on.

Each factory returns ``logp_grad(theta) -> (log density, gradient)`` on an unconstrained parameter vector, plus
helpers to unpack draws. Positive parameters are sampled on the log scale; the change of variables adds the
log-Jacobian :math:`\log\tau` to the log density (density of :math:`u=\log\tau` is
:math:`p_\tau(e^u)\,e^u`). Gradients are checked against finite differences and against JAX autodiff in tests.

Models:

* :func:`gaussian` - correlated Gaussian (known answer: the mean and covariance you pass in).
* :func:`banana` - a curved 2-D target where random-walk proposals struggle (for the terminal's sampler race).
* :func:`logistic_regression` - beat/miss as a function of features with a Normal prior.
* :func:`hierarchical_normal_nc` - eight-schools model in the **non-centred** form
  :math:`\theta_j = \mu + \tau\eta_j,\ \eta_j \sim N(0,1)`, which removes the funnel that hurts Gibbs and centred HMC.
* :func:`hierarchical_normal_centered` - same model, centred, to show the funnel and the divergences.
* :func:`hierarchical_logistic_nc` - company random intercepts on the log-odds of beating consensus.
"""
from __future__ import annotations

import numpy as np
from scipy import special

__all__ = ["gaussian", "banana", "logistic_regression", "hierarchical_normal_nc", "hierarchical_normal_centered",
           "hierarchical_logistic_nc", "funnel"]

LOG_2PI = float(np.log(2 * np.pi))


def gaussian(mean, cov):
    mean = np.asarray(mean, dtype=float)
    P = np.linalg.inv(np.asarray(cov, dtype=float))
    _, logdet = np.linalg.slogdet(np.asarray(cov, dtype=float))
    c = -0.5 * (mean.size * LOG_2PI + logdet)

    def logp_grad(x):
        r = x - mean
        Pr = P @ r
        return float(c - 0.5 * r @ Pr), -Pr

    return logp_grad


def banana(b: float = 0.1, sigma1: float = 10.0):
    """Haario's banana: x1 ~ N(0, sigma1^2), x2 | x1 ~ N(b*x1^2 - b*sigma1^2, 1)."""
    def logp_grad(x):
        x1, x2 = x
        u = x2 - b * x1 ** 2 + b * sigma1 ** 2
        lp = -0.5 * x1 ** 2 / sigma1 ** 2 - 0.5 * u ** 2
        g1 = -x1 / sigma1 ** 2 + u * 2 * b * x1
        g2 = -u
        return float(lp), np.array([g1, g2])

    return logp_grad


def funnel(scale: float = 3.0, d: int = 9):
    """Neal's funnel: v ~ N(0, scale^2), x_i | v ~ N(0, e^v). Parameter vector (v, x_1..x_d)."""
    def logp_grad(z):
        v, x = z[0], z[1:]
        lp = -0.5 * v ** 2 / scale ** 2 - 0.5 * d * v - 0.5 * np.sum(x ** 2) * np.exp(-v)
        gv = -v / scale ** 2 - 0.5 * d + 0.5 * np.sum(x ** 2) * np.exp(-v)
        gx = -x * np.exp(-v)
        return float(lp), np.concatenate([[gv], gx])

    return logp_grad


def logistic_regression(X, y, prior_sd: float | np.ndarray = 2.5, prior_mean: float | np.ndarray = 0.0):
    r""":math:`\log p(\beta\mid y) = \sum_i [y_i\eta_i - \log(1+e^{\eta_i})] - \tfrac12\sum_k (\beta_k-m_k)^2/s_k^2`,
    :math:`\eta = X\beta`; gradient :math:`X^\top(y - \sigma(\eta)) - (\beta - m)/s^2`."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    s2 = np.broadcast_to(np.asarray(prior_sd, dtype=float) ** 2, (X.shape[1],))
    m = np.broadcast_to(np.asarray(prior_mean, dtype=float), (X.shape[1],))

    def logp_grad(beta):
        eta = X @ beta
        ll = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
        lp = ll - 0.5 * float(np.sum((beta - m) ** 2 / s2))
        g = X.T @ (y - special.expit(eta)) - (beta - m) / s2
        return lp, g

    return logp_grad


def _tau_logprior(tau: float, prior: str, scale: float) -> tuple[float, float]:
    """log p(tau) and d/dtau for the population-spread prior."""
    if prior == "uniform":
        return 0.0, 0.0
    if prior == "halfcauchy":
        r = tau / scale
        return float(-np.log1p(r * r)), float(-2 * tau / (scale ** 2 * (1 + r * r)))
    if prior == "halfnormal":
        return float(-0.5 * (tau / scale) ** 2), float(-tau / scale ** 2)
    raise ValueError(prior)


def hierarchical_normal_nc(y, s, mu_prior: tuple[float, float] | None = None, tau_prior: str = "uniform",
                           tau_scale: float = 5.0):
    r"""Non-centred eight schools. Parameters :math:`(\mu, \log\tau, \eta_1..\eta_J)`.

    :math:`\log p = \sum_j \log N(y_j \mid \mu+\tau\eta_j, s_j^2) + \sum_j \log N(\eta_j\mid0,1)
    + \log p(\mu) + \log p(\tau) + \log\tau`.
    """
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    J = y.size

    def logp_grad(z):
        mu, ltau, eta = z[0], z[1], z[2:]
        tau = np.exp(ltau)
        th = mu + tau * eta
        r = (y - th) / s ** 2
        lp = -0.5 * np.sum((y - th) ** 2 / s ** 2) - 0.5 * np.sum(eta ** 2)
        g_mu = np.sum(r)
        g_eta = r * tau - eta
        g_tau_lik = np.sum(r * eta)
        if mu_prior is not None:
            m0, sd0 = mu_prior
            lp += -0.5 * (mu - m0) ** 2 / sd0 ** 2
            g_mu += -(mu - m0) / sd0 ** 2
        lpt, dlpt = _tau_logprior(tau, tau_prior, tau_scale)
        lp += lpt + ltau
        g_ltau = (g_tau_lik + dlpt) * tau + 1.0
        return float(lp), np.concatenate([[g_mu, g_ltau], g_eta])

    def unpack(draws):
        draws = np.asarray(draws)
        mu, tau = draws[..., 0], np.exp(draws[..., 1])
        theta = mu[..., None] + tau[..., None] * draws[..., 2:]
        return {"mu": mu, "tau": tau, "theta": theta}

    logp_grad.unpack = unpack
    logp_grad.dim = J + 2
    return logp_grad


def hierarchical_normal_centered(y, s, mu_prior: tuple[float, float] | None = None, tau_prior: str = "uniform",
                                 tau_scale: float = 5.0):
    """Centred eight schools. Parameters (mu, log tau, theta_1..theta_J) - shows the funnel geometry."""
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    J = y.size

    def logp_grad(z):
        mu, ltau, th = z[0], z[1], z[2:]
        tau = np.exp(ltau)
        lp = -0.5 * np.sum((y - th) ** 2 / s ** 2) - 0.5 * np.sum((th - mu) ** 2) / tau ** 2 - J * ltau
        g_th = (y - th) / s ** 2 - (th - mu) / tau ** 2
        g_mu = np.sum(th - mu) / tau ** 2
        g_ltau = np.sum((th - mu) ** 2) / tau ** 2 - J
        if mu_prior is not None:
            m0, sd0 = mu_prior
            lp += -0.5 * (mu - m0) ** 2 / sd0 ** 2
            g_mu += -(mu - m0) / sd0 ** 2
        lpt, dlpt = _tau_logprior(tau, tau_prior, tau_scale)
        lp += lpt + ltau
        g_ltau += dlpt * tau + 1.0
        return float(lp), np.concatenate([[g_mu, g_ltau], g_th])

    def unpack(draws):
        draws = np.asarray(draws)
        return {"mu": draws[..., 0], "tau": np.exp(draws[..., 1]), "theta": draws[..., 2:]}

    logp_grad.unpack = unpack
    logp_grad.dim = J + 2
    return logp_grad


def hierarchical_logistic_nc(X, y, group, n_groups: int | None = None, beta_sd: float = 1.0,
                             mu_sd: float = 2.5, tau_scale: float = 1.0):
    r"""Beat/miss with company random intercepts, non-centred.

    :math:`\Pr(y_i=1) = \sigma(\mu + \tau\eta_{g(i)} + x_i^\top\beta)`, :math:`\eta_g\sim N(0,1)`,
    :math:`\beta_k \sim N(0, \text{beta\_sd}^2)`, :math:`\mu \sim N(0, \text{mu\_sd}^2)`,
    :math:`\tau \sim \text{Half-Normal}(\text{tau\_scale})`.
    Parameter vector: :math:`(\beta_1..\beta_p, \mu, \log\tau, \eta_1..\eta_G)`.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    g = np.asarray(group, dtype=int)
    G = int(n_groups if n_groups is not None else g.max() + 1)
    p = X.shape[1]

    def logp_grad(z):
        beta, mu, ltau, eta = z[:p], z[p], z[p + 1], z[p + 2:]
        tau = np.exp(ltau)
        a = mu + tau * eta
        lin = a[g] + X @ beta
        resid = y - special.expit(lin)
        lp = float(np.sum(y * lin - np.logaddexp(0.0, lin)))
        lp += -0.5 * np.sum(beta ** 2) / beta_sd ** 2 - 0.5 * mu ** 2 / mu_sd ** 2 - 0.5 * np.sum(eta ** 2)
        lp += -0.5 * (tau / tau_scale) ** 2 + ltau
        g_beta = X.T @ resid - beta / beta_sd ** 2
        per_group = np.bincount(g, weights=resid, minlength=G)
        g_mu = per_group.sum() - mu / mu_sd ** 2
        g_eta = per_group * tau - eta
        g_ltau = float(np.sum(per_group * eta)) * tau - tau ** 2 / tau_scale ** 2 + 1.0
        return float(lp), np.concatenate([g_beta, [g_mu, g_ltau], g_eta])

    def unpack(draws):
        draws = np.asarray(draws)
        tau = np.exp(draws[..., p + 1])
        mu = draws[..., p]
        return {"beta": draws[..., :p], "mu": mu, "tau": tau,
                "alpha": mu[..., None] + tau[..., None] * draws[..., p + 2:]}

    logp_grad.unpack = unpack
    logp_grad.dim = p + 2 + G
    return logp_grad


def hierarchical_logistic_c(X, y, group, n_groups: int | None = None, beta_sd: float = 1.0, mu_sd: float = 2.5,
                            tau_scale: float = 1.0):
    r"""Same model as :func:`hierarchical_logistic_nc`, *centred*: parameters
    :math:`(\beta_1..\beta_p, \mu, \log\tau, \alpha_1..\alpha_G)` with :math:`\alpha_g \sim N(\mu, \tau^2)`.

    Which parameterisation samples better depends on how informative each group's data are. With few observations
    per group the centred form has a funnel (tiny tau squeezes the alphas) and the non-centred form is better; with
    thousands of observations per group (sectors here) the data pin down each alpha_g, and the non-centred form
    instead has to trade mu against every eta_g - the centred form is then the efficient one.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    g = np.asarray(group, dtype=int)
    G = int(n_groups if n_groups is not None else g.max() + 1)
    p = X.shape[1]

    def logp_grad(z):
        beta, mu, ltau, a = z[:p], z[p], z[p + 1], z[p + 2:]
        tau = np.exp(ltau)
        lin = a[g] + X @ beta
        resid = y - special.expit(lin)
        dev = a - mu
        lp = float(np.sum(y * lin - np.logaddexp(0.0, lin)))
        lp += (-0.5 * np.sum(beta ** 2) / beta_sd ** 2 - 0.5 * mu ** 2 / mu_sd ** 2
               - 0.5 * np.sum(dev ** 2) / tau ** 2 - G * ltau - 0.5 * (tau / tau_scale) ** 2 + ltau)
        per_group = np.bincount(g, weights=resid, minlength=G)
        g_beta = X.T @ resid - beta / beta_sd ** 2
        g_a = per_group - dev / tau ** 2
        g_mu = np.sum(dev) / tau ** 2 - mu / mu_sd ** 2
        g_ltau = np.sum(dev ** 2) / tau ** 2 - G - tau ** 2 / tau_scale ** 2 + 1.0
        return float(lp), np.concatenate([g_beta, [g_mu, g_ltau], g_a])

    def unpack(draws):
        draws = np.asarray(draws)
        return {"beta": draws[..., :p], "mu": draws[..., p], "tau": np.exp(draws[..., p + 1]), "alpha": draws[..., p + 2:]}

    logp_grad.unpack = unpack
    logp_grad.dim = p + 2 + G
    return logp_grad
