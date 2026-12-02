r"""Gibbs sampling.

When a joint posterior :math:`p(\theta_1, \dots, \theta_K \mid y)` is hard but each *full conditional*
:math:`p(\theta_k \mid \theta_{-k}, y)` is a standard distribution, sample each block from its conditional in
turn. Each step is a Metropolis-Hastings move whose proposal *is* the conditional, so its acceptance probability
is exactly 1. The price: when parameters are strongly correlated, one-at-a-time moves zig-zag slowly along the
ridge (visible in the terminal's Gibbs animation).

Three samplers used in the project, each with its conditionals derived in ``docs/tutorial/05_gibbs.md``:

* :func:`gibbs_normal` - mean and variance with *independent* (semi-conjugate) priors, where no closed form exists.
* :func:`gibbs_hierarchical_normal` - partial pooling of group means (the "eight schools" model): company-level
  surprise propensities shrunk toward a population mean. Known weakness: the centred parameterisation mixes
  badly when the population spread :math:`\tau` is small (the funnel), which is why HMC with a non-centred
  parameterisation is compared in ``hierarchical.py``.
* :func:`gibbs_t_regression` - regression with Student-t errors via the scale-mixture trick
  :math:`\varepsilon_i \mid \lambda_i \sim N(0, \sigma^2/\lambda_i),\ \lambda_i \sim \mathrm{Gamma}(\nu/2, \nu/2)`.
  Used for announcement returns, whose tails are far heavier than a normal's. The degrees of freedom :math:`\nu`
  are sampled on a grid ("griddy Gibbs").
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import special

__all__ = ["GibbsResult", "gibbs_normal", "gibbs_hierarchical_normal", "gibbs_t_regression", "gibbs_hierarchical_t"]


@dataclass
class GibbsResult:
    draws: dict[str, np.ndarray]          # name -> (n_draws, ...) kept draws
    warmup: dict[str, np.ndarray] = field(default_factory=dict)
    info: dict = field(default_factory=dict)


def _inv_gamma(rng: np.random.Generator, shape: float, scale: float) -> float:
    """InvGamma(shape, scale) draw as scale / Gamma(shape, 1)."""
    return scale / rng.gamma(shape, 1.0)


# ------------------------------------------------------------------------------------------ normal, semi-conjugate
def gibbs_normal(x, m0: float, s0: float, a0: float, b0: float, n_draws: int, rng: np.random.Generator,
                 n_warmup: int = 500, init: tuple[float, float] | None = None) -> GibbsResult:
    r"""Priors :math:`\mu \sim N(m_0, s_0^2)` and :math:`\sigma^2 \sim IG(a_0, b_0)` independently.

    Conditionals:
    :math:`\mu \mid \sigma^2, x \sim N\big(\frac{m_0/s_0^2 + \sum x_i/\sigma^2}{1/s_0^2 + n/\sigma^2},\ \frac{1}{1/s_0^2 + n/\sigma^2}\big)`,
    :math:`\sigma^2 \mid \mu, x \sim IG\big(a_0 + \frac n2,\ b_0 + \tfrac12\sum (x_i - \mu)^2\big)`.
    """
    x = np.asarray(x, dtype=float).ravel()
    n, sx = x.size, x.sum()
    mu, s2 = init if init is not None else (float(x.mean()), float(x.var() + 1e-12))
    out_mu, out_s2 = np.empty(n_warmup + n_draws), np.empty(n_warmup + n_draws)
    for it in range(n_warmup + n_draws):
        prec = 1.0 / s0 ** 2 + n / s2
        mu = rng.normal((m0 / s0 ** 2 + sx / s2) / prec, np.sqrt(1.0 / prec))
        s2 = _inv_gamma(rng, a0 + n / 2.0, b0 + 0.5 * np.sum((x - mu) ** 2))
        out_mu[it], out_s2[it] = mu, s2
    return GibbsResult({"mu": out_mu[n_warmup:], "sigma2": out_s2[n_warmup:]},
                       {"mu": out_mu[:n_warmup], "sigma2": out_s2[:n_warmup]})


# ----------------------------------------------------------------------------------------- hierarchical normal
def gibbs_hierarchical_normal(y, s, n_draws: int, rng: np.random.Generator, n_warmup: int = 1000,
                              tau_prior: str | tuple = "uniform", mu_prior: tuple[float, float] | None = None,
                              init_tau: float | None = None) -> GibbsResult:
    r"""Eight-schools model :math:`y_j \sim N(\theta_j, s_j^2)`, :math:`\theta_j \sim N(\mu, \tau^2)`.

    Conditionals (flat prior on :math:`\mu`, or :math:`N(m_0, v_0)` via ``mu_prior``):

    * :math:`\theta_j \mid \mu,\tau,y \sim N\big(\frac{y_j/s_j^2 + \mu/\tau^2}{1/s_j^2 + 1/\tau^2},\ \frac{1}{1/s_j^2+1/\tau^2}\big)`
      - a precision-weighted compromise between the group's own estimate and the population mean;
    * :math:`\mu \mid \theta,\tau \sim N(\bar\theta, \tau^2/J)` (flat prior);
    * :math:`\tau^2 \mid \theta,\mu`: with :math:`p(\tau)\propto 1` (Gelman 2006) the density of :math:`\tau^2` is
      :math:`\propto (\tau^2)^{-1/2}`, so :math:`\tau^2 \sim IG\big(\frac{J-1}{2}, \frac{SS}{2}\big)` with
      :math:`SS = \sum(\theta_j-\mu)^2`; with ``tau_prior=("invgamma", a, b)`` it is :math:`IG(a + J/2, b + SS/2)`.
    """
    y = np.asarray(y, dtype=float).ravel()
    s = np.asarray(s, dtype=float).ravel()
    J = y.size
    if J < 2:
        raise ValueError("need at least two groups")
    tau2 = (init_tau if init_tau is not None else max(float(np.std(y)), 1e-3)) ** 2
    mu = float(np.mean(y))
    total = n_warmup + n_draws
    th_out, mu_out, tau_out = np.empty((total, J)), np.empty(total), np.empty(total)
    for it in range(total):
        prec = 1.0 / s ** 2 + 1.0 / tau2
        theta = rng.normal((y / s ** 2 + mu / tau2) / prec, np.sqrt(1.0 / prec))
        if mu_prior is None:
            mu = rng.normal(theta.mean(), np.sqrt(tau2 / J))
        else:
            m0, v0 = mu_prior
            p = 1.0 / v0 + J / tau2
            mu = rng.normal((m0 / v0 + theta.sum() / tau2) / p, np.sqrt(1.0 / p))
        ss = float(np.sum((theta - mu) ** 2))
        if tau_prior == "uniform":
            tau2 = _inv_gamma(rng, (J - 1) / 2.0, max(ss, 1e-300) / 2.0)
        else:
            _, a, b = tau_prior
            tau2 = _inv_gamma(rng, a + J / 2.0, b + ss / 2.0)
        th_out[it], mu_out[it], tau_out[it] = theta, mu, np.sqrt(tau2)
    return GibbsResult({"theta": th_out[n_warmup:], "mu": mu_out[n_warmup:], "tau": tau_out[n_warmup:]},
                       {"theta": th_out[:n_warmup], "mu": mu_out[:n_warmup], "tau": tau_out[:n_warmup]})


# --------------------------------------------------------------------------------------- Student-t regression
NU_GRID = np.array([2.1, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 10, 12, 15, 20, 30, 50, 100], dtype=float)


def gibbs_t_regression(X, y, n_draws: int, rng: np.random.Generator, n_warmup: int = 1000,
                       nu: float | str = "sample", b0: np.ndarray | None = None, B0_diag: np.ndarray | float = 1e4,
                       a0: float = 1.0, c0: float = 1.0, nu_grid: np.ndarray = NU_GRID) -> GibbsResult:
    r"""Bayesian regression :math:`y = X\beta + \varepsilon`, :math:`\varepsilon_i \sim t_\nu(0, \sigma^2)`.

    Latent precisions :math:`\lambda_i` turn the t likelihood into a weighted normal one. Conditionals
    (prior :math:`\beta \sim N(b_0, B_0)`, :math:`\sigma^2 \sim IG(a_0, c_0)`, residual :math:`r_i = y_i - x_i^\top\beta`):

    * :math:`\lambda_i \mid \cdot \sim \mathrm{Gamma}\big(\frac{\nu+1}{2},\ \text{rate} = \frac{\nu + r_i^2/\sigma^2}{2}\big)`
      - outliers (large :math:`r_i`) get small weights;
    * :math:`\beta \mid \cdot \sim N(m, V)`, :math:`V = (B_0^{-1} + X^\top\Lambda X/\sigma^2)^{-1}`,
      :math:`m = V(B_0^{-1}b_0 + X^\top\Lambda y/\sigma^2)` - weighted least squares;
    * :math:`\sigma^2 \mid \cdot \sim IG\big(a_0 + \frac n2,\ c_0 + \tfrac12\sum\lambda_i r_i^2\big)`;
    * :math:`\nu \mid \lambda` on a grid with prior :math:`p(\nu) \propto e^{-\nu/10}` (Juarez & Steel style):
      :math:`p(\nu\mid\lambda) \propto p(\nu)\prod_i \mathrm{Gamma}(\lambda_i; \nu/2, \nu/2)`.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    n, p = X.shape
    b0 = np.zeros(p) if b0 is None else np.asarray(b0, dtype=float)
    B0_inv = np.diag(1.0 / (np.full(p, B0_diag, dtype=float) if np.isscalar(B0_diag) else np.asarray(B0_diag, float)))
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    r = y - X @ beta
    sigma2 = float(np.mean(r ** 2)) + 1e-12
    cur_nu = 5.0 if nu == "sample" else float(nu)
    lam = np.ones(n)
    total = n_warmup + n_draws
    b_out, s_out, nu_out = np.empty((total, p)), np.empty(total), np.empty(total)
    lam_mean = np.zeros(n)
    log_prior_nu = -nu_grid / 10.0
    for it in range(total):
        lam = rng.gamma((cur_nu + 1.0) / 2.0, 1.0 / ((cur_nu + r ** 2 / sigma2) / 2.0))
        Xw = X * lam[:, None]
        prec = B0_inv + (X.T @ Xw) / sigma2
        Lp = np.linalg.cholesky(prec)
        rhs = B0_inv @ b0 + (Xw.T @ y) / sigma2
        m = np.linalg.solve(Lp.T, np.linalg.solve(Lp, rhs))
        beta = m + np.linalg.solve(Lp.T, rng.standard_normal(p))   # N(m, prec^{-1})
        r = y - X @ beta
        sigma2 = _inv_gamma(rng, a0 + n / 2.0, c0 + 0.5 * np.sum(lam * r ** 2))
        if nu == "sample":
            sl, slog = lam.sum(), np.log(lam).sum()
            h = nu_grid / 2.0
            ll = n * (h * np.log(h) - special.gammaln(h)) + (h - 1.0) * slog - h * sl + log_prior_nu
            w = np.exp(ll - ll.max())
            cur_nu = float(rng.choice(nu_grid, p=w / w.sum()))
        b_out[it], s_out[it], nu_out[it] = beta, sigma2, cur_nu
        if it >= n_warmup:
            lam_mean += lam
    return GibbsResult({"beta": b_out[n_warmup:], "sigma2": s_out[n_warmup:], "nu": nu_out[n_warmup:]},
                       {"beta": b_out[:n_warmup], "sigma2": s_out[:n_warmup], "nu": nu_out[:n_warmup]},
                       {"lambda_mean": lam_mean / max(n_draws, 1)})


# ------------------------------------------------------------------------------------ hierarchical Student-t
def gibbs_hierarchical_t(y, group, n_groups: int, n_draws: int, rng: np.random.Generator, n_warmup: int = 500,
                         nu_grid: np.ndarray = NU_GRID, thin: int = 1) -> GibbsResult:
    r"""Group locations *and* scales shrunk toward a population, with Student-t noise (Metropolis-within-Gibbs).

    .. math::
        y_{ij} \sim t_\nu(\mu_i, \sigma_i^2),\quad \mu_i \sim N(\mu_0, \tau^2),\quad
        \log\sigma_i \sim N(m, \omega^2),\quad p(\mu_0, m) \propto 1,\ p(\tau) \propto 1,\ p(\omega) \propto 1.

    With latent precisions :math:`\lambda_{ij}` (scale mixture) every block is standard except :math:`\sigma_i`:

    * :math:`\lambda_{ij} \sim \mathrm{Gamma}\big(\tfrac{\nu+1}2, \tfrac{\nu + (y_{ij}-\mu_i)^2/\sigma_i^2}{2}\big)`;
    * :math:`\mu_i \sim N` with precision :math:`1/\tau^2 + \sum_j\lambda_{ij}/\sigma_i^2`;
    * :math:`u_i = \log\sigma_i` has log density
      :math:`-\frac{(u-m)^2}{2\omega^2} - n_i u - \frac{Q_i}{2}e^{-2u}`, :math:`Q_i=\sum_j\lambda_{ij}(y_{ij}-\mu_i)^2`
      - log-concave but not a standard family, so it gets a random-walk Metropolis step (all groups at once,
      proposal sd scaled by the curvature :math:`\approx 2n_i + 1/\omega^2`);
    * :math:`\mu_0, \tau, m, \omega` are conjugate given the group parameters; :math:`\nu` is sampled on a grid.
    """
    y = np.asarray(y, dtype=float)
    g = np.asarray(group, dtype=int)
    G = int(n_groups)
    n_i = np.bincount(g, minlength=G).astype(float)
    has = n_i > 0
    # robust initial values
    df0 = np.full(G, np.nan)
    for i in np.flatnonzero(has):
        df0[i] = np.median(y[g == i])
    pooled_med = float(np.median(y))
    mu = np.where(has, df0, pooled_med)
    mad = 1.4826 * float(np.median(np.abs(y - pooled_med))) + 1e-9
    u = np.full(G, np.log(mad))
    mu0, tau, m, omega, nu = pooled_med, max(float(np.std(mu[has])), 1e-6), float(np.log(mad)), 0.5, 4.0
    lam = np.ones(y.size)
    total = n_warmup + n_draws * thin
    keep = {k: [] for k in ("mu0", "tau", "m", "omega", "nu", "mu", "log_sigma")}
    acc = 0.0
    for it in range(total):
        s2 = np.exp(2 * u)
        r = y - mu[g]
        lam = rng.gamma((nu + 1.0) / 2.0, 1.0 / ((nu + r * r / s2[g]) / 2.0))
        # mu_i
        sl = np.bincount(g, weights=lam, minlength=G)
        sly = np.bincount(g, weights=lam * y, minlength=G)
        prec = 1.0 / tau ** 2 + sl / s2
        mu = rng.normal((mu0 / tau ** 2 + sly / s2) / prec, np.sqrt(1.0 / prec))
        # log sigma_i: vectorised random-walk Metropolis
        r = y - mu[g]
        Q = np.bincount(g, weights=lam * r * r, minlength=G)

        def logt(uu):
            return -0.5 * (uu - m) ** 2 / omega ** 2 - n_i * uu - 0.5 * Q * np.exp(-2 * uu)

        step = 1.7 / np.sqrt(2.0 * n_i + 1.0 / omega ** 2)
        prop = u + step * rng.standard_normal(G)
        a = np.log(rng.uniform(size=G)) < (logt(prop) - logt(u))
        u = np.where(a, prop, u)
        acc += a.mean()
        # population hyperparameters (flat priors; uniform on tau and omega)
        mu0 = rng.normal(mu.mean(), tau / np.sqrt(G))
        tau = np.sqrt(_inv_gamma(rng, (G - 1) / 2.0, max(np.sum((mu - mu0) ** 2), 1e-300) / 2.0))
        m = rng.normal(u.mean(), omega / np.sqrt(G))
        omega = np.sqrt(_inv_gamma(rng, (G - 1) / 2.0, max(np.sum((u - m) ** 2), 1e-300) / 2.0))
        # nu on a grid
        h = nu_grid / 2.0
        ll = y.size * (h * np.log(h) - special.gammaln(h)) + (h - 1.0) * np.log(lam).sum() - h * lam.sum() - nu_grid / 10.0
        w = np.exp(ll - ll.max())
        nu = float(rng.choice(nu_grid, p=w / w.sum()))
        if it >= n_warmup and (it - n_warmup) % thin == 0:
            for k, v in (("mu0", mu0), ("tau", tau), ("m", m), ("omega", omega), ("nu", nu)):
                keep[k].append(v)
            keep["mu"].append(mu.copy())
            keep["log_sigma"].append(u.copy())
    return GibbsResult({k: np.asarray(v) for k, v in keep.items()}, {}, {"sigma_accept": acc / total})
