r"""Bayesian linear and logistic regression.

**Linear regression with a Normal-Inverse-Gamma prior** (conjugate):

.. math:: y \mid \beta,\sigma^2 \sim N(X\beta, \sigma^2 I),\quad \beta\mid\sigma^2 \sim N(m_0, \sigma^2 V_0),\quad
          \sigma^2 \sim IG(a_0, b_0).

Completing the square in :math:`\beta`:

.. math:: V_n = (V_0^{-1} + X^\top X)^{-1},\quad m_n = V_n(V_0^{-1}m_0 + X^\top y),\quad a_n = a_0 + \tfrac n2,\quad
          b_n = b_0 + \tfrac12\big(y^\top y + m_0^\top V_0^{-1}m_0 - m_n^\top V_n^{-1}m_n\big).

The posterior mean is ridge regression with penalty :math:`V_0^{-1}` (shrinkage toward :math:`m_0`); as
:math:`V_0 \to \infty` it becomes ordinary least squares. The predictive for a new row :math:`x_*` is Student-t
with :math:`2a_n` degrees of freedom, location :math:`x_*^\top m_n` and squared scale
:math:`\frac{b_n}{a_n}(1 + x_*^\top V_n x_*)` - wider far from the data. The evidence is a multivariate t,
used for Bayes factors between feature sets. Computations go through Cholesky factors, never explicit inverses
of :math:`X^\top X` (numerical stability with nearly collinear drivers).

**Logistic regression** has no conjugate prior. :func:`laplace_logistic` finds the posterior mode by Newton's
method (iteratively reweighted least squares) and approximates the posterior by a Gaussian with the inverse
Hessian as covariance; ``bec.inference.models.logistic_regression`` gives the exact log density for MH/HMC.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import linalg, special, stats

__all__ = ["NIGRegression", "laplace_logistic", "LaplaceResult"]


@dataclass(frozen=True)
class NIGRegression:
    m: np.ndarray          # (p,)
    V: np.ndarray          # (p, p)  (covariance of beta is sigma^2 * V)
    a: float
    b: float

    @staticmethod
    def prior(p: int, m0: np.ndarray | float = 0.0, v0: np.ndarray | float = 100.0, a0: float = 1.0,
              b0: float = 1.0) -> "NIGRegression":
        m = np.broadcast_to(np.asarray(m0, dtype=float), (p,)).copy()
        v0 = np.asarray(v0, dtype=float)
        V = np.diag(np.broadcast_to(v0, (p,))) if v0.ndim <= 1 else v0.copy()
        return NIGRegression(m, V, float(a0), float(b0))

    @staticmethod
    def g_prior(X: np.ndarray, g: float, a0: float = 1.0, b0: float = 1.0) -> "NIGRegression":
        """Zellner's g-prior: V_0 = g (X^T X)^{-1} - prior information worth n/g observations."""
        XtX = X.T @ X
        return NIGRegression(np.zeros(X.shape[1]), g * linalg.inv(XtX + 1e-10 * np.eye(XtX.shape[0])), a0, b0)

    def update(self, X: np.ndarray, y: np.ndarray) -> "NIGRegression":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        V0_inv = linalg.inv(self.V)
        prec = V0_inv + X.T @ X
        c = linalg.cho_factor(prec, lower=True)
        rhs = V0_inv @ self.m + X.T @ y
        mn = linalg.cho_solve(c, rhs)
        Vn = linalg.cho_solve(c, np.eye(prec.shape[0]))
        an = self.a + y.size / 2.0
        bn = self.b + 0.5 * float(y @ y + self.m @ V0_inv @ self.m - mn @ prec @ mn)
        bn = max(bn, 1e-300)
        return NIGRegression(mn, (Vn + Vn.T) / 2.0, an, bn)

    @property
    def sigma2_mean(self) -> float:
        return self.b / (self.a - 1.0) if self.a > 1 else float("inf")

    def coef_dist(self, j: int):
        """Marginal posterior of beta_j: t_{2a}(m_j, (b/a) V_jj)."""
        return stats.t(df=2 * self.a, loc=self.m[j], scale=float(np.sqrt(self.b / self.a * self.V[j, j])))

    def predictive(self, x_new: np.ndarray):
        x = np.atleast_2d(np.asarray(x_new, dtype=float))
        scale2 = self.b / self.a * (1.0 + np.einsum("ij,jk,ik->i", x, self.V, x))
        return stats.t(df=2 * self.a, loc=x @ self.m, scale=np.sqrt(scale2))

    def sample(self, size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        sigma2 = self.b / rng.gamma(self.a, 1.0, size=size)
        L = np.linalg.cholesky(self.V)
        beta = self.m + (rng.standard_normal((size, self.m.size)) @ L.T) * np.sqrt(sigma2)[:, None]
        return beta, sigma2

    def log_marginal_likelihood(self, X: np.ndarray, y: np.ndarray) -> float:
        """log p(y | X) under this prior: a multivariate t (computed from the update's normalising constants)."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        post = self.update(X, y)
        n = y.size
        _, logdet0 = np.linalg.slogdet(self.V)
        _, logdetn = np.linalg.slogdet(post.V)
        return float(-0.5 * n * np.log(2 * np.pi) + 0.5 * (logdetn - logdet0) + self.a * np.log(self.b)
                     - post.a * np.log(post.b) + special.gammaln(post.a) - special.gammaln(self.a))


@dataclass
class LaplaceResult:
    mode: np.ndarray
    cov: np.ndarray
    log_evidence: float
    n_iter: int

    def sample(self, size: int, rng: np.random.Generator) -> np.ndarray:
        return rng.multivariate_normal(self.mode, self.cov, size=size)

    def predict_proba(self, X: np.ndarray, n_draws: int = 0, rng: np.random.Generator | None = None) -> np.ndarray:
        """Posterior-mean probability. With ``n_draws`` it averages over draws; otherwise it uses the probit
        approximation E[sigmoid(eta)] ~ sigmoid(mu / sqrt(1 + pi var / 8)) (MacKay 1992)."""
        X = np.asarray(X, dtype=float)
        mu = X @ self.mode
        if n_draws and rng is not None:
            B = self.sample(n_draws, rng)
            return special.expit(X @ B.T).mean(axis=1)
        var = np.einsum("ij,jk,ik->i", X, self.cov, X)
        return special.expit(mu / np.sqrt(1.0 + np.pi * var / 8.0))


def laplace_logistic(X: np.ndarray, y: np.ndarray, prior_sd: float | np.ndarray = 2.5,
                     prior_mean: float | np.ndarray = 0.0, tol: float = 1e-10, max_iter: int = 100) -> LaplaceResult:
    r"""MAP by Newton-Raphson (IRLS) and the Gaussian (Laplace) approximation.

    Newton step: :math:`\beta \leftarrow \beta + H^{-1}g`, gradient :math:`g = X^\top(y-\hat p) - (\beta-m)/s^2`,
    negative Hessian :math:`H = X^\top W X + \mathrm{diag}(1/s^2)`, :math:`W = \mathrm{diag}(\hat p(1-\hat p))`.
    Log evidence :math:`\approx \log p(y\mid\hat\beta) + \log p(\hat\beta) + \tfrac p2\log 2\pi - \tfrac12\log|H|`.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    p = X.shape[1]
    s2 = np.broadcast_to(np.asarray(prior_sd, dtype=float) ** 2, (p,))
    m = np.broadcast_to(np.asarray(prior_mean, dtype=float), (p,))
    beta = m.copy()
    it = 0
    for it in range(1, max_iter + 1):
        eta = X @ beta
        ph = special.expit(eta)
        g = X.T @ (y - ph) - (beta - m) / s2
        W = ph * (1.0 - ph)
        H = (X * W[:, None]).T @ X + np.diag(1.0 / s2)
        step = linalg.solve(H, g, assume_a="pos")
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    eta = X @ beta
    ph = special.expit(eta)
    W = ph * (1.0 - ph)
    H = (X * W[:, None]).T @ X + np.diag(1.0 / s2)
    cov = linalg.inv(H)
    ll = float(np.sum(y * eta - np.logaddexp(0.0, eta)))
    lprior = float(np.sum(-0.5 * np.log(2 * np.pi * s2) - 0.5 * (beta - m) ** 2 / s2))
    _, logdetH = np.linalg.slogdet(H)
    log_ev = ll + lprior + 0.5 * p * np.log(2 * np.pi) - 0.5 * logdetH
    return LaplaceResult(beta, (cov + cov.T) / 2.0, float(log_ev), it)
