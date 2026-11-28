r"""Monte Carlo simulation and correlated assumptions.

**Monte Carlo.** To estimate :math:`\mu = E[f(X)]`, draw :math:`X_1..X_n` and average:
:math:`\hat\mu = \frac1n\sum f(X_i)`. By the law of large numbers :math:`\hat\mu \to \mu`; by the CLT its standard
error is :math:`\sigma_f/\sqrt n` - halving the error costs four times the draws, whatever the dimension.
A probability is the mean of an indicator: :math:`P(\text{beat}) = E[\mathbf 1\{\text{actual} > \text{consensus}\}]`,
with standard error :math:`\sqrt{p(1-p)/n}` (0.5 percentage points at :math:`p=0.5, n=10{,}000`).

**Variance reduction.** *Antithetic* pairs :math:`(Z, -Z)` cancel odd-order noise; a *control variate* :math:`C`
with known mean subtracts the part of :math:`f` that :math:`C` explains:
:math:`\hat\mu_{cv} = \overline{f} - \beta(\overline C - E C)`, optimal :math:`\beta = \mathrm{cov}(f,C)/\mathrm{var}(C)`.
*Importance sampling* draws from :math:`q` and reweights by :math:`w = p/q`; its effective sample size is
:math:`(\sum w)^2/\sum w^2`.

**Correlated assumptions.** Drivers of a quarter are not independent (a weak quarter usually brings both lower
revenue and lower margins). With a correlation matrix :math:`R = LL^\top` (Cholesky), :math:`Z = L\varepsilon`
with :math:`\varepsilon \sim N(0, I)` has correlation :math:`R`. A *Gaussian copula* then maps each
:math:`Z_j` through :math:`\Phi` to a uniform and through any marginal quantile function :math:`F_j^{-1}`, so each
driver keeps its own distribution while the dependence comes from :math:`R`. Rank (Spearman) correlations survive
the marginal maps; for a Gaussian copula :math:`\rho_S = \tfrac6\pi\arcsin(\rho/2)`.

User-specified correlation matrices are often not positive semi-definite; :func:`nearest_correlation` repairs them
with Higham's (2002) alternating projections.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from scipy import stats

__all__ = [
    "MCEstimate", "mc_mean", "mc_probability", "antithetic_normals", "control_variate", "importance_weights",
    "nearest_correlation", "cholesky_psd", "correlated_normals", "spearman_to_pearson", "pearson_to_spearman",
    "gaussian_copula", "empirical_ppf",
]


@dataclass(frozen=True)
class MCEstimate:
    mean: float
    se: float
    n: int

    def ci(self, level: float = 0.95) -> tuple[float, float]:
        z = stats.norm.ppf(0.5 + level / 2.0)
        return self.mean - z * self.se, self.mean + z * self.se


def mc_mean(values: np.ndarray) -> MCEstimate:
    v = np.asarray(values, dtype=float).ravel()
    n = v.size
    if n < 2:
        raise ValueError("need at least two draws")
    return MCEstimate(float(v.mean()), float(v.std(ddof=1) / np.sqrt(n)), n)


def mc_probability(indicator: np.ndarray) -> MCEstimate:
    v = np.asarray(indicator, dtype=float).ravel()
    p = float(v.mean())
    return MCEstimate(p, float(np.sqrt(max(p * (1 - p), 0.0) / v.size)), v.size)


def antithetic_normals(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """n x d standard normals arranged as antithetic pairs (rows i and i + n/2 are negatives)."""
    half = (n + 1) // 2
    z = rng.standard_normal((half, d))
    return np.vstack([z, -z])[:n]


def control_variate(f: np.ndarray, c: np.ndarray, c_mean: float) -> tuple[MCEstimate, float]:
    """Control-variate estimate of E[f] using C with known mean; returns (estimate, beta)."""
    f = np.asarray(f, dtype=float)
    c = np.asarray(c, dtype=float)
    cov = np.cov(f, c, ddof=1)
    beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else 0.0
    adj = f - beta * (c - c_mean)
    return mc_mean(adj), float(beta)


def importance_weights(log_target: np.ndarray, log_proposal: np.ndarray) -> tuple[np.ndarray, float]:
    """Self-normalised importance weights (log-sum-exp stable) and their effective sample size."""
    lw = np.asarray(log_target, dtype=float) - np.asarray(log_proposal, dtype=float)
    lw = lw - lw.max()
    w = np.exp(lw)
    w /= w.sum()
    return w, float(1.0 / np.sum(w * w))


# ------------------------------------------------------------------------------------------- correlation matrices
def nearest_correlation(A: np.ndarray, tol: float = 1e-10, max_iter: int = 500) -> np.ndarray:
    """Nearest correlation matrix in the Frobenius norm (Higham 2002, with Dykstra's correction).

    Alternates projections onto (1) the positive semi-definite cone - clip negative eigenvalues - and (2) the set
    of symmetric matrices with unit diagonal.
    """
    A = np.asarray(A, dtype=float)
    A = (A + A.T) / 2.0
    Y = A.copy()
    dS = np.zeros_like(A)
    for _ in range(max_iter):
        R = Y - dS
        w, V = np.linalg.eigh(R)
        X = (V * np.clip(w, 0.0, None)) @ V.T
        dS = X - R
        Y_new = X.copy()
        np.fill_diagonal(Y_new, 1.0)
        if np.linalg.norm(Y_new - Y, "fro") / max(np.linalg.norm(Y, "fro"), 1e-300) < tol:
            Y = Y_new
            break
        Y = Y_new
    # tiny negative eigenvalues can survive the final diagonal reset: nudge them away
    w, V = np.linalg.eigh(Y)
    if w.min() < 0:
        Y = (V * np.clip(w, 1e-12, None)) @ V.T
        d = np.sqrt(np.diag(Y))
        Y = Y / np.outer(d, d)
    return (Y + Y.T) / 2.0


def cholesky_psd(S: np.ndarray, jitter: float = 1e-12, max_tries: int = 8) -> np.ndarray:
    """Lower Cholesky factor, adding diagonal jitter if the matrix is only semi-definite numerically."""
    S = np.asarray(S, dtype=float)
    eps = 0.0
    for _ in range(max_tries):
        try:
            return np.linalg.cholesky(S + eps * np.eye(S.shape[0]))
        except np.linalg.LinAlgError:
            eps = jitter if eps == 0.0 else eps * 10.0
    raise np.linalg.LinAlgError("matrix is not positive semi-definite")


def correlated_normals(n: int, corr: np.ndarray, rng: np.random.Generator, eps: np.ndarray | None = None) -> np.ndarray:
    """n draws of N(0, corr): Z = eps L^T, where corr = L L^T."""
    corr = np.asarray(corr, dtype=float)
    L = cholesky_psd(corr)
    if eps is None:
        eps = rng.standard_normal((n, corr.shape[0]))
    return eps @ L.T


def spearman_to_pearson(rho_s):
    """Gaussian-copula correlation that produces Spearman rank correlation rho_s."""
    return 2.0 * np.sin(np.pi * np.asarray(rho_s, dtype=float) / 6.0)


def pearson_to_spearman(rho):
    return 6.0 / np.pi * np.arcsin(np.asarray(rho, dtype=float) / 2.0)


def empirical_ppf(draws: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Quantile function of a sample (linear interpolation) - lets posterior-predictive draws act as a marginal."""
    x = np.sort(np.asarray(draws, dtype=float).ravel())
    p = (np.arange(x.size) + 0.5) / x.size

    def ppf(u):
        return np.interp(np.asarray(u, dtype=float), p, x)

    return ppf


def gaussian_copula(n: int, corr: np.ndarray, marginals: Sequence, rng: np.random.Generator,
                    copula: str = "gaussian", df: float = 5.0, antithetic: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Correlated draws with arbitrary marginals.

    ``marginals`` holds, per variable, a frozen scipy distribution (anything with ``ppf``) or a callable u -> x.
    ``copula='t'`` uses a Student-t copula (joint tail dependence: bad outcomes cluster more than in a Gaussian
    copula with the same correlation). Returns (X, U): values and the underlying uniforms.
    """
    corr = np.asarray(corr, dtype=float)
    d = corr.shape[0]
    if len(marginals) != d:
        raise ValueError("one marginal per variable")
    eps = antithetic_normals(n, d, rng) if antithetic else rng.standard_normal((n, d))
    z = correlated_normals(n, corr, rng, eps=eps)
    if copula == "gaussian":
        u = stats.norm.cdf(z)
    elif copula == "t":
        w = rng.chisquare(df, size=(n, 1)) / df
        u = stats.t.cdf(z / np.sqrt(w), df)
    else:
        raise ValueError("copula must be 'gaussian' or 't'")
    u = np.clip(u, 1e-12, 1 - 1e-12)
    X = np.empty_like(u)
    for j, m in enumerate(marginals):
        X[:, j] = m.ppf(u[:, j]) if hasattr(m, "ppf") else m(u[:, j])
    return X, u
