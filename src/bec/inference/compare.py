r"""Bayesian model comparison.

**Evidence and Bayes factors.** The marginal likelihood :math:`p(y\mid M) = \int p(y\mid\theta,M)p(\theta\mid M)d\theta`
is the probability the model assigned to the data *before* seeing it. Posterior model odds = prior odds x Bayes
factor :math:`p(y\mid M_1)/p(y\mid M_2)`. The evidence automatically penalises flexibility (a model that spreads
its prior over many possible datasets gives each one less probability), but it is sensitive to vague priors:
widening a prior you barely use lowers the evidence. Closed forms exist for the conjugate models
(``conjugate.py``, ``regression.py``); the Laplace approximation covers smooth posteriors.

**Predictive accuracy.** Often the better question is "which model predicts new data best?" The expected log
pointwise predictive density, estimated by leave-one-out cross-validation, answers it without refitting:

* **WAIC** (Watanabe 2010): :math:`\widehat{\mathrm{elpd}} = \sum_i \log \frac1S\sum_s p(y_i\mid\theta_s) - \sum_i
  \mathrm{var}_s \log p(y_i\mid\theta_s)`.
* **PSIS-LOO** (Vehtari, Gelman & Gabry 2017; Vehtari et al. 2024): leaving out :math:`y_i` reweights posterior
  draws by :math:`r_s \propto 1/p(y_i\mid\theta_s)`. Raw importance weights can have infinite variance, so the
  largest ones are replaced by order statistics of a generalized Pareto distribution fitted to the tail
  (Zhang & Stephens 2009 estimator). The fitted shape :math:`\hat k` is a diagnostic: above 0.7 the estimate for
  that observation is unreliable.

For time-ordered forecasting we ultimately score models on *later* data (``bec.research``); LOO here is for
model checking within a training window.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import special

__all__ = ["bayes_factor", "posterior_model_probs", "waic", "psis_loo", "psis_smooth", "gpd_fit", "LooResult",
           "compare_elpd"]


def bayes_factor(log_evidence_1: float, log_evidence_2: float) -> float:
    return float(np.exp(log_evidence_1 - log_evidence_2))


def posterior_model_probs(log_evidences, prior_probs=None) -> np.ndarray:
    le = np.asarray(log_evidences, dtype=float)
    lp = np.log(np.full(le.size, 1.0 / le.size) if prior_probs is None else np.asarray(prior_probs, dtype=float))
    z = le + lp
    return np.exp(z - special.logsumexp(z))


@dataclass
class LooResult:
    elpd: float
    se: float
    p_eff: float
    pointwise: np.ndarray
    k_hat: np.ndarray | None = None

    @property
    def n_bad_k(self) -> int:
        return 0 if self.k_hat is None else int(np.sum(self.k_hat > 0.7))


def waic(loglik: np.ndarray) -> LooResult:
    """``loglik``: (draws, observations) matrix of log p(y_i | theta_s)."""
    ll = np.asarray(loglik, dtype=float)
    S = ll.shape[0]
    lppd_i = special.logsumexp(ll, axis=0) - np.log(S)
    p_i = ll.var(axis=0, ddof=1)
    elpd_i = lppd_i - p_i
    n = elpd_i.size
    return LooResult(float(elpd_i.sum()), float(np.sqrt(n * elpd_i.var(ddof=1))), float(p_i.sum()), elpd_i)


def gpd_fit(x: np.ndarray, prior_k_n: float = 10.0) -> tuple[float, float]:
    """Generalized Pareto fit to positive exceedances ``x`` (sorted ascending) by Zhang & Stephens (2009).

    The empirical-Bayes estimator integrates the profile likelihood of b = -k/sigma over a grid of candidate
    values; the shape is then shrunk slightly toward 0.5 (weakly informative prior, Vehtari et al. 2024).
    Returns (k, sigma).
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    m = 30 + int(np.sqrt(n))
    b = 1.0 - np.sqrt(m / (np.arange(1, m + 1, dtype=float) - 0.5))
    b /= 3.0 * x[int(n / 4 + 0.5) - 1]
    b += 1.0 / x[-1]
    k = np.mean(np.log1p(-b[:, None] * x[None, :]), axis=1)
    L = n * (np.log(-(b / k)) - k - 1.0)
    w = 1.0 / np.exp(L[None, :] - L[:, None]).sum(axis=1)
    keep = w >= 10 * np.finfo(float).eps
    w, b = w[keep], b[keep]
    w /= w.sum()
    b_post = float(np.sum(b * w))
    k_post = float(np.mean(np.log1p(-b_post * x)))
    sigma = -k_post / b_post
    k_post = (n * k_post + prior_k_n * 0.5) / (n + prior_k_n)
    return k_post, float(sigma)


def _gpd_quantile(p: np.ndarray, k: float, sigma: float) -> np.ndarray:
    if abs(k) < 1e-12:
        return -sigma * np.log1p(-p)
    return sigma * np.expm1(-k * np.log1p(-p)) / k


def psis_smooth(log_ratios: np.ndarray, r_eff: float = 1.0) -> tuple[np.ndarray, float]:
    """Pareto-smoothed, normalised log weights for one observation and the tail shape k-hat."""
    x = np.asarray(log_ratios, dtype=float).copy()
    S = x.size
    x -= x.max()
    # tail length M: floor(3 sqrt(S / r_eff)) for S r_eff > 225, else floor(S / 5) (current loo / ArviZ rule)
    m_tail = int(np.floor(3.0 * np.sqrt(S / r_eff))) if S * r_eff > 225 else int(np.floor(S / 5))
    order = np.argsort(x)
    cutoff = max(x[order[-m_tail - 1]], np.log(np.finfo(float).tiny))
    tail_idx = np.where(x > cutoff)[0]
    k = np.inf
    if tail_idx.size > 4:
        xt = x[tail_idx]
        o = np.argsort(xt)
        exceed = np.exp(xt[o]) - np.exp(cutoff)
        k, sigma = gpd_fit(exceed)
        if np.isfinite(k):
            probs = np.arange(0.5, tail_idx.size) / tail_idx.size
            smoothed = np.log(_gpd_quantile(probs, k, sigma) + np.exp(cutoff))
            x[tail_idx[o]] = smoothed
            x[x > 0] = 0.0
    x -= special.logsumexp(x)
    return x, float(k)


def psis_loo(loglik: np.ndarray, r_eff: float = 1.0) -> LooResult:
    """PSIS-LOO from a (draws, observations) log-likelihood matrix."""
    ll = np.asarray(loglik, dtype=float)
    S, n = ll.shape
    S_lppd = special.logsumexp(ll, axis=0) - np.log(S)
    elpd_i = np.empty(n)
    k_hat = np.empty(n)
    for i in range(n):
        lw, k = psis_smooth(-ll[:, i], r_eff)
        elpd_i[i] = special.logsumexp(lw + ll[:, i])
        k_hat[i] = k
    p_loo = float(S_lppd.sum() - elpd_i.sum())
    return LooResult(float(elpd_i.sum()), float(np.sqrt(n * elpd_i.var(ddof=1))), p_loo, elpd_i, k_hat)


def compare_elpd(a: LooResult, b: LooResult) -> dict[str, float]:
    """Difference in elpd (a - b) with the paired standard error of the pointwise differences."""
    d = a.pointwise - b.pointwise
    return {"elpd_diff": float(d.sum()), "se": float(np.sqrt(d.size * d.var(ddof=1)))}
