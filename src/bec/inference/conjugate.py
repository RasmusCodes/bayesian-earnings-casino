r"""Conjugate Bayesian updating, written out by hand.

Bayes' rule for a parameter :math:`\theta` and data :math:`x`:

.. math:: p(\theta \mid x) = \frac{p(x \mid \theta)\, p(\theta)}{p(x)}, \qquad p(x) = \int p(x \mid \theta) p(\theta)\, d\theta.

A prior is *conjugate* to a likelihood when the posterior stays in the prior's family. Then updating is
bookkeeping on a few numbers (the "sufficient statistics"), the posterior predictive and the evidence
:math:`p(x)` have closed forms, and every result can be checked exactly - which is why these models are
the first chapter of the tutorial (``docs/tutorial/02_conjugate_priors.md``) and the reference answers for
the MCMC samplers.

Families implemented (each with posterior, posterior predictive, credible intervals and log evidence):

* :class:`BetaBinomial` - beat/miss counts. Beta(a, b) prior on the beat probability.
* :class:`NormalKnownVariance` - a mean with known noise, e.g. a surprise measured with a known error.
* :class:`NormalInverseGamma` - unknown mean *and* variance (Student-t predictive).
* :class:`GammaPoisson` - counts per period, e.g. guidance changes per year.
* :class:`DirichletMultinomial` - categorical outcomes, e.g. guidance raised / maintained / lowered.

Every class is immutable: ``update`` returns a new posterior object, so a sequence of updates is a list
of objects you can plot (``history``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from scipy import special, stats

from .intervals import hpd_of_distribution

__all__ = [
    "BetaBinomial",
    "NormalKnownVariance",
    "NormalInverseGamma",
    "GammaPoisson",
    "DirichletMultinomial",
]

LOG_2PI = float(np.log(2.0 * np.pi))


def _positive(name: str, value: float) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")
    return value


def _interval(dist, level: float, kind: str) -> tuple[float, float]:
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1)")
    if kind == "equal":
        tail = (1.0 - level) / 2.0
        return float(dist.ppf(tail)), float(dist.ppf(1.0 - tail))
    if kind == "hpd":
        return hpd_of_distribution(dist, level)
    raise ValueError("kind must be 'equal' or 'hpd'")


# --------------------------------------------------------------------------------------------------- Beta-Binomial
@dataclass(frozen=True)
class BetaBinomial:
    r"""Beta prior on a probability :math:`p`, Binomial / Bernoulli data.

    Prior :math:`p \sim \mathrm{Beta}(\alpha, \beta)`, density :math:`\propto p^{\alpha-1}(1-p)^{\beta-1}`.
    After :math:`k` successes in :math:`n` trials the likelihood is :math:`\propto p^k (1-p)^{n-k}`, so

    .. math:: p \mid k, n \sim \mathrm{Beta}(\alpha + k,\; \beta + n - k).

    The prior acts like :math:`\alpha + \beta` earlier observations, :math:`\alpha` of them successes.
    Posterior mean :math:`(\alpha + k)/(\alpha + \beta + n)` is a weighted average of the prior mean and the
    observed frequency, with weight :math:`n/(\alpha+\beta+n)` on the data.
    """

    alpha: float = 1.0
    beta: float = 1.0

    def __post_init__(self) -> None:
        _positive("alpha", self.alpha)
        _positive("beta", self.beta)

    # ---- updating
    def update(self, successes: float, trials: float) -> "BetaBinomial":
        k, n = float(successes), float(trials)
        if n < 0 or k < 0 or k > n:
            raise ValueError("need 0 <= successes <= trials")
        return BetaBinomial(self.alpha + k, self.beta + n - k)

    def update_outcomes(self, outcomes: Iterable[int | bool]) -> "BetaBinomial":
        x = np.asarray(list(outcomes), dtype=float)
        if x.size and not np.all((x == 0) | (x == 1)):
            raise ValueError("outcomes must be 0/1")
        return self.update(x.sum(), x.size)

    def history(self, outcomes: Sequence[int | bool]) -> list["BetaBinomial"]:
        """Posterior after each observation (element 0 is the prior) - for plots of learning over time."""
        out = [self]
        cur = self
        for o in outcomes:
            cur = cur.update(int(bool(o)), 1)
            out.append(cur)
        return out

    # ---- summaries
    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def var(self) -> float:
        s = self.alpha + self.beta
        return self.alpha * self.beta / (s * s * (s + 1.0))

    @property
    def mode(self) -> float:
        if self.alpha > 1 and self.beta > 1:
            return (self.alpha - 1.0) / (self.alpha + self.beta - 2.0)
        return float("nan")

    @property
    def pseudo_count(self) -> float:
        """How many observations the distribution is "worth": alpha + beta."""
        return self.alpha + self.beta

    def dist(self):
        return stats.beta(self.alpha, self.beta)

    def interval(self, level: float = 0.95, kind: str = "equal") -> tuple[float, float]:
        return _interval(self.dist(), level, kind)

    def sample(self, size: int, rng: np.random.Generator) -> np.ndarray:
        return rng.beta(self.alpha, self.beta, size=size)

    # ---- prediction and evidence
    def prob_success(self) -> float:
        r"""Posterior predictive probability that the next trial succeeds: :math:`E[p] = \alpha/(\alpha+\beta)`."""
        return self.mean

    def predictive_logpmf(self, k: np.ndarray | int, n: int) -> np.ndarray:
        r"""Beta-binomial: :math:`P(k \mid n) = \binom{n}{k} B(\alpha+k, \beta+n-k) / B(\alpha, \beta)`."""
        k = np.asarray(k, dtype=float)
        return (special.gammaln(n + 1) - special.gammaln(k + 1) - special.gammaln(n - k + 1)
                + special.betaln(self.alpha + k, self.beta + n - k) - special.betaln(self.alpha, self.beta))

    def predictive_pmf(self, k: np.ndarray | int, n: int) -> np.ndarray:
        return np.exp(self.predictive_logpmf(k, n))

    def log_marginal_likelihood(self, successes: float, trials: float, ordered: bool = False) -> float:
        r"""Log evidence :math:`\log p(k \mid n)` under this prior.

        ``ordered=True`` gives the probability of the particular 0/1 sequence (no binomial coefficient), which is
        what you compare across models that see the same sequence.
        """
        k, n = float(successes), float(trials)
        val = special.betaln(self.alpha + k, self.beta + n - k) - special.betaln(self.alpha, self.beta)
        if not ordered:
            val += special.gammaln(n + 1) - special.gammaln(k + 1) - special.gammaln(n - k + 1)
        return float(val)


# --------------------------------------------------------------------------------------------- Normal, known noise
@dataclass(frozen=True)
class NormalKnownVariance:
    r"""Normal prior on a mean, Normal data with known standard deviation ``sigma``.

    Prior :math:`\mu \sim N(m_0, s_0^2)`; data :math:`x_i \mid \mu \sim N(\mu, \sigma^2)`. Completing the square:

    .. math:: \frac{1}{s_n^2} = \frac{1}{s_0^2} + \frac{n}{\sigma^2}, \qquad
              m_n = s_n^2\Big(\frac{m_0}{s_0^2} + \frac{\sum_i x_i}{\sigma^2}\Big).

    Precisions add; the posterior mean is the precision-weighted average of the prior mean and the sample mean.
    """

    mean: float
    sd: float
    sigma: float

    def __post_init__(self) -> None:
        _positive("sd", self.sd)
        _positive("sigma", self.sigma)

    @property
    def precision(self) -> float:
        return 1.0 / (self.sd * self.sd)

    def update(self, x: Iterable[float]) -> "NormalKnownVariance":
        x = np.asarray(list(x) if not isinstance(x, np.ndarray) else x, dtype=float).ravel()
        prec = self.precision + x.size / self.sigma ** 2
        var = 1.0 / prec
        m = var * (self.mean * self.precision + x.sum() / self.sigma ** 2)
        return NormalKnownVariance(float(m), float(np.sqrt(var)), self.sigma)

    def update_measurement(self, z: float, noise_sd: float) -> "NormalKnownVariance":
        """One observation with its own noise level (e.g. a guidance midpoint with a known error spread)."""
        _positive("noise_sd", noise_sd)
        prec = self.precision + 1.0 / noise_sd ** 2
        var = 1.0 / prec
        m = var * (self.mean * self.precision + z / noise_sd ** 2)
        return NormalKnownVariance(float(m), float(np.sqrt(var)), self.sigma)

    def history(self, x: Sequence[float]) -> list["NormalKnownVariance"]:
        out, cur = [self], self
        for xi in x:
            cur = cur.update([xi])
            out.append(cur)
        return out

    def dist(self):
        return stats.norm(self.mean, self.sd)

    def predictive(self):
        r"""Next observation: :math:`N(m_n, s_n^2 + \sigma^2)` - parameter uncertainty plus noise."""
        return stats.norm(self.mean, float(np.sqrt(self.sd ** 2 + self.sigma ** 2)))

    def interval(self, level: float = 0.95, kind: str = "equal") -> tuple[float, float]:
        return _interval(self.dist(), level, kind)

    def log_marginal_likelihood(self, x: Iterable[float]) -> float:
        r"""Closed form of :math:`x \sim N(m_0 \mathbf 1, \sigma^2 I + s_0^2 \mathbf 1 \mathbf 1^\top)`.

        With :math:`S = \sum (x_i-\bar x)^2`:
        :math:`\log p(x) = -\tfrac n2 \log 2\pi - (n-1)\log\sigma - \tfrac12\log(\sigma^2+n s_0^2)
        - \frac{S}{2\sigma^2} - \frac{n(\bar x-m_0)^2}{2(\sigma^2+n s_0^2)}`.
        """
        x = np.asarray(list(x) if not isinstance(x, np.ndarray) else x, dtype=float).ravel()
        n = x.size
        if n == 0:
            return 0.0
        xbar = x.mean()
        S = float(((x - xbar) ** 2).sum())
        s2, t2 = self.sigma ** 2, self.sd ** 2
        return float(-0.5 * n * LOG_2PI - (n - 1) * np.log(self.sigma) - 0.5 * np.log(s2 + n * t2)
                     - S / (2 * s2) - n * (xbar - self.mean) ** 2 / (2 * (s2 + n * t2)))


# ------------------------------------------------------------------------------------------ Normal-Inverse-Gamma
@dataclass(frozen=True)
class NormalInverseGamma:
    r"""Unknown mean and variance: :math:`\mu \mid \sigma^2 \sim N(m, \sigma^2/\kappa)`, :math:`\sigma^2 \sim \mathrm{IG}(a, b)`.

    :math:`\kappa` is the prior's worth in observations for the mean, :math:`2a` its worth for the variance and
    :math:`b/a` its guess of :math:`\sigma^2`. With :math:`n` points, mean :math:`\bar x` and
    :math:`S=\sum(x_i-\bar x)^2`:

    .. math::
        \kappa_n = \kappa + n,\quad m_n = \frac{\kappa m + n\bar x}{\kappa_n},\quad a_n = a + \frac n2,\quad
        b_n = b + \frac S2 + \frac{\kappa n (\bar x - m)^2}{2\kappa_n}.

    Integrating out :math:`\sigma^2` gives Student-t distributions: the mean is
    :math:`t_{2a_n}(m_n, b_n/(a_n\kappa_n))` and the next observation is
    :math:`t_{2a_n}(m_n, b_n(\kappa_n+1)/(a_n\kappa_n))` (second argument = squared scale).
    """

    m: float = 0.0
    kappa: float = 1.0
    a: float = 1.0
    b: float = 1.0

    def __post_init__(self) -> None:
        _positive("kappa", self.kappa)
        _positive("a", self.a)
        _positive("b", self.b)

    def update(self, x: Iterable[float]) -> "NormalInverseGamma":
        x = np.asarray(list(x) if not isinstance(x, np.ndarray) else x, dtype=float).ravel()
        n = x.size
        if n == 0:
            return self
        xbar = float(x.mean())
        S = float(((x - xbar) ** 2).sum())
        kn = self.kappa + n
        mn = (self.kappa * self.m + n * xbar) / kn
        an = self.a + n / 2.0
        bn = self.b + S / 2.0 + self.kappa * n * (xbar - self.m) ** 2 / (2.0 * kn)
        return NormalInverseGamma(mn, kn, an, bn)

    def history(self, x: Sequence[float]) -> list["NormalInverseGamma"]:
        out, cur = [self], self
        for xi in x:
            cur = cur.update([xi])
            out.append(cur)
        return out

    @property
    def sigma2_mean(self) -> float:
        return self.b / (self.a - 1.0) if self.a > 1 else float("inf")

    def mean_dist(self):
        """Marginal posterior of the mean (Student-t)."""
        return stats.t(df=2 * self.a, loc=self.m, scale=float(np.sqrt(self.b / (self.a * self.kappa))))

    def sigma2_dist(self):
        return stats.invgamma(self.a, scale=self.b)

    def predictive(self):
        """Posterior predictive of one new observation (Student-t)."""
        return stats.t(df=2 * self.a, loc=self.m,
                       scale=float(np.sqrt(self.b * (self.kappa + 1.0) / (self.a * self.kappa))))

    def interval(self, level: float = 0.95, kind: str = "equal") -> tuple[float, float]:
        return _interval(self.mean_dist(), level, kind)

    def sample(self, size: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Joint draws (mu, sigma2): sigma2 = b / Gamma(a, 1), then mu ~ N(m, sigma2 / kappa)."""
        sigma2 = self.b / rng.gamma(self.a, 1.0, size=size)
        mu = rng.normal(self.m, np.sqrt(sigma2 / self.kappa))
        return mu, sigma2

    def log_marginal_likelihood(self, x: Iterable[float]) -> float:
        r""":math:`\log p(x) = \log\Gamma(a_n)-\log\Gamma(a) + a\log b - a_n\log b_n + \tfrac12\log(\kappa/\kappa_n) - \tfrac n2\log 2\pi`."""
        x = np.asarray(list(x) if not isinstance(x, np.ndarray) else x, dtype=float).ravel()
        post = self.update(x)
        n = x.size
        return float(special.gammaln(post.a) - special.gammaln(self.a) + self.a * np.log(self.b)
                     - post.a * np.log(post.b) + 0.5 * np.log(self.kappa / post.kappa) - 0.5 * n * LOG_2PI)


# --------------------------------------------------------------------------------------------------- Gamma-Poisson
@dataclass(frozen=True)
class GammaPoisson:
    r"""Rate :math:`\lambda \sim \mathrm{Gamma}(a, \text{rate}=b)`; counts :math:`x_i \sim \mathrm{Poisson}(\lambda)`.

    Posterior :math:`\mathrm{Gamma}(a + \sum x_i, b + n)`; the next count is negative binomial with
    :math:`r = a_n` and success probability :math:`b_n/(b_n+1)`.
    """

    a: float = 1.0
    b: float = 1.0

    def __post_init__(self) -> None:
        _positive("a", self.a)
        _positive("b", self.b)

    def update(self, counts: Iterable[int]) -> "GammaPoisson":
        x = np.asarray(list(counts) if not isinstance(counts, np.ndarray) else counts, dtype=float).ravel()
        if np.any(x < 0):
            raise ValueError("counts must be non-negative")
        return GammaPoisson(self.a + x.sum(), self.b + x.size)

    @property
    def mean(self) -> float:
        return self.a / self.b

    def dist(self):
        return stats.gamma(self.a, scale=1.0 / self.b)

    def predictive(self):
        return stats.nbinom(self.a, self.b / (self.b + 1.0))

    def interval(self, level: float = 0.95, kind: str = "equal") -> tuple[float, float]:
        return _interval(self.dist(), level, kind)

    def log_marginal_likelihood(self, counts: Iterable[int]) -> float:
        x = np.asarray(list(counts) if not isinstance(counts, np.ndarray) else counts, dtype=float).ravel()
        n, s = x.size, x.sum()
        return float(special.gammaln(self.a + s) - special.gammaln(self.a) + self.a * np.log(self.b)
                     - (self.a + s) * np.log(self.b + n) - special.gammaln(x + 1).sum())


# -------------------------------------------------------------------------------------------- Dirichlet-Multinomial
@dataclass(frozen=True)
class DirichletMultinomial:
    r"""Probabilities of K categories :math:`\pi \sim \mathrm{Dir}(\alpha)`; counts :math:`c \sim \mathrm{Mult}(n, \pi)`.

    Posterior :math:`\mathrm{Dir}(\alpha + c)`; the next draw falls in category :math:`j` with probability
    :math:`(\alpha_j + c_j)/(\sum\alpha + n)`.
    """

    alpha: tuple[float, ...]
    labels: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        a = np.asarray(self.alpha, dtype=float)
        if a.ndim != 1 or a.size < 2 or np.any(a <= 0) or not np.all(np.isfinite(a)):
            raise ValueError("alpha must be a vector of >= 2 positive numbers")
        if self.labels is not None and len(self.labels) != a.size:
            raise ValueError("labels must match alpha")

    @property
    def a(self) -> np.ndarray:
        return np.asarray(self.alpha, dtype=float)

    def update(self, counts: Sequence[float]) -> "DirichletMultinomial":
        c = np.asarray(counts, dtype=float)
        if c.shape != self.a.shape or np.any(c < 0):
            raise ValueError("counts must be non-negative and match alpha")
        return DirichletMultinomial(tuple(float(v) for v in self.a + c), self.labels)

    @property
    def mean(self) -> np.ndarray:
        return self.a / self.a.sum()

    def marginal(self, j: int):
        """Marginal of one probability: Beta(alpha_j, sum(alpha) - alpha_j)."""
        return stats.beta(self.a[j], self.a.sum() - self.a[j])

    def sample(self, size: int, rng: np.random.Generator) -> np.ndarray:
        return rng.dirichlet(self.a, size=size)

    def log_marginal_likelihood(self, counts: Sequence[float], ordered: bool = False) -> float:
        c = np.asarray(counts, dtype=float)
        A, n = self.a.sum(), c.sum()
        val = special.gammaln(A) - special.gammaln(A + n) + (special.gammaln(self.a + c) - special.gammaln(self.a)).sum()
        if not ordered:
            val += special.gammaln(n + 1) - special.gammaln(c + 1).sum()
        return float(val)
