r"""Credible intervals.

A :math:`100\gamma\%` credible interval :math:`[l, u]` holds posterior probability :math:`\gamma`:
:math:`P(l \le \theta \le u \mid x) = \gamma`. Two standard choices:

* **equal-tailed**: cut :math:`(1-\gamma)/2` from each tail (quantiles). Invariant to monotone transforms
  (the interval for :math:`\log\theta` maps to the interval for :math:`\theta`).
* **highest posterior density (HPD)**: the *shortest* interval with probability :math:`\gamma`; for a unimodal
  density every point inside has higher density than every point outside. Not transform-invariant.

From samples, the HPD interval is the shortest window that contains :math:`\lceil\gamma n\rceil` of the sorted
draws (Chen & Shao 1999). From a distribution we minimise :math:`F^{-1}(p+\gamma) - F^{-1}(p)` over the lower
tail mass :math:`p \in [0, 1-\gamma]`.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize

__all__ = ["equal_tailed", "hpd_from_samples", "hpd_of_distribution", "coverage"]


def equal_tailed(samples: np.ndarray, level: float = 0.95, axis: int = 0) -> np.ndarray:
    """Equal-tailed interval from draws; returns an array with a leading axis of length 2 (lower, upper)."""
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1)")
    tail = (1.0 - level) / 2.0
    return np.quantile(np.asarray(samples, dtype=float), [tail, 1.0 - tail], axis=axis)


def hpd_from_samples(samples: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Shortest interval containing ``ceil(level * n)`` sorted draws (unimodal posteriors)."""
    x = np.sort(np.asarray(samples, dtype=float).ravel())
    n = x.size
    if n < 2:
        raise ValueError("need at least two samples")
    m = int(np.ceil(level * n))
    m = min(max(m, 1), n)
    widths = x[m - 1:] - x[: n - m + 1]
    i = int(np.argmin(widths))
    return float(x[i]), float(x[i + m - 1])


def hpd_of_distribution(dist, level: float = 0.95) -> tuple[float, float]:
    """HPD interval of a frozen scipy distribution with a unimodal density."""
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1)")

    def width(p: float) -> float:
        return float(dist.ppf(p + level) - dist.ppf(p))

    eps = 1e-12
    res = optimize.minimize_scalar(width, bounds=(eps, 1.0 - level - eps), method="bounded",
                                   options={"xatol": 1e-10})
    p = float(res.x)
    # boundary solutions (e.g. a Beta density that is monotone): compare with the edges explicitly
    cands = [(width(p), p), (width(eps), eps), (width(1.0 - level - eps), 1.0 - level - eps)]
    _, p = min(cands)
    return float(dist.ppf(p)), float(dist.ppf(p + level))


def coverage(lower: np.ndarray, upper: np.ndarray, truth: np.ndarray) -> float:
    """Share of cases where the truth falls inside [lower, upper] - the frequentist check of a credible interval."""
    lower, upper, truth = (np.asarray(v, dtype=float) for v in (lower, upper, truth))
    return float(np.mean((truth >= lower) & (truth <= upper)))
