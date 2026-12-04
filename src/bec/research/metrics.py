r"""Scoring rules, calibration and the statistics used to compare forecasters.

**Proper scoring rules** reward honest probabilities: the expected score is optimised by reporting your true belief.

* Log loss :math:`-[y\log p + (1-y)\log(1-p)]` - punishes confident mistakes without bound.
* Brier score :math:`(p-y)^2`, with Murphy's decomposition
  :math:`\text{BS} = \underbrace{\overline{(\bar p_k - \bar o_k)^2}}_{\text{reliability}} -
  \underbrace{\overline{(\bar o_k - \bar o)^2}}_{\text{resolution}} + \underbrace{\bar o(1-\bar o)}_{\text{uncertainty}}`
  over forecast bins *k*: calibration error minus discrimination plus the base-rate difficulty.
* CRPS for a predictive CDF *F* and outcome *y*: :math:`\int (F(x) - \mathbf 1\{x\ge y\})^2dx =
  E|X-y| - \tfrac12E|X-X'|`, in the units of *y*; it rewards both sharpness and calibration and reduces to
  absolute error for a point forecast. Closed forms for normal and Student-t; sample-based otherwise.

**Calibration**: of all events forecast at 70%, about 70% should happen. Checked with reliability tables, the
expected calibration error, and the calibration slope/intercept from regressing outcomes on logit(p) (slope < 1:
forecasts too extreme; > 1: too timid). For continuous forecasts, the probability integral transform
:math:`u = F(y)` is uniform when the forecaster is calibrated.

**Comparisons** use per-event score differences. Events in the same week share market news, so resampling is done
in weekly blocks; time-series of strategy returns use Newey-West standard errors.
"""
from __future__ import annotations

import numpy as np
from scipy import special, stats

__all__ = ["log_loss", "brier", "murphy", "reliability_table", "ece", "calibration_slope", "auc", "crps_normal",
           "crps_t", "crps_sample", "pit_ks", "block_bootstrap", "newey_west_t", "holm", "summarize_binary",
           "summarize_continuous", "log_loss_multi", "brier_multi", "summarize_multiclass"]

EPS = 1e-6


def log_loss(y, p) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log1p(-p))


def brier(y, p) -> np.ndarray:
    return (np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2


def _bins(p: np.ndarray, n_bins: int) -> np.ndarray:
    """Equal-count bins by forecast rank (ties broken by order)."""
    order = np.argsort(p, kind="stable")
    b = np.empty(p.size, dtype=int)
    b[order] = np.minimum((np.arange(p.size) * n_bins) // p.size, n_bins - 1)
    return b


def reliability_table(y, p, n_bins: int = 10) -> list[dict]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    b = _bins(p, n_bins)
    rows = []
    z = 1.96
    for k in range(n_bins):
        m = b == k
        n = int(m.sum())
        if n == 0:
            continue
        o = float(y[m].mean())
        # Wilson interval for the observed frequency
        den = 1 + z * z / n
        centre = (o + z * z / (2 * n)) / den
        half = z * np.sqrt(o * (1 - o) / n + z * z / (4 * n * n)) / den
        rows.append({"bin": k, "n": n, "p_mean": float(p[m].mean()), "obs_rate": o,
                     "obs_lo": float(centre - half), "obs_hi": float(centre + half)})
    return rows


def murphy(y, p, n_bins: int = 10) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    b = _bins(p, n_bins)
    obar = y.mean()
    rel = res = 0.0
    for k in range(n_bins):
        m = b == k
        if not m.any():
            continue
        w = m.mean()
        rel += w * (p[m].mean() - y[m].mean()) ** 2
        res += w * (y[m].mean() - obar) ** 2
    return {"brier": float(brier(y, p).mean()), "reliability": float(rel), "resolution": float(res),
            "uncertainty": float(obar * (1 - obar))}


def ece(y, p, n_bins: int = 10) -> float:
    rt = reliability_table(y, p, n_bins)
    n = sum(r["n"] for r in rt)
    return float(sum(r["n"] / n * abs(r["p_mean"] - r["obs_rate"]) for r in rt))


def calibration_slope(y, p, max_iter: int = 50) -> dict[str, float]:
    """Logistic recalibration y ~ a + b * logit(p) by Newton's method, with standard errors."""
    y = np.asarray(y, dtype=float)
    x = special.logit(np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS))
    if np.ptp(x) < 1e-12:                       # a constant forecast has no slope to estimate
        a = float(special.logit(np.clip(y.mean(), EPS, 1 - EPS)) - x[0])
        return {"intercept": a, "slope": float("nan"), "slope_se": float("nan"), "slope_lo": float("nan"),
                "slope_hi": float("nan")}
    X = np.column_stack([np.ones_like(x), x])
    beta = np.array([0.0, 1.0])
    for _ in range(max_iter):
        mu = special.expit(X @ beta)
        W = mu * (1 - mu)
        H = (X * W[:, None]).T @ X
        step = np.linalg.solve(H, X.T @ (y - mu))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    mu = special.expit(X @ beta)
    cov = np.linalg.inv((X * (mu * (1 - mu))[:, None]).T @ X)
    se = np.sqrt(np.diag(cov))
    return {"intercept": float(beta[0]), "slope": float(beta[1]), "slope_se": float(se[1]),
            "slope_lo": float(beta[1] - 1.96 * se[1]), "slope_hi": float(beta[1] + 1.96 * se[1])}


def auc(y, p) -> float:
    """Area under the ROC curve via the Mann-Whitney rank statistic (average ranks for ties)."""
    y = np.asarray(y, dtype=float)
    r = stats.rankdata(np.asarray(p, dtype=float))
    n1 = y.sum()
    n0 = y.size - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def crps_normal(y, mu, sigma) -> np.ndarray:
    z = (np.asarray(y, float) - mu) / sigma
    return sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / np.sqrt(np.pi))


def crps_t(y, mu, sigma, nu) -> np.ndarray:
    r"""Closed-form CRPS of a location-scale Student-t (nu > 1), e.g. Jordan, Krueger & Lerch (2019)."""
    nu = np.asarray(nu, dtype=float)
    z = (np.asarray(y, float) - mu) / sigma
    F = stats.t.cdf(z, nu)
    f = stats.t.pdf(z, nu)
    term = 2 * np.sqrt(nu) / (nu - 1) * np.exp(special.betaln(0.5, nu - 0.5) - 2 * special.betaln(0.5, nu / 2))
    return sigma * (z * (2 * F - 1) + 2 * f * (nu + z * z) / (nu - 1) - term)


def crps_sample(y: float, draws: np.ndarray) -> float:
    """E|X - y| - 0.5 E|X - X'| with the O(m log m) sorted-sample formula for the second term."""
    x = np.sort(np.asarray(draws, dtype=float))
    m = x.size
    e1 = np.mean(np.abs(x - y))
    e2 = 2.0 * np.sum((2 * np.arange(1, m + 1) - m - 1) * x) / (m * m)
    return float(e1 - 0.5 * e2)


def pit_ks(u) -> float:
    """Kolmogorov-Smirnov distance of PIT values from uniform."""
    return float(stats.kstest(np.asarray(u, dtype=float), "uniform").statistic)


def block_bootstrap(d, blocks, n_boot: int = 2000, seed: int = 0, stat=np.mean) -> dict[str, float]:
    """Resample whole blocks (e.g. calendar weeks) with replacement; returns the statistic, its 95% interval, the
    one-sided 95% upper bound and the share of resamples >= 0 (one-sided p-value for 'stat < 0')."""
    d = np.asarray(d, dtype=float)
    blocks = np.asarray(blocks)
    uniq, inv = np.unique(blocks, return_inverse=True)
    sums = np.bincount(inv, weights=d, minlength=uniq.size)
    counts = np.bincount(inv, minlength=uniq.size)
    rng = np.random.default_rng(seed)
    B = uniq.size
    draws = rng.integers(0, B, size=(n_boot, B))
    if stat is np.mean:
        boots = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
        est = float(d.mean())
    else:
        idx = [np.flatnonzero(inv == k) for k in range(B)]
        boots = np.array([stat(d[np.concatenate([idx[k] for k in row])]) for row in draws])
        est = float(stat(d))
    return {"estimate": est, "lo": float(np.quantile(boots, 0.025)), "hi": float(np.quantile(boots, 0.975)),
            "upper_95": float(np.quantile(boots, 0.95)), "lower_95": float(np.quantile(boots, 0.05)),
            "p_ge_0": float(np.mean(boots >= 0)), "p_le_0": float(np.mean(boots <= 0)), "n_blocks": int(B)}


def newey_west_t(x, lags: int = 5) -> dict[str, float]:
    x = np.asarray(x, dtype=float)
    n = x.size
    mu = x.mean()
    e = x - mu
    lrv = e @ e / n
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        lrv += 2 * w * (e[l:] @ e[:-l]) / n
    se = np.sqrt(lrv / n)
    t = mu / se if se > 0 else float("nan")
    return {"mean": float(mu), "se": float(se), "t": float(t), "p_one_sided": float(1 - stats.norm.cdf(t))}


def holm(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out, stop = {}, False
    running = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(running, (m - i) * p))
        running = adj
        reject = (not stop) and p <= alpha / (m - i)
        stop = stop or not reject
        out[k] = {"p": float(p), "p_holm": float(adj), "reject": bool(reject)}
    return out


def summarize_binary(y, p, n_bins: int = 10) -> dict:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    cs = calibration_slope(y, p)
    return {"n": int(y.size), "base_rate": float(y.mean()), "mean_p": float(p.mean()),
            "log_loss": float(log_loss(y, p).mean()), **{k: v for k, v in murphy(y, p, n_bins).items()},
            "ece": ece(y, p, n_bins), "auc": auc(y, p), "cal_intercept": cs["intercept"], "cal_slope": cs["slope"],
            "cal_slope_lo": cs["slope_lo"], "cal_slope_hi": cs["slope_hi"]}


def summarize_continuous(y, crps, logscore, pit, lo80, hi80, lo95, hi95) -> dict:
    y = np.asarray(y, dtype=float)
    return {"n": int(y.size), "crps": float(np.mean(crps)), "log_score": float(np.mean(logscore)),
            "pit_ks": pit_ks(pit), "cover80": float(np.mean((y >= lo80) & (y <= hi80))),
            "cover95": float(np.mean((y >= lo95) & (y <= hi95)))}


# ------------------------------------------------------------------------------------------------ multiclass
def log_loss_multi(y, P) -> np.ndarray:
    r"""Multiclass log loss :math:`-\log P_{i, y_i}` per event (y coded 0..K-1)."""
    y = np.asarray(y, dtype=int)
    P = np.clip(np.asarray(P, dtype=float), EPS, 1.0)
    return -np.log(P[np.arange(y.size), y])


def brier_multi(y, P) -> np.ndarray:
    r"""Multiclass Brier score :math:`\sum_k (P_{ik} - \mathbf 1\{y_i = k\})^2` per event (0 = perfect, 2 = worst)."""
    P = np.asarray(P, dtype=float)
    onehot = np.eye(P.shape[1])[np.asarray(y, dtype=int)]
    return np.sum((P - onehot) ** 2, axis=1)


def summarize_multiclass(y, P, labels: tuple[str, ...], n_bins: int = 10) -> dict:
    """Log loss, Brier, accuracy, and per-class mean forecast, observed share and ECE (one-vs-rest)."""
    y = np.asarray(y, dtype=int)
    P = np.asarray(P, dtype=float)
    out = {"n": int(y.size), "log_loss": float(log_loss_multi(y, P).mean()), "brier": float(brier_multi(y, P).mean()),
           "accuracy": float(np.mean(P.argmax(axis=1) == y))}
    for k, lab in enumerate(labels):
        out[f"share_{lab}"] = float(np.mean(y == k))
        out[f"mean_p_{lab}"] = float(P[:, k].mean())
        out[f"ece_{lab}"] = ece((y == k).astype(float), P[:, k], n_bins)
    return out
