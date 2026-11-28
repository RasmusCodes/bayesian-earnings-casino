r"""MCMC diagnostics: autocorrelation, effective sample size, R-hat and Monte Carlo standard error.

MCMC draws are *correlated*, so :math:`n` draws carry less information than :math:`n` independent ones. If the
chain's autocorrelation at lag :math:`t` is :math:`\rho_t`, the variance of the sample mean is
:math:`\frac{\sigma^2}{n}\tau` with *integrated autocorrelation time*
:math:`\tau = 1 + 2\sum_{t\ge1}\rho_t`, and the **effective sample size** is :math:`n/\tau`.

Estimating :math:`\sum\rho_t` naively is hopeless (noisy tail). Geyer (1992) sums *pairs*
:math:`\Gamma_k = \rho_{2k} + \rho_{2k+1}`, which are positive and decreasing for reversible chains, and truncates
at the first negative pair ("initial positive sequence"), then enforces monotonicity ("initial monotone sequence").

**R-hat** (Gelman & Rubin 1992) compares between-chain and within-chain variance: if chains started in different
places have not mixed, their means differ more than their internal noise suggests and
:math:`\hat R = \sqrt{\widehat{\mathrm{var}}^+/W} > 1`. Following Vehtari, Gelman, Simpson, Carpenter & Buerkner
(2021) chains are split in half (catches trends within a chain) and draws are rank-normalised (works for heavy
tails); the tail version uses the folded draws :math:`|\theta - \mathrm{median}|`. Use :math:`\hat R < 1.01` and
bulk/tail ESS above about 400 before trusting summaries.

Everything here is NumPy + :func:`scipy.stats.rankdata` + FFT; ``tests/test_diagnostics.py`` compares the numbers
with ArviZ.
"""
from __future__ import annotations

import numpy as np
from scipy import fft as sp_fft
from scipy import stats

__all__ = ["autocorrelation", "autocovariance", "ess", "ess_bulk", "ess_tail", "rhat", "rhat_basic", "mcse_mean",
           "split_chains", "rank_normalize", "summarize"]


def _as_chains(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[None, :]
    if x.ndim != 2:
        raise ValueError("expected (chains, draws)")
    return x


def autocovariance(x: np.ndarray) -> np.ndarray:
    """Biased autocovariance (divide by n) along the last axis, via zero-padded FFT: O(n log n) instead of O(n^2)."""
    x = np.asarray(x, dtype=float)
    n = x.shape[-1]
    m = sp_fft.next_fast_len(2 * n)
    xc = x - x.mean(axis=-1, keepdims=True)
    f = np.fft.rfft(xc, n=m, axis=-1)
    acov = np.fft.irfft(f * np.conjugate(f), n=m, axis=-1)[..., :n]
    return acov / n


def autocorrelation(x: np.ndarray) -> np.ndarray:
    acov = autocovariance(x)
    return acov / acov[..., :1]


def split_chains(x: np.ndarray) -> np.ndarray:
    """(M, N) -> (2M, N//2): first and last halves of each chain (the middle draw is dropped when N is odd)."""
    x = _as_chains(x)
    half = x.shape[1] // 2
    return np.vstack([x[:, :half], x[:, -half:]])


def rank_normalize(x: np.ndarray) -> np.ndarray:
    """Replace draws by normal scores of their pooled ranks: Phi^{-1}((r - 3/8) / (S + 1/4))."""
    x = np.asarray(x, dtype=float)
    r = stats.rankdata(x, method="average").reshape(x.shape)
    return stats.norm.ppf((r - 0.375) / (x.size + 0.25))


def rhat_basic(x: np.ndarray) -> float:
    """Classic potential scale reduction on the given chains (no splitting, no ranks)."""
    x = _as_chains(x)
    _, n = x.shape
    chain_mean = x.mean(axis=1)
    W = x.var(axis=1, ddof=1).mean()
    B = n * chain_mean.var(ddof=1)
    return float(np.sqrt((B / W + n - 1) / n))


def rhat(x: np.ndarray) -> float:
    """Rank-normalised split R-hat: max of the bulk and tail (folded) versions."""
    s = split_chains(x)
    bulk = rhat_basic(rank_normalize(s))
    tail = rhat_basic(rank_normalize(np.abs(s - np.median(s))))
    return max(bulk, tail)


def ess(x: np.ndarray, relative: bool = False) -> float:
    """Multi-chain ESS with Geyer's initial monotone sequence (the Stan / Vehtari et al. estimator)."""
    x = _as_chains(x)
    m, n = x.shape
    if n < 4:
        return float("nan")
    if np.ptp(x) < np.finfo(float).resolution:
        return float(x.size)
    acov = autocovariance(x)
    chain_mean = x.mean(axis=1)
    mean_var = acov[:, 0].mean() * n / (n - 1.0)
    var_plus = mean_var * (n - 1.0) / n
    if m > 1:
        var_plus += chain_mean.var(ddof=1)

    rho = np.zeros(n)
    rho_even = 1.0
    rho[0] = rho_even
    rho_odd = 1.0 - (mean_var - acov[:, 1].mean()) / var_plus
    rho[1] = rho_odd
    t = 1
    while t < n - 3 and (rho_even + rho_odd) > 0.0:          # initial positive sequence
        rho_even = 1.0 - (mean_var - acov[:, t + 1].mean()) / var_plus
        rho_odd = 1.0 - (mean_var - acov[:, t + 2].mean()) / var_plus
        if rho_even + rho_odd >= 0:
            rho[t + 1] = rho_even
            rho[t + 2] = rho_odd
        t += 2
    max_t = t - 2
    if rho_even > 0:
        rho[max_t + 1] = rho_even
    t = 1
    while t <= max_t - 2:                                    # initial monotone sequence
        if rho[t + 1] + rho[t + 2] > rho[t - 1] + rho[t]:
            rho[t + 1] = (rho[t - 1] + rho[t]) / 2.0
            rho[t + 2] = rho[t + 1]
        t += 2
    total = m * n
    tau = -1.0 + 2.0 * rho[: max_t + 1].sum() + rho[max_t + 1: max_t + 2].sum()
    tau = max(tau, 1.0 / np.log10(total))
    out = (1.0 if relative else total) / tau
    return float("nan") if np.isnan(rho).any() else float(out)


def ess_bulk(x: np.ndarray) -> float:
    return ess(rank_normalize(split_chains(x)))


def ess_tail(x: np.ndarray, prob: float = 0.05) -> float:
    """Minimum ESS of the 5% and 95% quantile indicators (how well the tails are explored)."""
    s = split_chains(x)
    lo, hi = np.quantile(s, [prob, 1.0 - prob])
    return min(ess((s <= lo).astype(float)), ess((s <= hi).astype(float)))


def mcse_mean(x: np.ndarray) -> float:
    """Monte Carlo standard error of the posterior mean: sd / sqrt(ESS)."""
    x = _as_chains(x)
    return float(x.std(ddof=1) / np.sqrt(ess(split_chains(x))))


def summarize(draws: np.ndarray, names: list[str] | None = None, level: float = 0.9) -> list[dict]:
    """Per-parameter summary of (chains, draws, params) or (chains, draws): mean, sd, interval, ESS, R-hat."""
    d = np.asarray(draws, dtype=float)
    if d.ndim == 2:
        d = d[..., None]
    out = []
    tail = (1 - level) / 2
    for j in range(d.shape[2]):
        x = d[:, :, j]
        out.append({
            "name": names[j] if names else f"theta[{j}]",
            "mean": float(x.mean()), "sd": float(x.std(ddof=1)),
            f"q{int(round(tail * 100))}": float(np.quantile(x, tail)),
            f"q{int(round((1 - tail) * 100))}": float(np.quantile(x, 1 - tail)),
            "ess_bulk": ess_bulk(x), "ess_tail": ess_tail(x), "rhat": rhat(x), "mcse_mean": mcse_mean(x),
        })
    return out
