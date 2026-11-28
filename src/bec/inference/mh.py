r"""Metropolis-Hastings.

Goal: draw from a density :math:`\pi(x)` known only up to a constant (a posterior :math:`p(x\mid\text{data})
\propto p(\text{data}\mid x)p(x)`). Propose :math:`x' \sim q(x' \mid x)` and accept with probability

.. math:: \alpha(x, x') = \min\Big(1, \frac{\pi(x')\, q(x \mid x')}{\pi(x)\, q(x' \mid x)}\Big),

otherwise stay at :math:`x`. The unknown constant cancels in the ratio. This choice makes the chain satisfy
*detailed balance*, :math:`\pi(x) q(x'\mid x)\alpha(x,x') = \pi(x') q(x\mid x')\alpha(x',x)`, so :math:`\pi` is
its stationary distribution. For a symmetric random-walk proposal :math:`x' = x + \varepsilon` the :math:`q` terms
cancel (the original Metropolis algorithm).

Tuning: too small a step accepts almost everything but crawls; too large rejects almost everything. For Gaussian
targets the optimal random-walk scale is about :math:`2.38/\sqrt d` times the target's covariance, giving
acceptance 0.234 (0.44 in one dimension; Roberts, Gelman & Gilks 1997). Here the scale and the proposal covariance
are adapted during warm-up only (Robbins-Monro on :math:`\log` scale, running covariance as in Haario et al. 2001);
warm-up draws are discarded so the kept chain is a genuine Markov chain.

Every proposal can be recorded (``record=True``) so the terminal can animate accepted and rejected moves.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

__all__ = ["ChainResult", "random_walk_metropolis", "independence_metropolis", "run_chains"]


@dataclass
class ChainResult:
    samples: np.ndarray                      # (n_draws, d) kept draws
    logp: np.ndarray                         # (n_draws,) log target at kept draws
    accept_rate: float                       # after warm-up
    warmup: np.ndarray | None = None         # (n_warmup, d)
    proposals: np.ndarray | None = None      # (n_warmup + n_draws, d) if record=True
    accepted: np.ndarray | None = None       # (n_warmup + n_draws,) bool if record=True
    info: dict = field(default_factory=dict)


def random_walk_metropolis(logp: Callable[[np.ndarray], float], x0, n_draws: int, rng: np.random.Generator,
                           n_warmup: int = 1000, scale: float | None = None, cov: np.ndarray | None = None,
                           adapt: bool = True, target_accept: float | None = None, record: bool = False) -> ChainResult:
    """Random-walk Metropolis with warm-up adaptation of scale and proposal covariance."""
    x = np.atleast_1d(np.asarray(x0, dtype=float)).copy()
    d = x.size
    target = target_accept if target_accept is not None else (0.44 if d == 1 else 0.234)
    log_s = np.log(scale if scale is not None else 2.38 / np.sqrt(d))
    C = np.eye(d) if cov is None else np.asarray(cov, dtype=float)
    L = np.linalg.cholesky(C)
    lp = float(logp(x))
    if not np.isfinite(lp):
        raise ValueError("log density is not finite at the starting point")

    total = n_warmup + n_draws
    keep = np.empty((n_draws, d))
    keep_lp = np.empty(n_draws)
    warm = np.empty((n_warmup, d))
    props = np.empty((total, d)) if record else None
    acc_flags = np.zeros(total, dtype=bool) if record else None
    # running mean / covariance (Welford) of warm-up draws for the adaptive proposal
    mean = x.copy()
    M2 = np.zeros((d, d))
    n_seen = 1
    n_acc_kept = 0
    for it in range(total):
        prop = x + np.exp(log_s) * (L @ rng.standard_normal(d))
        lp_prop = float(logp(prop))
        log_alpha = lp_prop - lp if np.isfinite(lp_prop) else -np.inf
        accept = np.log(rng.uniform()) < log_alpha
        if accept:
            x, lp = prop, lp_prop
        if record:
            props[it] = prop
            acc_flags[it] = accept
        if it < n_warmup:
            warm[it] = x
            if adapt:
                a = min(1.0, np.exp(min(log_alpha, 0.0)))
                log_s += (a - target) / (it + 1) ** 0.6
                n_seen += 1
                delta = x - mean
                mean += delta / n_seen
                M2 += np.outer(delta, x - mean)
                if it >= 200 and it % 50 == 0 and d > 1:
                    C_new = M2 / (n_seen - 1) + 1e-8 * np.eye(d)
                    try:
                        L = np.linalg.cholesky(C_new)
                        # rescale so the step size adaptation continues from a comparable size
                        log_s = np.log(2.38 / np.sqrt(d))
                    except np.linalg.LinAlgError:
                        pass
                elif it >= 200 and it % 50 == 0 and d == 1:
                    v = M2[0, 0] / (n_seen - 1)
                    if v > 0:
                        L = np.array([[np.sqrt(v)]])
                        log_s = np.log(2.38)
        else:
            keep[it - n_warmup] = x
            keep_lp[it - n_warmup] = lp
            n_acc_kept += int(accept)
    return ChainResult(keep, keep_lp, n_acc_kept / max(n_draws, 1), warm, props, acc_flags,
                       {"final_scale": float(np.exp(log_s)), "proposal_chol": L, "target_accept": target})


def independence_metropolis(logp: Callable[[np.ndarray], float], proposal_sample: Callable[[np.random.Generator], np.ndarray],
                            proposal_logpdf: Callable[[np.ndarray], float], x0, n_draws: int,
                            rng: np.random.Generator, record: bool = False) -> ChainResult:
    """Independence sampler: proposals ignore the current state, so the Hastings correction q(x)/q(x') is needed."""
    x = np.atleast_1d(np.asarray(x0, dtype=float)).copy()
    lp = float(logp(x))
    lq = float(proposal_logpdf(x))
    d = x.size
    keep = np.empty((n_draws, d))
    keep_lp = np.empty(n_draws)
    props = np.empty((n_draws, d)) if record else None
    flags = np.zeros(n_draws, dtype=bool) if record else None
    n_acc = 0
    for it in range(n_draws):
        prop = np.atleast_1d(proposal_sample(rng)).astype(float)
        lp_prop, lq_prop = float(logp(prop)), float(proposal_logpdf(prop))
        log_alpha = (lp_prop - lp) + (lq - lq_prop)
        accept = np.isfinite(lp_prop) and np.log(rng.uniform()) < log_alpha
        if accept:
            x, lp, lq = prop, lp_prop, lq_prop
            n_acc += 1
        keep[it] = x
        keep_lp[it] = lp
        if record:
            props[it] = prop
            flags[it] = accept
    return ChainResult(keep, keep_lp, n_acc / n_draws, None, props, flags, {})


def run_chains(sampler: Callable[..., ChainResult], n_chains: int, inits, seed: int, **kwargs) -> tuple[np.ndarray, list[ChainResult]]:
    """Run independent chains with spawned seeds; returns draws as (chains, draws, d) plus the per-chain results."""
    ss = np.random.SeedSequence(seed)
    rngs = [np.random.default_rng(s) for s in ss.spawn(n_chains)]
    results = []
    for c in range(n_chains):
        x0 = inits[c] if isinstance(inits, (list, tuple)) or (isinstance(inits, np.ndarray) and inits.ndim == 2) else inits
        results.append(sampler(x0=x0, rng=rngs[c], **kwargs))
    return np.stack([r.samples for r in results]), results
