r"""Hamiltonian Monte Carlo, from scratch.

Random-walk proposals explore a d-dimensional posterior in about :math:`d^2` steps; HMC uses the gradient to make
long, directed moves. Treat :math:`\theta` as the position of a particle and add a momentum
:math:`p \sim N(0, M)`. The Hamiltonian

.. math:: H(\theta, p) = U(\theta) + K(p),\qquad U = -\log\pi(\theta),\quad K = \tfrac12 p^\top M^{-1} p

is conserved by Hamilton's equations :math:`\dot\theta = M^{-1}p`, :math:`\dot p = -\nabla U(\theta)`, which also
preserve volume and are time-reversible. A trajectory therefore lands on a point with the same joint density
:math:`e^{-H}`, far from where it started, and would be accepted with probability one.

We cannot solve the equations exactly, so we use the **leapfrog** integrator (half step in momentum, full step in
position, half step in momentum). It is symplectic - volume-preserving and reversible - so the Metropolis
acceptance probability is simply :math:`\min(1, e^{H_0 - H_1})`; its energy error is :math:`O(\varepsilon^2)`.

Practical pieces implemented here (all from the literature, cited in ``docs/tutorial/06_hmc.md``):

* step size by **dual averaging** to a target acceptance (Nesterov 2009; Hoffman & Gelman 2014, Alg. 5);
* a diagonal **mass matrix** (= estimated posterior variances) adapted in Stan's windowed schedule, so badly scaled
  posteriors become roughly isotropic;
* **jittered** path lengths, so trajectories don't resonate with periodic orbits;
* **divergence** detection: an energy error above 1000 means the integrator blew up, usually in a funnel.

The comparison against a production sampler (NumPyro's NUTS) lives in ``bec.inference.compare_libs``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

__all__ = ["HMCResult", "leapfrog", "hmc", "run_hmc_chains", "check_gradient", "ebfmi"]

LogpGrad = Callable[[np.ndarray], tuple[float, np.ndarray]]


@dataclass
class HMCResult:
    samples: np.ndarray                    # (n_draws, d)
    logp: np.ndarray                       # (n_draws,)
    energy: np.ndarray                     # (n_draws,) Hamiltonian at the start of each transition (for E-BFMI)
    accept_prob: np.ndarray                # (n_draws,) Metropolis acceptance probabilities
    n_steps: np.ndarray                    # (n_draws,) leapfrog steps used
    divergent: np.ndarray                  # (n_draws,) bool
    step_size: float
    inv_mass: np.ndarray                   # (d,) diagonal inverse mass = estimated posterior variances
    warmup: np.ndarray | None = None       # (n_warmup, d)
    trajectories: list = field(default_factory=list)   # recorded leapfrog paths for plots
    info: dict = field(default_factory=dict)

    @property
    def n_divergent(self) -> int:
        return int(self.divergent.sum())


def leapfrog(theta: np.ndarray, p: np.ndarray, grad: np.ndarray, eps: float, n_steps: int, logp_grad: LogpGrad,
             inv_mass: np.ndarray, record: bool = False):
    """Run ``n_steps`` leapfrog steps. Returns (theta, p, logp, grad, path, ok)."""
    path = [theta.copy()] if record else None
    p = p + 0.5 * eps * grad
    lp = -np.inf
    for i in range(n_steps):
        theta = theta + eps * inv_mass * p
        lp, grad = logp_grad(theta)
        if not np.isfinite(lp) or not np.all(np.isfinite(grad)):
            return theta, p, -np.inf, grad, path, False
        if record:
            path.append(theta.copy())
        if i != n_steps - 1:
            p = p + eps * grad
    p = p + 0.5 * eps * grad
    return theta, p, lp, grad, path, True


def _hamiltonian(lp: float, p: np.ndarray, inv_mass: np.ndarray) -> float:
    return -lp + 0.5 * float(np.sum(inv_mass * p * p))


def _reasonable_step_size(theta, lp, grad, logp_grad, inv_mass, rng) -> float:
    """Hoffman & Gelman (2014) Alg. 4: double or halve epsilon until a one-step acceptance ratio crosses 1/2."""
    eps = 1.0
    p = rng.standard_normal(theta.size) / np.sqrt(inv_mass)
    H0 = _hamiltonian(lp, p, inv_mass)
    _, p1, lp1, _, _, ok = leapfrog(theta, p, grad, eps, 1, logp_grad, inv_mass)
    log_ratio = (H0 - _hamiltonian(lp1, p1, inv_mass)) if ok else -np.inf
    direction = 1.0 if log_ratio > np.log(0.5) else -1.0
    for _ in range(60):
        eps = eps * (2.0 ** direction)
        _, p1, lp1, _, _, ok = leapfrog(theta, p, grad, eps, 1, logp_grad, inv_mass)
        log_ratio = (H0 - _hamiltonian(lp1, p1, inv_mass)) if ok else -np.inf
        if (direction > 0 and not log_ratio > np.log(0.5)) or (direction < 0 and log_ratio > np.log(0.5)):
            break
    return float(eps)


class _DualAveraging:
    """Nesterov dual averaging of log(step size) toward a target acceptance rate."""

    def __init__(self, eps0: float, target: float, gamma: float = 0.05, t0: float = 10.0, kappa: float = 0.75):
        self.mu = np.log(10.0 * eps0)
        self.target, self.gamma, self.t0, self.kappa = target, gamma, t0, kappa
        self.m = 0
        self.h_bar = 0.0
        self.log_eps_bar = 0.0
        self.log_eps = np.log(eps0)

    def update(self, accept_prob: float) -> float:
        self.m += 1
        m = self.m
        w = 1.0 / (m + self.t0)
        self.h_bar = (1.0 - w) * self.h_bar + w * (self.target - accept_prob)
        self.log_eps = self.mu - np.sqrt(m) / self.gamma * self.h_bar
        mk = m ** (-self.kappa)
        self.log_eps_bar = mk * self.log_eps + (1.0 - mk) * self.log_eps_bar
        return float(np.exp(self.log_eps))

    @property
    def final(self) -> float:
        return float(np.exp(self.log_eps_bar))


def _adaptation_windows(n_warmup: int, init_buffer: int = 75, term_buffer: int = 50, base: int = 25) -> list[int]:
    """Stan's schedule: ends (exclusive) of the slow windows in which the mass matrix is re-estimated."""
    if n_warmup < 20:
        return []
    if init_buffer + base + term_buffer > n_warmup:
        init_buffer, term_buffer = int(0.15 * n_warmup), int(0.1 * n_warmup)
        base = n_warmup - init_buffer - term_buffer
    ends, start, size = [], init_buffer, base
    last = n_warmup - term_buffer
    while start < last:
        end = start + size
        if end + 2 * size > last:      # stretch the final slow window to the terminal buffer
            end = last
        ends.append(end)
        start, size = end, size * 2
    return ends


def hmc(logp_grad: LogpGrad, x0, n_draws: int, rng: np.random.Generator, n_warmup: int = 1000,
        step_size: float | None = None, path_length: float = 2.0, n_leapfrog: int | None = None,
        target_accept: float = 0.8, adapt_mass: bool = True, jitter: bool = True, max_leapfrog: int = 1024,
        record_trajectories: int = 0, inv_mass: np.ndarray | None = None) -> HMCResult:
    """Static-path-length HMC with dual-averaging step size and windowed diagonal mass adaptation.

    ``logp_grad(theta) -> (log density, gradient)`` on an unconstrained space (transform positive parameters to
    their logs and add the log-Jacobian yourself; see ``bec.inference.models``).
    """
    theta = np.atleast_1d(np.asarray(x0, dtype=float)).copy()
    d = theta.size
    inv_m = np.ones(d) if inv_mass is None else np.asarray(inv_mass, dtype=float).copy()
    lp, grad = logp_grad(theta)
    if not np.isfinite(lp):
        raise ValueError("log density is not finite at the starting point")
    eps = step_size if step_size is not None else _reasonable_step_size(theta, lp, grad, logp_grad, inv_m, rng)
    da = _DualAveraging(eps, target_accept)
    windows = set(_adaptation_windows(n_warmup)) if adapt_mass else set()
    window_draws: list[np.ndarray] = []
    window_start = 75 if n_warmup >= 150 else int(0.15 * n_warmup)

    total = n_warmup + n_draws
    out = np.empty((n_draws, d))
    out_lp = np.empty(n_draws)
    energy = np.empty(n_draws)
    acc = np.empty(n_draws)
    steps = np.empty(n_draws, dtype=int)
    div = np.zeros(n_draws, dtype=bool)
    warm = np.empty((n_warmup, d))
    trajectories = []
    for it in range(total):
        warming = it < n_warmup
        p0 = rng.standard_normal(d) / np.sqrt(inv_m)
        H0 = _hamiltonian(lp, p0, inv_m)
        if n_leapfrog is not None:
            L = int(n_leapfrog)
        else:
            L = path_length / eps
            if jitter:
                L *= rng.uniform(0.5, 1.5)
            L = int(min(max(1, round(L)), max_leapfrog))
        rec = (not warming) and (it - n_warmup) < record_trajectories
        th1, p1, lp1, g1, path, ok = leapfrog(theta, p0, grad, eps, L, logp_grad, inv_m, record=rec)
        if ok:
            H1 = _hamiltonian(lp1, p1, inv_m)
            dH = H1 - H0
            divergent = (not np.isfinite(dH)) or dH > 1000.0
            a = 0.0 if divergent else float(min(1.0, np.exp(-dH)))
        else:
            divergent, a = True, 0.0
        accepted = rng.uniform() < a
        if rec:
            trajectories.append({"path": np.asarray(path), "accepted": bool(accepted), "divergent": bool(divergent),
                                 "start": theta.copy()})
        if accepted:
            theta, lp, grad = th1, lp1, g1
        if warming:
            eps = da.update(a)
            warm[it] = theta
            if adapt_mass and it >= window_start:
                window_draws.append(theta.copy())
            if (it + 1) in windows:
                W = np.asarray(window_draws)
                n = W.shape[0]
                if n > 2:
                    var = W.var(axis=0, ddof=1)
                    inv_m = (n / (n + 5.0)) * var + 1e-3 * (5.0 / (n + 5.0))   # Stan's regularisation
                window_draws = []
                eps = _reasonable_step_size(theta, lp, grad, logp_grad, inv_m, rng)
                da = _DualAveraging(eps, target_accept)
            if it == n_warmup - 1:
                eps = da.final
        else:
            k = it - n_warmup
            out[k], out_lp[k], energy[k], acc[k], steps[k], div[k] = theta, lp, H0, a, L, divergent
    return HMCResult(out, out_lp, energy, acc, steps, div, float(eps), inv_m, warm, trajectories,
                     {"target_accept": target_accept, "path_length": path_length})


def run_hmc_chains(logp_grad: LogpGrad, inits, n_chains: int, seed: int, **kwargs) -> tuple[np.ndarray, list[HMCResult]]:
    ss = np.random.SeedSequence(seed)
    rngs = [np.random.default_rng(s) for s in ss.spawn(n_chains)]
    res = []
    for c in range(n_chains):
        x0 = inits[c] if (isinstance(inits, (list, tuple)) or (isinstance(inits, np.ndarray) and inits.ndim == 2)) else inits
        res.append(hmc(logp_grad, x0, rng=rngs[c], **kwargs))
    return np.stack([r.samples for r in res]), res


def ebfmi(energy: np.ndarray) -> float:
    """Energy Bayesian fraction of missing information (Betancourt 2016); values below ~0.3 signal trouble."""
    e = np.asarray(energy, dtype=float)
    return float(np.sum(np.diff(e) ** 2) / np.sum((e - e.mean()) ** 2))


def check_gradient(logp_grad: LogpGrad, x: np.ndarray, h: float = 1e-6) -> float:
    """Largest absolute difference between the analytic gradient and central finite differences."""
    x = np.asarray(x, dtype=float)
    _, g = logp_grad(x)
    num = np.empty_like(x)
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = h
        num[i] = (logp_grad(x + e)[0] - logp_grad(x - e)[0]) / (2 * h)
    return float(np.max(np.abs(num - g)))
