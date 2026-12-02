r"""Do probabilistic forecasts improve trading decisions? (pre-registration section F)

At the close before the reaction day we hold the stock against the S&P 500 until the close of the next session, so
the gross return is CAR[0,+1]. What we know at entry: each event's predictive surprise distributions (S2, revenue /
EPS / gross margin), their dependence (Gaussian copula with training-period rank correlations) and the reaction
model's coefficients (fitted on 2004-2018 only). Guidance news released *with* the announcement is unknown and set
to its training mean.

* **F1 (point)** plugs the mean surprises into the reaction function: :math:`\hat r = g(E[s])`.
* **F2 (probabilistic)** integrates: :math:`\hat r = E[g(s)]`, by Monte Carlo over the joint predictive. With an
  asymmetric response (misses punished harder than beats are rewarded) :math:`E[g(s)] \ne g(E[s])` (Jensen).
  F2 also knows its uncertainty, :math:`\mathrm{var}[g(s)] + \text{residual variance}`, and sizes the bet as a
  quarter-Kelly fraction :math:`0.25\,\hat r/\hat\sigma^2`, capped at one unit - the casino's bankroll rule.

Both trade only when the expected return exceeds the round-trip cost, 2 x (quoted half-spread + 2 bp).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..inference.montecarlo import correlated_normals
from . import metrics as M

__all__ = ["event_costs", "simulate_expected_reactions", "positions", "daily_book", "strategy_stats"]

COMMISSION = 0.0002


def event_costs(ev: pd.DataFrame) -> np.ndarray:
    hs = ev.half_spread.fillna(ev.half_spread.median()).clip(lower=0.0, upper=0.05)
    return (2.0 * (hs + COMMISSION)).to_numpy()


def simulate_expected_reactions(base_X: pd.DataFrame, qf: dict[str, np.ndarray], levels: np.ndarray, corr: np.ndarray,
                                order: list[str], model, rng: np.random.Generator, n: int = 400,
                                news_means: dict[str, float] | None = None) -> pd.DataFrame:
    """For each event: E[g(s)], var[g(s)] and the plug-in g(E[s]).

    ``base_X`` holds the reaction features known at entry (run-up, dispersion, revision) with news columns to be
    filled; ``qf[name]`` is an (events, levels) matrix of predictive quantiles for each surprise in ``order``
    (rows may be NaN when no forecast exists; that surprise is then set to zero with its indicator off).
    """
    news_means = news_means or {}
    beta = model.draws["beta"].mean(axis=0) if model.kind == "t" else model.posterior.m
    cols = list(base_X.columns)
    ix = {c: i for i, c in enumerate(cols)}
    scale, nu = model.residual_scale()
    resid_var = scale ** 2 * nu / (nu - 2.0) if nu > 2 else scale ** 2 * 3.0
    out = np.empty((len(base_X), 3))
    Z = model.transform(base_X)
    for c, v in news_means.items():
        Z[:, ix[c]] = v
    k = len(order)
    eps = rng.standard_normal((n, k))
    U = stats.norm.cdf(correlated_normals(n, corr, rng, eps=eps))
    for i in range(len(base_X)):
        draws = {}
        means = {}
        for j, name in enumerate(order):
            q = qf[name][i]
            if np.all(np.isfinite(q)):
                draws[name] = np.interp(U[:, j], levels, q)
                means[name] = float(np.mean(q))
        Xi = np.repeat(Z[i][None, :], n, axis=0)
        Xp = Z[i].copy()
        for name, (pos, neg, has) in (("eps", ("eps_pos", "eps_neg", None)), ("rev", ("rev_pos", "rev_neg", None)),
                                      ("gm", ("gm", None, "has_gm"))):
            if name not in draws:
                continue
            s = np.clip(draws[name], model.lo[pos] if neg is None else model.lo[neg], model.hi[pos])
            m = float(np.clip(means[name], model.lo[pos] if neg is None else model.lo[neg], model.hi[pos]))
            if neg is None:
                Xi[:, ix[pos]] = s
                Xp[ix[pos]] = m
                Xi[:, ix[has]] = 1.0
                Xp[ix[has]] = 1.0
            else:
                Xi[:, ix[pos]] = np.maximum(s, 0.0)
                Xi[:, ix[neg]] = np.minimum(s, 0.0)
                Xp[ix[pos]] = max(m, 0.0)
                Xp[ix[neg]] = min(m, 0.0)
        g = Xi @ beta
        out[i] = (g.mean(), g.var() + resid_var, Xp @ beta)
    return pd.DataFrame(out, columns=["exp_ret", "pred_var", "plugin_ret"], index=base_X.index)


def positions(sim: pd.DataFrame, cost: np.ndarray, kelly_fraction: float = 0.25) -> dict[str, np.ndarray]:
    n = len(sim)
    f0 = np.ones(n)
    pl = sim.plugin_ret.to_numpy()
    f1 = np.where(np.abs(pl) > cost, np.sign(pl), 0.0)
    er = sim.exp_ret.to_numpy()
    kelly = np.clip(kelly_fraction * er / sim.pred_var.to_numpy(), -1.0, 1.0)
    f2 = np.where(np.abs(er) > cost, kelly, 0.0)
    return {"F0": f0, "F1": f1, "F2": f2}


def daily_book(ev: pd.DataFrame, pos: np.ndarray, ret: np.ndarray, cost: np.ndarray, start: str, end: str) -> pd.Series:
    """Average net return of the positions taken each reaction day; zero on days without trades."""
    react = ev.anndats + pd.to_timedelta(0, "D")
    late = ev.day0_offset.fillna(0).to_numpy() > 0
    react = react.where(~late, ev.anndats + pd.offsets.BDay(1))
    net = pos * ret - np.abs(pos) * cost
    df = pd.DataFrame({"d": react.dt.normalize(), "net": net, "w": np.abs(pos) > 0})
    df = df[df.w]
    daily = df.groupby("d").net.mean() if len(df) else pd.Series(dtype=float)
    cal = pd.bdate_range(start, end)
    return daily.reindex(cal, fill_value=0.0)


def strategy_stats(daily: pd.Series, pos: np.ndarray, net: np.ndarray, gross: np.ndarray) -> dict:
    r = daily.to_numpy()
    sd = r.std(ddof=1)
    nw = M.newey_west_t(r, lags=5)
    traded = np.abs(pos) > 0
    return {"n_trades": int(traded.sum()), "mean_daily_net": float(r.mean()), "sharpe_net": float(r.mean() / sd * np.sqrt(252)) if sd > 0 else 0.0,
            "nw_t": nw["t"], "p_one_sided": nw["p_one_sided"],
            "log_growth_per_year": float(np.log1p(np.clip(r, -0.99, None)).sum() / (len(r) / 252)),
            "mean_event_net": float(net[traded].mean()) if traded.any() else 0.0,
            "mean_event_gross": float(gross[traded].mean()) if traded.any() else 0.0,
            "hit_rate": float(np.mean(net[traded] > 0)) if traded.any() else float("nan"),
            "avg_abs_position": float(np.abs(pos[traded]).mean()) if traded.any() else 0.0}
