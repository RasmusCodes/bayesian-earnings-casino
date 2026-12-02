r"""How prices react to earnings news - modelled separately from whether the news will be good.

Target: market-adjusted return over the reaction day and the next session, CAR[0,+1]. Features are the news
released with the announcement plus what was expected beforehand:

* EPS surprise / price and revenue surprise, each split into positive and negative parts, so a miss can be
  punished more than a beat is rewarded (an asymmetric, piecewise-linear response);
* gross-margin surprise (percentage points);
* guidance news: next-quarter revenue and EPS guidance and fiscal-year EPS guidance relative to the consensus at
  that moment, each with a "was there guidance?" indicator;
* expectations: pre-announcement run-up CAR[-21,-2], dispersion, 3-month consensus revision.

Three models (pre-registered as R0-R2): an unconditional Student-t, a conjugate normal regression and a Student-t
regression fitted by Gibbs sampling. The t regression downweights the extreme reactions (takeover news, accounting
scandals) that otherwise dominate least squares.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import special, stats

from ..inference.gibbs import gibbs_t_regression
from ..inference.regression import NIGRegression

__all__ = ["REACTION_FEATURES", "reaction_features", "ReactionModel", "fit_reaction", "unconditional_t"]

REACTION_FEATURES = ["const", "eps_pos", "eps_neg", "rev_pos", "rev_neg", "gm", "has_gm", "nq_sal", "has_nq_sal",
                     "nq_eps", "has_nq_eps", "fy_eps", "has_fy_eps", "car_pre", "disp", "rev3m"]
NEWS = ["eps_pos", "eps_neg", "rev_pos", "rev_neg", "gm", "has_gm", "nq_sal", "has_nq_sal", "nq_eps", "has_nq_eps",
        "fy_eps", "has_fy_eps"]


def reaction_features(ev: pd.DataFrame) -> pd.DataFrame:
    """Raw (unwinsorised) features; missing surprise/guidance -> 0 with an indicator."""
    eps = ev.eps_surp_price.where(ev.split_flag.fillna(0) == 0)
    rev = ev.rev_surp_pct
    gm = ev.gm_surp_pp
    X = pd.DataFrame(index=ev.index)
    X["const"] = 1.0
    X["eps_pos"] = eps.clip(lower=0).fillna(0.0)
    X["eps_neg"] = eps.clip(upper=0).fillna(0.0)
    X["rev_pos"] = rev.clip(lower=0).fillna(0.0)
    X["rev_neg"] = rev.clip(upper=0).fillna(0.0)
    X["gm"] = gm.fillna(0.0)
    X["has_gm"] = gm.notna().astype(float)
    for src, nm in (("nextq_sal_guide_surp", "nq_sal"), ("nextq_eps_guide_surp", "nq_eps"), ("fy_eps_guide_surp", "fy_eps")):
        X[nm] = ev[src].fillna(0.0)
        X[f"has_{nm}"] = ev[src].notna().astype(float)
    X["car_pre"] = ev.car_pre.fillna(0.0)
    X["disp"] = (ev.eps_stdev / ev.price_origin).fillna(0.0)
    X["rev3m"] = ev.eps_rev_3m.fillna(0.0)
    return X[REACTION_FEATURES]


@dataclass
class ReactionModel:
    kind: str                         # "normal" (R1) or "t" (R2)
    lo: pd.Series                     # winsorisation bounds from training
    hi: pd.Series
    scale: pd.Series                  # feature scales (training sd) for standardised coefficients
    posterior: object = None          # NIGRegression (R1)
    draws: dict = field(default_factory=dict)  # Gibbs draws (R2)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return X.clip(self.lo, self.hi, axis=1).to_numpy(dtype=float)

    def coef_draws(self, n: int = 2000, rng: np.random.Generator | None = None) -> np.ndarray:
        if self.kind == "normal":
            b, _ = self.posterior.sample(n, rng or np.random.default_rng(0))
            return b
        return self.draws["beta"]

    def predict_mean(self, X: pd.DataFrame) -> np.ndarray:
        Z = self.transform(X)
        if self.kind == "normal":
            return Z @ self.posterior.m
        return Z @ self.draws["beta"].mean(axis=0)

    def residual_scale(self) -> tuple[float, float]:
        """(scale, degrees of freedom) of the error distribution at the posterior centre."""
        if self.kind == "normal":
            return float(np.sqrt(self.posterior.b / self.posterior.a)), 2 * self.posterior.a
        return float(np.sqrt(np.median(self.draws["sigma2"]))), float(np.median(self.draws["nu"]))

    def logpdf(self, X: pd.DataFrame, y: np.ndarray, max_draws: int = 400) -> np.ndarray:
        Z = self.transform(X)
        if self.kind == "normal":
            return self.posterior.predictive(Z).logpdf(y)
        B = self.draws["beta"][:max_draws]
        s = np.sqrt(self.draws["sigma2"][:max_draws])
        nu = self.draws["nu"][:max_draws]
        mu = Z @ B.T                                        # (n, draws)
        lp = stats.t.logpdf((y[:, None] - mu) / s[None, :], nu[None, :]) - np.log(s)[None, :]
        return special.logsumexp(lp, axis=1) - np.log(lp.shape[1])

    def cdf(self, X: pd.DataFrame, y: np.ndarray, max_draws: int = 400) -> np.ndarray:
        Z = self.transform(X)
        if self.kind == "normal":
            return self.posterior.predictive(Z).cdf(y)
        B = self.draws["beta"][:max_draws]
        s = np.sqrt(self.draws["sigma2"][:max_draws])
        nu = self.draws["nu"][:max_draws]
        return stats.t.cdf((y[:, None] - Z @ B.T) / s[None, :], nu[None, :]).mean(axis=1)

    def sample_predictive(self, X: pd.DataFrame, rng: np.random.Generator, n: int = 400) -> np.ndarray:
        Z = self.transform(X)
        if self.kind == "normal":
            pred = self.posterior.predictive(Z)
            return pred.rvs(size=(n, Z.shape[0]), random_state=rng).T
        k = self.draws["beta"].shape[0]
        idx = rng.integers(0, k, size=n)
        mu = Z @ self.draws["beta"][idx].T
        eps = rng.standard_t(self.draws["nu"][idx], size=(Z.shape[0], n)) * np.sqrt(self.draws["sigma2"][idx])
        return mu + eps


def fit_reaction(X: pd.DataFrame, y: np.ndarray, kind: str = "t", seed: int = 0, n_draws: int = 1500,
                 n_warmup: int = 500) -> ReactionModel:
    lo = X.quantile(0.01)
    hi = X.quantile(0.99)
    for c in ("const", "has_gm", "has_nq_sal", "has_nq_eps", "has_fy_eps"):
        lo[c], hi[c] = 0.0, 1.0
    lo["const"] = hi["const"] = 1.0
    Xc = X.clip(lo, hi, axis=1)
    scale = Xc.std().replace(0, 1.0)
    scale["const"] = 1.0
    Z = Xc.to_numpy(dtype=float)
    if kind == "normal":
        prior = NIGRegression.prior(Z.shape[1], v0=1e6, a0=1e-3, b0=1e-6)
        return ReactionModel("normal", lo, hi, scale, posterior=prior.update(Z, y))
    res = gibbs_t_regression(Z, y, n_draws=n_draws, rng=np.random.default_rng(seed), n_warmup=n_warmup,
                             B0_diag=1e6, a0=1e-3, c0=1e-6)
    return ReactionModel("t", lo, hi, scale, draws=res.draws)


def unconditional_t(y: np.ndarray):
    df, loc, sc = stats.t.fit(y)
    return stats.t(max(df, 1.05), loc, sc)
