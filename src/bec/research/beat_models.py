r"""Walk-forward beat/miss probability models B0-B5 (see reports/PREREGISTRATION.md, section A).

Everything is computed point in time:

* the **population** level (pooled rate, beta-binomial hyperparameters, regression coefficients) is re-estimated at
  each calendar-year start from events announced before that date;
* a **company's own record** (discounted beats and trials) includes every one of its announcements before the
  forecast origin.

Discounting: an event :math:`\Delta t` years old gets weight :math:`2^{-\Delta t/h}` (half-life *h*); ``None`` means
no discounting. Fractional counts are fine in the beta-binomial formulas (they enter through Gamma functions).

B3, the hierarchical beta-binomial, is the core Bayesian idea: company *i*'s beat probability
:math:`p_i \sim \mathrm{Beta}(\alpha,\beta)`, its record :math:`(k_i, n_i)`, so the forecast is

.. math:: P(\text{beat}) = \frac{\alpha + k_i}{\alpha + \beta + n_i},

a company with no record gets the population mean :math:`\alpha/(\alpha+\beta)` and a long record dominates the
prior. :math:`(\alpha, \beta)` maximise the beta-binomial marginal likelihood of all companies' records (empirical
Bayes); the prior-sensitivity study swaps in full Bayes and fixed concentrations.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import special

from ..inference.hierarchical import (beta_binomial_empirical_bayes, beta_binomial_grid_posterior)
from ..inference.hmc import run_hmc_chains
from ..inference.models import hierarchical_logistic_nc

__all__ = ["TARGETS", "target_sample", "company_counts", "predict_b0", "predict_b1", "predict_b2", "predict_b3",
           "feature_matrix", "predict_b4", "predict_b5", "FEATURES"]

#: target -> (outcome column, measure prefix used for its expectation features)
TARGETS = {"eps_beat": ("eps_beat", "eps"), "rev_beat": ("rev_beat", "sal"), "gm_miss": ("gm_miss", "grm"),
           "ebitda_beat": ("ebitda_beat", "ebi")}

YEAR = 365.25


def target_sample(ev: pd.DataFrame, target: str) -> pd.DataFrame:
    """Events where the target is observed with >= 2 estimates (all companies; membership filtered later)."""
    col, m = TARGETS[target]
    d = ev[ev[col].notna() & (ev[f"{m}_numest"] >= 2)].copy()
    if m == "eps":
        d = d[d.split_flag.fillna(0) == 0]
    d["y"] = d[col].astype(float)
    return d.sort_values(["anndats", "ticker"]).reset_index(drop=True)


def _years(a: pd.Series, b) -> np.ndarray:
    return (np.asarray(b, dtype="datetime64[D]") - np.asarray(a, dtype="datetime64[D]")).astype(float) / YEAR


def company_counts(d: pd.DataFrame, half_life: float | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Discounted (beats, trials) and raw trial count of each event's company before its origin."""
    k = np.zeros(len(d))
    n = np.zeros(len(d))
    raw = np.zeros(len(d))
    lam = 0.0 if half_life is None else np.log(2.0) / half_life
    t_ann = d.anndats.to_numpy(dtype="datetime64[D]")
    t_org = d.origin.to_numpy(dtype="datetime64[D]")
    y = d.y.to_numpy(dtype=float)
    for _, idx in d.groupby("ticker", sort=False).indices.items():
        idx = idx[np.argsort(t_ann[idx], kind="stable")]
        S = N = 0.0
        R = 0
        last = None
        pending: list[int] = []
        for j in idx:
            # fold in earlier announcements only once they are strictly before this event's origin
            while pending and t_ann[pending[0]] < t_org[j]:
                p = pending.pop(0)
                if last is not None:
                    f = np.exp(-lam * (t_ann[p] - last).astype(float) / YEAR)
                    S, N = S * f, N * f
                S, N, R, last = S + y[p], N + 1.0, R + 1, t_ann[p]
            f = 1.0 if last is None else np.exp(-lam * (t_ann[j] - last).astype(float) / YEAR)
            k[j], n[j], raw[j] = S * f, N * f, R
            pending.append(j)
    return k, n, raw


def _year_start(y: int) -> np.datetime64:
    return np.datetime64(f"{y}-01-01")


def predict_b0(d: pd.DataFrame) -> np.ndarray:
    return np.full(len(d), 0.5)


def predict_b1(d: pd.DataFrame, half_life: float | None, members: np.ndarray) -> np.ndarray:
    """Pooled Beta(1,1) posterior mean from S&P-member events announced before each year's start."""
    out = np.full(len(d), np.nan)
    lam = 0.0 if half_life is None else np.log(2.0) / half_life
    years = d.anndats.dt.year.to_numpy()
    for Y in np.unique(years):
        past = (d.anndats < pd.Timestamp(f"{Y}-01-01")).to_numpy() & members
        if not past.any():
            continue
        age = _years(d.anndats[past], _year_start(Y))
        w = np.exp(-lam * age)
        out[years == Y] = (1.0 + np.sum(w * d.y.to_numpy()[past])) / (2.0 + w.sum())
    return out


def predict_b2(d: pd.DataFrame, counts) -> np.ndarray:
    k, n, _ = counts
    return (1.0 + k) / (2.0 + n)


@dataclass
class B3Fit:
    year: int
    alpha: float
    beta: float
    n_companies: int


def _records_at(d: pd.DataFrame, Y: int, half_life: float | None, min_events: int = 4):
    cut = pd.Timestamp(f"{Y}-01-01")
    past = d[d.anndats < cut]
    if past.empty:
        return np.array([]), np.array([])
    lam = 0.0 if half_life is None else np.log(2.0) / half_life
    w = np.exp(-lam * _years(past.anndats, np.datetime64(cut.date())))
    g = pd.DataFrame({"ticker": past.ticker.to_numpy(), "k": w * past.y.to_numpy(), "n": w, "raw": 1.0})
    agg = g.groupby("ticker")[["k", "n", "raw"]].sum()
    agg = agg[agg.raw >= min_events]
    return agg.k.to_numpy(), agg.n.to_numpy()


def predict_b3(d: pd.DataFrame, half_life: float | None, counts, member_tickers_by_year=None,
               prior: str = "eb", fits: list | None = None) -> np.ndarray:
    """Hierarchical beta-binomial. ``prior``: 'eb' (default), 'grid' (full Bayes, BDA hyperprior),
    'conc100' / 'conc2' (population mean by EB, concentration fixed)."""
    k, n, _ = counts
    out = np.full(len(d), np.nan)
    years = d.anndats.dt.year.to_numpy()
    for Y in np.unique(years):
        kk, nn = _records_at(d, int(Y), half_life)
        if kk.size < 20:
            continue
        sel = years == Y
        if prior == "grid":
            gp = beta_binomial_grid_posterior(kk, nn, hyperprior="bda", n_grid=120)
            out[sel] = gp.predictive_prob(k[sel], n[sel])
            if fits is not None:
                a, b = gp.hyper_draws(4000, np.random.default_rng(int(Y)))
                fits.append(B3Fit(int(Y), float(np.mean(a)), float(np.mean(b)), int(kk.size)))
            continue
        eb = beta_binomial_empirical_bayes(kk, nn)
        a, b = eb["alpha"], eb["beta"]
        if prior.startswith("conc"):
            c = float(prior[4:])
            a, b = eb["mean"] * c, (1 - eb["mean"]) * c
        out[sel] = (a + k[sel]) / (a + b + n[sel])
        if fits is not None:
            fits.append(B3Fit(int(Y), float(a), float(b), int(kk.size)))
    return out


# ----------------------------------------------------------------------------------------- feature models
FEATURES = ["b3_logit", "disp", "rev3m", "updown", "log_numest", "log_mcap", "guide_vs_cons", "has_guide", "last_y"]


def feature_matrix(d: pd.DataFrame, target: str, b3: np.ndarray) -> pd.DataFrame:
    _, m = TARGETS[target]
    with np.errstate(divide="ignore", invalid="ignore"):
        if m == "eps":
            scale = d.price_origin
        elif m == "grm":
            scale = pd.Series(1.0, index=d.index)
        else:
            scale = d[f"{m}_meanest"].abs()
        disp = np.log(1e-4 + (d[f"{m}_stdev"] / scale).clip(lower=0))
        rev = ((d[f"{m}_meanest"] - d[f"{m}_lag_meanest"]) / scale)
        updown = (d[f"{m}_numup"] - d[f"{m}_numdown"]) / d[f"{m}_numest"].clip(lower=1)
    guide_col = {"eps": "guide_eps_vs_cons", "sal": "guide_sal_vs_cons"}.get(m)
    if m == "grm":
        g = d.guide_grm_mid - d.grm_meanest
    elif guide_col:
        g = d[guide_col]
    else:
        g = pd.Series(np.nan, index=d.index)
    last = d.groupby("ticker").y.shift(1)
    X = pd.DataFrame({
        "b3_logit": special.logit(np.clip(b3, 1e-4, 1 - 1e-4)),
        "disp": disp, "rev3m": rev, "updown": updown,
        "log_numest": np.log1p(d[f"{m}_numest"]), "log_mcap": d.log_mcap,
        "guide_vs_cons": g.fillna(0.0), "has_guide": g.notna().astype(float), "last_y": last,
    }, index=d.index)
    return X


def _standardize(X_tr: pd.DataFrame, X_te: pd.DataFrame):
    lo = X_tr.quantile(0.01)
    hi = X_tr.quantile(0.99)
    Xtr = X_tr.clip(lo, hi, axis=1)
    Xte = X_te.clip(lo, hi, axis=1)
    med = Xtr.median()
    Xtr = Xtr.fillna(med)
    Xte = Xte.fillna(med)
    mu, sd = Xtr.mean(), Xtr.std().replace(0, 1.0)
    keep = ["has_guide"]
    Ztr = (Xtr - mu) / sd
    Zte = (Xte - mu) / sd
    for c in keep:
        if c in Ztr:
            Ztr[c], Zte[c] = Xtr[c], Xte[c]
    return Ztr, Zte


def _sector_codes(d: pd.DataFrame) -> tuple[np.ndarray, int]:
    codes = d.gsector.fillna("na").astype(str)
    cats = sorted(codes.unique())
    lookup = {c: i for i, c in enumerate(cats)}
    return codes.map(lookup).to_numpy(), len(cats)


def predict_b4(d: pd.DataFrame, X: pd.DataFrame, years: list[int], seed: int = 0, n_draws: int = 400,
               n_warmup: int = 400, n_chains: int = 2, store: dict | None = None) -> np.ndarray:
    """Bayesian logistic regression with sector random intercepts, refitted each year by this project's HMC."""
    out = np.full(len(d), np.nan)
    gidx, G = _sector_codes(d)
    yr = d.anndats.dt.year.to_numpy()
    ok_feat = X.b3_logit.notna().to_numpy()
    for Y in years:
        tr = (d.anndats < pd.Timestamp(f"{Y}-01-01")).to_numpy() & ok_feat & d.sp500.to_numpy()
        te = (yr == Y) & ok_feat
        if tr.sum() < 500 or te.sum() == 0:
            continue
        Ztr, Zte = _standardize(X[tr], X[te])
        f = hierarchical_logistic_nc(Ztr.to_numpy(), d.y.to_numpy()[tr], gidx[tr], G, beta_sd=1.0, mu_sd=2.5,
                                     tau_scale=1.0)
        init = np.zeros(f.dim)
        draws, res = run_hmc_chains(f, init, n_chains=n_chains, seed=seed + Y, n_draws=n_draws, n_warmup=n_warmup,
                                    path_length=1.5)
        flat = draws.reshape(-1, f.dim)
        post = f.unpack(flat)
        eta = Zte.to_numpy() @ post["beta"].T + post["alpha"][:, gidx[te]].T
        out[te] = special.expit(eta).mean(axis=1)
        if store is not None:
            from ..inference import diagnostics as dg
            p = Ztr.shape[1]
            rh = max(dg.rhat(draws[:, :, j]) for j in range(p + 2))
            eb = min(dg.ess_bulk(draws[:, :, j]) for j in range(p + 2))
            store[int(Y)] = {"beta_mean": post["beta"].mean(axis=0).tolist(), "beta_sd": post["beta"].std(axis=0).tolist(),
                             "tau_mean": float(post["tau"].mean()), "mu_mean": float(post["mu"].mean()),
                             "rhat_max": float(rh), "ess_bulk_min": float(eb),
                             "divergent": int(sum(r.n_divergent for r in res)), "n_train": int(tr.sum()),
                             "step_size": float(np.mean([r.step_size for r in res])), "features": list(X.columns)}
    return out


def predict_b5(d: pd.DataFrame, X: pd.DataFrame, years: list[int], C: float) -> np.ndarray:
    from sklearn.linear_model import LogisticRegression
    out = np.full(len(d), np.nan)
    gidx, G = _sector_codes(d)
    yr = d.anndats.dt.year.to_numpy()
    ok_feat = X.b3_logit.notna().to_numpy()
    onehot = np.eye(G)[gidx]
    for Y in years:
        tr = (d.anndats < pd.Timestamp(f"{Y}-01-01")).to_numpy() & ok_feat & d.sp500.to_numpy()
        te = (yr == Y) & ok_feat
        if tr.sum() < 500 or te.sum() == 0:
            continue
        Ztr, Zte = _standardize(X[tr], X[te])
        clf = LogisticRegression(C=C, max_iter=2000)
        clf.fit(np.column_stack([Ztr.to_numpy(), onehot[tr]]), d.y.to_numpy()[tr])
        out[te] = clf.predict_proba(np.column_stack([Zte.to_numpy(), onehot[te]]))[:, 1]
    return out
