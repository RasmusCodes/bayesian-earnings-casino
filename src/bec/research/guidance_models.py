r"""Guidance-revision models G0-G5 (reports/PREREGISTRATION_ADDENDUM_GUIDANCE.md, section I).

**Target.** At an announcement where the company issues fiscal-year EPS guidance and had earlier guidance for the
same fiscal year, did it **lower** (0), **maintain** (1) or **raise** (2) the midpoint? The threshold is half a cent:
a change within +-$0.005 counts as maintained.

**Point in time**, as in the beat models (:mod:`bec.research.beat_models`):

* population quantities (pooled shares, Dirichlet hyperparameters, regression coefficients) are re-estimated at each
  calendar-year start from revisions announced before it;
* a company's own record counts its revisions announced strictly before the forecast origin (three days before the
  announcement), discounted to the announcement date with half-life *h* (weight :math:`2^{-\Delta t/h}`).

**G3**, the hierarchical Dirichlet-multinomial, is the three-outcome version of the hierarchical beta-binomial:
company *i*'s revision probabilities :math:`\theta_i \sim \mathrm{Dir}(\alpha)`, its (discounted) counts
:math:`c_i = (c_{i,\text{lower}}, c_{i,\text{maintain}}, c_{i,\text{raise}})` with total :math:`n_i`, so the posterior
predictive is

.. math:: P(y = k) = \frac{\alpha_k + c_{ik}}{A + n_i}, \qquad A = \textstyle\sum_k \alpha_k .

A company with no record gets the population mix :math:`\alpha/A`; :math:`A` is how many revisions the population
prior is worth. :math:`\alpha` maximises the Dirichlet-multinomial marginal likelihood of all companies' records
(empirical Bayes, :func:`bec.inference.hierarchical.dirichlet_multinomial_empirical_bayes`).

**G4** is a Bayesian ordered logit fitted by this project's HMC (:func:`bec.inference.models.ordered_logit`); **G5**
is scikit-learn's multinomial logistic regression on the same features, which drops the ordering assumption.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..inference.hierarchical import dirichlet_multinomial_empirical_bayes
from ..inference.hmc import run_hmc_chains
from ..inference.models import ordered_logit
from . import beat_models as BM

__all__ = ["CLASSES", "THRESHOLD", "G4_FEATURES", "revision_sample", "one_hot", "pit_counts", "company_counts3",
           "predict_g0", "predict_g1", "predict_g2", "predict_g3", "beat_rate", "feature_matrix", "predict_g4",
           "predict_g5", "transition_table"]

CLASSES = ("lower", "maintain", "raise")
THRESHOLD = 0.005
YEAR = 365.25
_T0 = np.datetime64("2000-01-01")


def revision_sample(ev: pd.DataFrame) -> pd.DataFrame:
    """Announcements with fiscal-year EPS guidance and earlier guidance for the same fiscal year (all companies;
    S&P 500 membership is applied at evaluation, as in the main study)."""
    d = ev[ev.fy_eps_guide_mid.notna() & ev.fy_eps_prev_guide_mid.notna()].copy()
    d["guide_change"] = d.fy_eps_guide_mid - d.fy_eps_prev_guide_mid
    d["y"] = np.select([d.guide_change < -THRESHOLD, d.guide_change > THRESHOLD], [0, 2], 1).astype(int)
    return d.sort_values(["anndats", "ticker"]).reset_index(drop=True)


def one_hot(y, k: int = 3) -> np.ndarray:
    return np.eye(k)[np.asarray(y, dtype=int)]


def _yrs(dates) -> np.ndarray:
    return (np.asarray(dates, dtype="datetime64[D]") - _T0).astype(float) / YEAR


def pit_counts(hist: pd.DataFrame, Y: np.ndarray, q: pd.DataFrame, half_life: float | None):
    r"""Point-in-time discounted outcome counts.

    For each query row (``ticker``, ``origin``, ``anndats``) sum the outcome vectors ``Y`` of the same ticker's
    history rows announced strictly before the query's origin, each weighted by :math:`e^{-\lambda(t_q - t_i)}` with
    :math:`\lambda = \ln 2/h` and :math:`t_q` the query's announcement date. Uses cumulative sums of
    :math:`Y_i e^{\lambda t_i}` (times measured from 2000, so the exponent stays small) and one ``searchsorted`` per
    ticker. Returns (counts ``(n_q, K)``, raw undiscounted number of history rows).
    """
    lam = 0.0 if half_life is None else np.log(2.0) / half_life
    Y = np.asarray(Y, dtype=float)
    K = Y.shape[1]
    out = np.zeros((len(q), K))
    raw = np.zeros(len(q))
    h_day = hist.anndats.to_numpy(dtype="datetime64[D]")
    h_t = _yrs(h_day)
    q_org = q.origin.to_numpy(dtype="datetime64[D]")
    q_t = _yrs(q.anndats)
    h_groups = hist.groupby("ticker", sort=False).indices
    for tk, qi in q.groupby("ticker", sort=False).indices.items():
        hi = h_groups.get(tk)
        if hi is None:
            continue
        hi = hi[np.argsort(h_day[hi], kind="stable")]
        cum = np.vstack([np.zeros(K), np.cumsum(np.exp(lam * h_t[hi])[:, None] * Y[hi], axis=0)])
        pos = np.searchsorted(h_day[hi], q_org[qi], side="left")         # rows announced before the origin
        out[qi] = cum[pos] * np.exp(-lam * q_t[qi])[:, None]
        raw[qi] = pos
    return out, raw


def company_counts3(d: pd.DataFrame, half_life: float | None):
    """Each event's company's discounted (lower, maintain, raise) counts before its origin."""
    return pit_counts(d, one_hot(d.y), d, half_life)


def predict_g0(d: pd.DataFrame) -> np.ndarray:
    return np.full((len(d), 3), 1.0 / 3.0)


def predict_g1(d: pd.DataFrame, half_life: float | None, members: np.ndarray) -> np.ndarray:
    """Pooled Dirichlet(1,1,1) posterior mean from S&P-member revisions announced before each year's start."""
    out = np.full((len(d), 3), np.nan)
    lam = 0.0 if half_life is None else np.log(2.0) / half_life
    years = d.anndats.dt.year.to_numpy()
    Yoh = one_hot(d.y)
    for Y in np.unique(years):
        cut = np.datetime64(f"{Y}-01-01")
        past = (d.anndats.to_numpy(dtype="datetime64[D]") < cut) & members
        if not past.any():
            continue
        w = np.exp(-lam * (_yrs(cut) - _yrs(d.anndats[past])))
        c = (w[:, None] * Yoh[past]).sum(axis=0)
        out[years == Y] = (1.0 + c) / (3.0 + w.sum())
    return out


def predict_g2(counts) -> np.ndarray:
    c, _ = counts
    return (1.0 + c) / (3.0 + c.sum(axis=1, keepdims=True))


@dataclass
class G3Fit:
    year: int
    alpha: list
    mean: list
    concentration: float
    n_companies: int


def _records_at(d: pd.DataFrame, Y: int, half_life: float | None, min_events: int = 3) -> np.ndarray:
    """Companies' discounted counts of revisions announced before 1 January of year Y (>= min_events raw)."""
    cut = np.datetime64(f"{Y}-01-01")
    past = d[d.anndats.to_numpy(dtype="datetime64[D]") < cut]
    if past.empty:
        return np.zeros((0, 3))
    lam = 0.0 if half_life is None else np.log(2.0) / half_life
    w = np.exp(-lam * (_yrs(cut) - _yrs(past.anndats)))
    g = pd.DataFrame(w[:, None] * one_hot(past.y), columns=list(CLASSES))
    g["raw"] = 1.0
    g["ticker"] = past.ticker.to_numpy()
    agg = g.groupby("ticker")[list(CLASSES) + ["raw"]].sum()
    return agg.loc[agg.raw >= min_events, list(CLASSES)].to_numpy()


def predict_g3(d: pd.DataFrame, half_life: float | None, counts, fits: list | None = None,
               min_companies: int = 20) -> np.ndarray:
    """Hierarchical Dirichlet-multinomial: population alpha by empirical Bayes at each year start, company
    posterior predictive from its own point-in-time counts."""
    c, _ = counts
    out = np.full((len(d), 3), np.nan)
    years = d.anndats.dt.year.to_numpy()
    for Y in np.unique(years):
        recs = _records_at(d, int(Y), half_life)
        if recs.shape[0] < min_companies:
            continue
        eb = dirichlet_multinomial_empirical_bayes(recs)
        a = eb["alpha"]
        sel = years == Y
        out[sel] = (a[None, :] + c[sel]) / (a.sum() + c[sel].sum(axis=1, keepdims=True))
        if fits is not None:
            fits.append(G3Fit(int(Y), a.tolist(), eb["mean"].tolist(), float(eb["concentration"]), int(recs.shape[0])))
    return out


# ----------------------------------------------------------------------------------------------- features
G4_FEATURES = ["g3_direction", "beat_rate", "rev3m", "updown", "disp", "log_mcap"]


def beat_rate(ev: pd.DataFrame, d: pd.DataFrame, half_life: float = 3.0) -> np.ndarray:
    """Company's own EPS-beat rate before each event's origin: Beta(1,1) posterior mean of its discounted record
    over every earlier announcement with an observed EPS beat/miss (the B2 forecast with a 3-year half-life)."""
    hist = BM.target_sample(ev, "eps_beat")
    yb = hist.y.to_numpy(dtype=float)
    c, _ = pit_counts(hist, np.column_stack([yb, 1.0 - yb]), d, half_life)
    return (1.0 + c[:, 0]) / (2.0 + c.sum(axis=1))


def feature_matrix(ev: pd.DataFrame, d: pd.DataFrame, g3: np.ndarray) -> pd.DataFrame:
    """G4/G5 features, all known at the origin. Consensus features describe the quarterly EPS consensus three days
    before the announcement (the same definitions as the beat models)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        price = d.price_origin
        disp = np.log(1e-4 + (d.eps_stdev / price).clip(lower=0))
        rev = (d.eps_meanest - d.eps_lag_meanest) / price
        updown = (d.eps_numup - d.eps_numdown) / d.eps_numest.clip(lower=1)
    return pd.DataFrame({"g3_direction": g3[:, 2] - g3[:, 0], "beat_rate": beat_rate(ev, d), "rev3m": rev,
                         "updown": updown, "disp": disp, "log_mcap": d.log_mcap}, index=d.index)


# ------------------------------------------------------------------------------------------ G4 / G5 models
def predict_g4(d: pd.DataFrame, X: pd.DataFrame, years: list[int], seed: int = 0, n_draws: int = 400,
               n_warmup: int = 400, n_chains: int = 2, store: dict | None = None) -> np.ndarray:
    """Bayesian ordered logit, refitted at each year start by this project's HMC on earlier S&P-member revisions."""
    from ..inference import diagnostics as dg
    out = np.full((len(d), 3), np.nan)
    yr = d.anndats.dt.year.to_numpy()
    ok = X.g3_direction.notna().to_numpy()
    for Y in years:
        tr = (d.anndats < pd.Timestamp(f"{Y}-01-01")).to_numpy() & ok & d.sp500.to_numpy()
        te = (yr == Y) & ok
        if tr.sum() < 500 or te.sum() == 0:
            continue
        Ztr, Zte = BM._standardize(X[tr], X[te])
        f = ordered_logit(Ztr.to_numpy(), d.y.to_numpy()[tr])
        draws, res = run_hmc_chains(f, np.zeros(f.dim), n_chains=n_chains, seed=seed + Y, n_draws=n_draws,
                                    n_warmup=n_warmup, path_length=1.5)
        flat = draws.reshape(-1, f.dim)
        out[te] = f.probs(flat, Zte.to_numpy())
        if store is not None:
            p = Ztr.shape[1]
            c1 = flat[:, p]
            c2 = c1 + np.exp(flat[:, p + 1])
            store[int(Y)] = {
                "features": list(X.columns), "n_train": int(tr.sum()),
                "beta_mean": flat[:, :p].mean(axis=0).tolist(), "beta_sd": flat[:, :p].std(axis=0).tolist(),
                "beta_q05": np.quantile(flat[:, :p], 0.05, axis=0).tolist(),
                "beta_q95": np.quantile(flat[:, :p], 0.95, axis=0).tolist(),
                "cut1_mean": float(c1.mean()), "cut2_mean": float(c2.mean()),
                "rhat_max": float(max(dg.rhat(draws[:, :, j]) for j in range(f.dim))),
                "ess_bulk_min": float(min(dg.ess_bulk(draws[:, :, j]) for j in range(f.dim))),
                "divergent": int(sum(r.n_divergent for r in res)),
                "step_size": float(np.mean([r.step_size for r in res])),
            }
    return out


def predict_g5(d: pd.DataFrame, X: pd.DataFrame, years: list[int], C: float) -> np.ndarray:
    """scikit-learn multinomial logistic regression on the G4 features (no ordering), refitted each year."""
    from sklearn.linear_model import LogisticRegression
    out = np.full((len(d), 3), np.nan)
    yr = d.anndats.dt.year.to_numpy()
    ok = X.g3_direction.notna().to_numpy()
    for Y in years:
        tr = (d.anndats < pd.Timestamp(f"{Y}-01-01")).to_numpy() & ok & d.sp500.to_numpy()
        te = (yr == Y) & ok
        if tr.sum() < 500 or te.sum() == 0:
            continue
        Ztr, Zte = BM._standardize(X[tr], X[te])
        clf = LogisticRegression(C=C, max_iter=2000)
        clf.fit(Ztr.to_numpy(), d.y.to_numpy()[tr])
        P = np.zeros((int(te.sum()), 3))
        P[:, clf.classes_] = clf.predict_proba(Zte.to_numpy())
        out[te] = P
    return out


# --------------------------------------------------------------------------------------------- descriptive
def transition_table(d: pd.DataFrame, mask: np.ndarray) -> dict:
    """P(this revision | the company's previous revision), for events in ``mask`` whose previous revision (any
    period) was announced before the origin. Descriptive only."""
    prev = d.groupby("ticker").y.shift(1)
    prev_ann = d.groupby("ticker").anndats.shift(1)
    ok = mask & prev.notna().to_numpy() & (prev_ann < d.origin).to_numpy()
    tab = pd.crosstab(prev[ok].astype(int), d.y[ok]).reindex(index=[0, 1, 2], columns=[0, 1, 2], fill_value=0)
    rows = {}
    for i, lab in enumerate(CLASSES):
        n = int(tab.loc[i].sum())
        rows[lab] = {"n": n, **{c: (float(tab.loc[i, j] / n) if n else None) for j, c in enumerate(CLASSES)}}
    return {"after": rows, "n": int(ok.sum())}
