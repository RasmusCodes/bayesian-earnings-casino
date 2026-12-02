r"""Walk-forward distributions of earnings surprises: S0 normal, S1 Student-t, S2 hierarchical Student-t.

S2 is fitted in two layers:

1. Each year, the **population** - :math:`\mu_0, \tau` (spread of company mean surprises), :math:`m, \omega`
   (spread of company log-scales) and the tail :math:`\nu` - by ``gibbs_hierarchical_t`` on every earlier event.
2. At each forecast origin, the **company's** posterior over :math:`(\mu_i, \log\sigma_i)` on a grid, given the
   population as prior and the company's own earlier surprises (Student-t likelihood). The grid log-likelihood is
   accumulated one announcement at a time, so updating within the year costs one grid evaluation per event.

The predictive distribution is the posterior mixture of Student-t's, so it carries both the company's estimated
bias and the uncertainty about it: with no history it is the population predictive, with a long consistent record
it is concentrated around the company's own typical surprise.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import special, stats

from ..inference.gibbs import gibbs_hierarchical_t
from . import metrics as M

__all__ = ["SURPRISE_TARGETS", "surprise_sample", "predict_s0", "predict_s1", "predict_s2"]

#: key -> (column, measure prefix, trim bound)
SURPRISE_TARGETS = {"rev": ("rev_surp_pct", "sal", 0.5), "eps": ("eps_surp_price", "eps", 0.1),
                    "gm": ("gm_surp_pp", "grm", 10.0)}
QUANTS = (0.025, 0.1, 0.5, 0.9, 0.975)


def surprise_sample(ev: pd.DataFrame, key: str) -> tuple[pd.DataFrame, dict]:
    col, m, cap = SURPRISE_TARGETS[key]
    d = ev[ev[col].notna() & (ev[f"{m}_numest"] >= 2)].copy()
    if m == "eps":
        d = d[(d.split_flag.fillna(0) == 0) & (d.price_origin > 1)]
    d["y"] = d[col].astype(float)
    # trimmed observations are kept as rows (they still get forecasts, e.g. for the decision test) but never
    # enter any model's training data or the pre-registered evaluation sample
    d["keep"] = d.y.abs() <= cap
    info = {"n_before_trim": int(len(d)), "n_after_trim": int(d.keep.sum()), "trim_bound": cap}
    return d.sort_values(["anndats", "ticker"]).reset_index(drop=True), info


def _empty(n):
    return {k: np.full(n, np.nan) for k in ("mean", "median", "crps", "logscore", "pit", "q025", "q10", "q90", "q975",
                                            "p_pos", "sd")}


def _fill_param(out, sel, y, dist, crps):
    out["mean"][sel] = dist.mean()
    out["median"][sel] = dist.median()
    out["crps"][sel] = crps
    out["logscore"][sel] = dist.logpdf(y)
    out["pit"][sel] = dist.cdf(y)
    for q, k in zip(QUANTS, ("q025", "q10", "median", "q90", "q975")):
        out[k][sel] = dist.ppf(q)
    out["p_pos"][sel] = dist.sf(0.0)
    out["sd"][sel] = dist.std()


def predict_s0(d: pd.DataFrame, years, members: np.ndarray) -> dict:
    out = _empty(len(d))
    yr = d.anndats.dt.year.to_numpy()
    y = d.y.to_numpy()
    keep = d.keep.to_numpy()
    for Y in years:
        tr = (d.anndats < pd.Timestamp(f"{Y}-01-01")).to_numpy() & members & keep
        sel = yr == Y
        if tr.sum() < 200 or not sel.any():
            continue
        mu, sd = y[tr].mean(), y[tr].std(ddof=1)
        _fill_param(out, sel, y[sel], stats.norm(mu, sd), M.crps_normal(y[sel], mu, sd))
    return out


def predict_s1(d: pd.DataFrame, years, members: np.ndarray, fits: dict | None = None) -> dict:
    out = _empty(len(d))
    yr = d.anndats.dt.year.to_numpy()
    y = d.y.to_numpy()
    keep = d.keep.to_numpy()
    for Y in years:
        tr = (d.anndats < pd.Timestamp(f"{Y}-01-01")).to_numpy() & members & keep
        sel = yr == Y
        if tr.sum() < 200 or not sel.any():
            continue
        df, loc, scale = stats.t.fit(y[tr])
        df = max(df, 1.05)
        _fill_param(out, sel, y[sel], stats.t(df, loc, scale), M.crps_t(y[sel], loc, scale, df))
        if fits is not None:
            fits[int(Y)] = {"df": float(df), "loc": float(loc), "scale": float(scale)}
    return out


def _mixture_summary(w, mu, sig, nu, y, rng, n_draws=3000):
    """Predictive quantities of a Student-t mixture (weights w over grid points (mu, sig), common nu)."""
    z = (y - mu) / sig
    pdf = np.sum(w * stats.t.pdf(z, nu) / sig)
    cdf = np.sum(w * stats.t.cdf(z, nu))
    idx = rng.choice(w.size, size=n_draws, p=w)
    draws = mu[idx] + sig[idx] * rng.standard_t(nu, size=n_draws)
    q = np.quantile(draws, QUANTS)
    mean = float(np.sum(w * mu))
    var = float(np.sum(w * (sig ** 2 * nu / (nu - 2) + mu ** 2)) - mean ** 2) if nu > 2 else float("nan")
    p_pos = float(np.sum(w * stats.t.sf(-mu / sig, nu)))
    return {"mean": mean, "median": q[2], "crps": M.crps_sample(y, draws), "logscore": float(np.log(max(pdf, 1e-300))),
            "pit": float(cdf), "q025": q[0], "q10": q[1], "q90": q[3], "q975": q[4], "p_pos": p_pos,
            "sd": float(np.sqrt(var)) if np.isfinite(var) else float("nan"),
            "qf": np.quantile(draws, QF_LEVELS)}


#: probability levels at which each event's predictive quantile function is stored (for joint simulation)
QF_LEVELS = (np.arange(200) + 0.5) / 200


def predict_s2(d: pd.DataFrame, years, members: np.ndarray, seed: int = 0, n_mu: int = 41, n_sig: int = 31,
               fits: dict | None = None, gibbs_draws: int = 600, gibbs_warmup: int = 400,
               return_draws: bool = False) -> dict:
    """Hierarchical Student-t predictive for every event in ``years``."""
    out = _empty(len(d))
    yr = d.anndats.dt.year.to_numpy()
    y = d.y.to_numpy()
    t_ann = d.anndats.to_numpy(dtype="datetime64[D]")
    t_org = d.origin.to_numpy(dtype="datetime64[D]")
    tick = d.ticker.to_numpy()
    keep = d.keep.to_numpy()
    rng = np.random.default_rng(seed)
    for Y in years:
        cut = np.datetime64(f"{Y}-01-01")
        tr = (t_ann < cut) & keep
        sel = np.flatnonzero(yr == Y)
        if tr.sum() < 500 or sel.size == 0:
            continue
        codes, uniq = pd.factorize(tick[tr])
        res = gibbs_hierarchical_t(y[tr], codes, len(uniq), gibbs_draws, np.random.default_rng(seed + int(Y)),
                                   n_warmup=gibbs_warmup)
        hp = {k: float(np.mean(res.draws[k])) for k in ("mu0", "tau", "m", "omega")}
        nu = float(np.median(res.draws["nu"]))
        if fits is not None:
            fits[int(Y)] = {**hp, "nu": nu, "n_obs": int(tr.sum()), "n_companies": int(len(uniq)),
                            "sigma_accept": float(res.info["sigma_accept"])}
        mu_g = hp["mu0"] + hp["tau"] * np.linspace(-5, 5, n_mu)
        sig_g = np.exp(hp["m"] + hp["omega"] * np.linspace(-4, 4, n_sig))
        MU, SIG = np.meshgrid(mu_g, sig_g, indexing="ij")
        MU, SIG = MU.ravel(), SIG.ravel()
        log_prior = (-0.5 * ((MU - hp["mu0"]) / hp["tau"]) ** 2 - 0.5 * ((np.log(SIG) - hp["m"]) / hp["omega"]) ** 2)
        # events of this year, processed company by company in time order
        sel_df = pd.DataFrame({"i": sel, "tick": tick[sel]})
        for tk, grp in sel_df.groupby("tick", sort=False):
            hist_idx = np.flatnonzero((tick == tk) & tr)
            L = np.zeros(MU.size)
            if hist_idx.size:
                L += np.sum(stats.t.logpdf((y[hist_idx][None, :] - MU[:, None]) / SIG[:, None], nu)
                            - np.log(SIG)[:, None], axis=1)
            folded = set(hist_idx.tolist())
            pending = [j for j in np.flatnonzero((tick == tk) & keep) if j not in folded and t_ann[j] >= cut]
            pending.sort(key=lambda j: t_ann[j])
            for i in sorted(grp.i.to_numpy(), key=lambda j: t_ann[j]):
                # fold in this year's earlier announcements of the company that precede the origin
                while pending and t_ann[pending[0]] < t_org[i]:
                    j = pending.pop(0)
                    L += stats.t.logpdf((y[j] - MU) / SIG, nu) - np.log(SIG)
                lp = log_prior + L
                w = np.exp(lp - lp.max())
                w /= w.sum()
                s = _mixture_summary(w, MU, SIG, nu, y[i], rng)
                qf = s.pop("qf")
                for k, v in s.items():
                    out[k][i] = v
                if return_draws:
                    out.setdefault("qf", np.full((len(d), QF_LEVELS.size), np.nan))[i] = qf
    return out
