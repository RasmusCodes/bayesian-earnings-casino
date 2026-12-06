r"""Synthetic earnings panels with known answers - the "no credentials" mode and the test bed.

The generating process is exactly the hierarchical model the research fits, so every estimator can be checked
against the truth:

.. math::
    \mu_i \sim N(\mu_0, \tau^2),\quad \log\sigma_i \sim N(m, \omega^2),\quad
    s_{it} = \mu_i + \sigma_i\,\varepsilon_{it},\ \varepsilon_{it} \sim t_\nu,

where :math:`s_{it}` is company *i*'s revenue surprise in quarter *t* (actual / consensus - 1). A beat is
:math:`s_{it} > 0`, so the true beat probability is :math:`P_i = F_{t_\nu}(\mu_i/\sigma_i)`. EPS surprises are a
noisy, positively correlated copy of the revenue surprise (scaled to a price), and announcement returns follow a
piecewise-linear reaction with Student-t noise. A slow upward drift in the population mean can be switched on to
mimic the rising beat rates seen in real data.

What the announcement return reacts to is set by ``market``. With ``"naive"`` (the default) it reacts to the whole
surprise, including the part a company's habit makes predictable (:math:`\mu_i`), so a forecaster who knows the habit
can earn from it. With ``"priced"`` it reacts only to the unpredictable part, :math:`s_{it} - \mu_i` for revenue and
the EPS surprise minus its predictable :math:`0.25\,\mu_i`, so the same forecast earns nothing (the test bed for
section F). Both markets use the same random draws: the events and the noise are identical.

``synthetic_panel`` returns a DataFrame with the same column names as ``bec.data.panel.build_panel`` (only the
columns the research uses), plus a ``truth`` dict. ``true_surprise_quantiles`` gives every event's true predictive
distributions. ``add_guidance`` adds full-year guidance revisions with known probabilities and an announcement return
that prices them (the test bed for sections I and J).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["synthetic_panel", "true_surprise_quantiles", "add_guidance"]


def synthetic_panel(n_companies: int = 300, start: str = "2004-01-01", n_quarters: int = 88, seed: int = 0,
                    mu0: float = 0.008, tau: float = 0.01, m: float = np.log(0.025), omega: float = 0.5, nu: float = 4.0,
                    drift_per_year: float = 0.0, eps_rev_corr: float = 0.4,
                    reaction: tuple[float, float, float, float] = (-0.002, 2.5, 1.5, 0.5),
                    market: str = "naive") -> tuple[pd.DataFrame, dict]:
    if market not in ("naive", "priced"):
        raise ValueError("market must be 'naive' or 'priced'")
    rng = np.random.default_rng(seed)
    mu_i = rng.normal(mu0, tau, n_companies)
    sig_i = np.exp(rng.normal(m, omega, n_companies))
    rows = []
    q_ends = pd.date_range(start, periods=n_quarters, freq="QE")
    price = np.exp(rng.normal(np.log(60), 0.6, n_companies))
    revenue0 = np.exp(rng.normal(np.log(2000), 1.0, n_companies))
    sectors = rng.choice([str(s) for s in (10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60)], n_companies)
    c0, b_pos, b_neg, b_rev = reaction
    for t, qe in enumerate(q_ends):
        drift = drift_per_year * t / 4.0
        eps_t = stats.t.rvs(nu, size=n_companies, random_state=rng)
        s = mu_i + drift + sig_i * eps_t
        e_eps = eps_rev_corr * eps_t + np.sqrt(1 - eps_rev_corr ** 2) * rng.standard_normal(n_companies)
        eps_surp_price = 0.25 * (mu_i + drift) + 0.0015 * e_eps * (sig_i / np.exp(m))
        ann = qe + pd.Timedelta(days=int(rng.integers(20, 45)))
        cons_rev = revenue0 * (1.015 ** t) * np.exp(rng.normal(0, 0.03, n_companies))
        actual_rev = cons_rev * (1 + s)
        cons_eps = 0.012 * price
        actual_eps = cons_eps + eps_surp_price * price
        if market == "naive":                               # the whole surprise is news
            x_eps, x_rev = eps_surp_price, s
        else:                                               # only the part the company's habit does not predict
            x_eps, x_rev = eps_surp_price - 0.25 * (mu_i + drift), s - (mu_i + drift)
        car = (c0 + b_pos * np.maximum(x_eps, 0) + b_neg * np.minimum(x_eps, 0) + b_rev * x_rev
               + 0.04 * stats.t.rvs(4, size=n_companies, random_state=rng))
        for i in range(n_companies):
            rows.append({"ticker": f"SYN{i:03d}", "pends": qe, "anndats": ann, "origin": ann - pd.Timedelta(days=3),
                         "sp500": True, "split_flag": 0.0, "price_origin": price[i], "log_mcap": np.log(price[i] * 1e5),
                         "gsector": sectors[i], "day0_offset": 0.0, "half_spread": 0.0004,
                         "eps_actual": actual_eps[i], "eps_meanest": cons_eps[i], "eps_stdev": 0.002 * price[i],
                         "eps_numest": 12.0, "eps_numup": 2.0, "eps_numdown": 2.0, "eps_lag_meanest": cons_eps[i],
                         "sal_actual": actual_rev[i], "sal_meanest": cons_rev[i], "sal_stdev": 0.01 * cons_rev[i],
                         "sal_numest": 12.0, "sal_numup": 2.0, "sal_numdown": 2.0, "sal_lag_meanest": cons_rev[i],
                         "car_0_1": car[i], "car_pre": 0.0, "eps_rev_3m": 0.0})
    df = pd.DataFrame(rows)
    df["eps_beat"] = (df.eps_actual > df.eps_meanest).astype(float)
    df["rev_beat"] = (df.sal_actual > df.sal_meanest).astype(float)
    df["rev_surp_pct"] = df.sal_actual / df.sal_meanest - 1
    df["eps_surp_price"] = (df.eps_actual - df.eps_meanest) / df.price_origin
    for c in ("grm_meanest", "grm_numest", "gm_surp_pp", "gm_miss", "ebi_meanest", "ebi_numest", "ebitda_beat",
              "guide_eps_vs_cons", "guide_sal_vs_cons", "guide_grm_mid", "nextq_sal_guide_surp", "nextq_eps_guide_surp",
              "fy_eps_guide_surp"):
        df[c] = np.nan
    df["year"] = df.anndats.dt.year
    truth = {"mu_i": mu_i, "sigma_i": sig_i, "p_beat_i": stats.t.cdf(mu_i / sig_i, nu), "mu0": mu0, "tau": tau,
             "m": m, "omega": omega, "nu": nu, "reaction": reaction, "tickers": [f"SYN{i:03d}" for i in range(n_companies)],
             "eps_rev_corr": eps_rev_corr, "drift_per_year": drift_per_year, "first_quarter_end": str(q_ends[0].date()),
             "market": market}
    return df.sort_values(["anndats", "ticker"]).reset_index(drop=True), truth


def true_surprise_quantiles(ev: pd.DataFrame, truth: dict, levels, n_mc: int = 400_000, seed: int = 0) -> dict:
    r"""The predictive distributions of a forecaster who knows every company's habit (section F's test bed).

    Revenue surprise :math:`s = \mu_{it} + \sigma_i t_\nu`; EPS surprise / price
    :math:`0.25\,\mu_{it} + 0.0015\,(\sigma_i / e^m)\, e` with :math:`e = \rho\, t_\nu + \sqrt{1-\rho^2}\, z`, sharing the
    revenue surprise's :math:`t_\nu` draw (:math:`\mu_{it}` includes any drift). Returns (events, levels) quantile
    matrices ``"eps"`` and ``"rev"`` for the rows of ``ev``, and ``"rank_corr"``, the Spearman correlation of the two
    surprises for a given company (the input section F turns into its Gaussian copula). The quantiles of :math:`e`
    come from ``n_mc`` simulated draws.
    """
    levels = np.asarray(levels, dtype=float)
    rng = np.random.default_rng(seed)
    nu, rho = truth["nu"], truth["eps_rev_corr"]
    t = rng.standard_t(nu, n_mc)
    e = rho * t + np.sqrt(1.0 - rho ** 2) * rng.standard_normal(n_mc)
    q_t, q_e = stats.t.ppf(levels, nu), np.quantile(e, levels)
    first = pd.Timestamp(truth["first_quarter_end"])
    quarter = ((ev.pends.dt.year - first.year) * 4 + (ev.pends.dt.quarter - first.quarter)).to_numpy()
    mu = (ev.ticker.map(dict(zip(truth["tickers"], truth["mu_i"]))).to_numpy(dtype=float)
          + truth["drift_per_year"] * quarter / 4.0)
    sig = ev.ticker.map(dict(zip(truth["tickers"], truth["sigma_i"]))).to_numpy(dtype=float)
    return {"rev": mu[:, None] + sig[:, None] * q_t[None, :],
            "eps": 0.25 * mu[:, None] + 0.0015 * (sig / np.exp(truth["m"]))[:, None] * q_e[None, :],
            "rank_corr": float(stats.spearmanr(e, t).statistic)}


def add_guidance(ev: pd.DataFrame, seed: int = 0, alpha: tuple[float, float, float] = (1.5, 4.0, 2.5),
                 signal: float = 0.8, share_guiding: float = 0.6, b_u: float = 2.0,
                 market: str = "priced") -> tuple[pd.DataFrame, dict]:
    r"""Full-year EPS guidance revisions with known probabilities, and an announcement return that reacts to them.

    A share of the companies guide at every announcement. Company *i*'s revision habit over (lower, maintain, raise)
    is :math:`\theta_i \sim \mathrm{Dir}(\alpha)`, the hierarchical model that G3 fits. A public signal :math:`z`,
    known before the forecast origin (the three-month consensus revision, through ``eps_lag_meanest``), tilts it:
    :math:`P(k) \propto \theta_{ik}\, e^{\,\mathrm{signal}\cdot z\,(k-1)}`. The market knows :math:`\theta_i` and
    :math:`z`, so its expectation of the direction is :math:`E_m = P(\text{raise}) - P(\text{lower})`.

    * ``market="priced"``: CAR[0,+1] gains :math:`b_u (d - E_m)` percentage points. Section J's regression then
      gives :math:`b_e = 0` with the true probabilities and :math:`b_u (1 - k)` with a forecast whose calibration
      slope is *k* (:mod:`bec.research.guidance_pricing`).
    * ``market="naive"``: CAR[0,+1] gains :math:`b_u d`, a market that treats every revision as news
      (:math:`b_e = b_u`).

    Analysts' full-year consensus anticipates half of the expected revision. The true probabilities are kept in
    ``true_p_lower``, ``true_p_maintain`` and ``true_p_raise``.
    """
    if market not in ("priced", "naive"):
        raise ValueError("market must be 'priced' or 'naive'")
    rng = np.random.default_rng([seed, 7])
    out = ev.copy()
    tickers = np.unique(out.ticker.to_numpy())
    idx = np.searchsorted(tickers, out.ticker.to_numpy())
    theta = rng.dirichlet(alpha, size=tickers.size)
    guides = rng.random(tickers.size) < share_guiding
    n = len(out)
    z = rng.standard_normal(n)
    logit = np.log(theta[idx]) + signal * z[:, None] * np.array([-1.0, 0.0, 1.0])
    P = np.exp(logit - logit.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    y = (rng.random(n)[:, None] > np.cumsum(P, axis=1)[:, :2]).sum(axis=1)       # 0 lower, 1 maintain, 2 raise
    d = y - 1.0
    em = P[:, 2] - P[:, 0]
    g = guides[idx]
    price = out.price_origin.to_numpy(dtype=float)
    prev = np.round(0.048 * price, 2)                                             # previous guidance midpoint
    step = np.maximum(0.02, np.round(0.002 * price, 2))                           # well beyond the half-cent threshold
    new = prev + d * step
    cons = prev + 0.5 * step * em                                                 # consensus at the announcement
    nan = np.full(n, np.nan)
    out["fy_eps_prev_guide_mid"] = np.where(g, prev, nan)
    out["fy_eps_guide_mid"] = np.where(g, new, nan)
    out["fy_eps_guide_rev"] = np.where(g, (new - prev) / price, nan)
    out["fy_eps_guide_surp"] = np.where(g, (new - cons) / price, nan)
    out["eps_lag_meanest"] = out.eps_meanest - 0.002 * price * z                  # rev3m = 0.002 z
    news = d - em if market == "priced" else d
    out["car_0_1"] = out.car_0_1 + np.where(g, b_u / 100.0 * news, 0.0)
    out["car_m1_1"] = out.car_0_1 + 0.01 * rng.standard_normal(n)
    out["car_post"] = 0.08 * rng.standard_t(4, size=n) / np.sqrt(2.0)
    for k, lab in enumerate(("lower", "maintain", "raise")):
        out[f"true_p_{lab}"] = np.where(g, P[:, k], nan)
    truth = {"alpha": list(alpha), "signal": signal, "share_guiding": share_guiding, "b_u": b_u, "market": market,
             "b_e_with_true_probabilities": 0.0 if market == "priced" else b_u,
             "guiding_companies": int(guides.sum()), "companies": int(tickers.size)}
    return out, truth
