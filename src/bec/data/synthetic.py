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

``synthetic_panel`` returns a DataFrame with the same column names as ``bec.data.panel.build_panel`` (only the
columns the research uses), plus a ``truth`` dict.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["synthetic_panel"]


def synthetic_panel(n_companies: int = 300, start: str = "2004-01-01", n_quarters: int = 88, seed: int = 0,
                    mu0: float = 0.008, tau: float = 0.01, m: float = np.log(0.025), omega: float = 0.5, nu: float = 4.0,
                    drift_per_year: float = 0.0, eps_rev_corr: float = 0.4,
                    reaction: tuple[float, float, float, float] = (-0.002, 2.5, 1.5, 0.5)) -> tuple[pd.DataFrame, dict]:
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
        car = (c0 + b_pos * np.maximum(eps_surp_price, 0) + b_neg * np.minimum(eps_surp_price, 0) + b_rev * s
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
             "m": m, "omega": omega, "nu": nu, "reaction": reaction, "tickers": [f"SYN{i:03d}" for i in range(n_companies)]}
    return df.sort_values(["anndats", "ticker"]).reset_index(drop=True), truth
