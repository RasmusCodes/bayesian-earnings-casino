r"""Scenario engine: thousands of joint draws of a company's next quarter, compared with expectations, explained by
sensitivity analysis and carried into a valuation.

Pipeline for one company:

1. ``prepare_history`` - the quarterly history (SEC XBRL or any CSV with the same columns), optional masking of
   growth observations distorted by an acquisition.
2. ``bec.forecast.drivers.fit_drivers`` - a Bayesian regression per driver plus a copula correlation between their
   innovations.
3. ``run`` - simulate, map through the accounting identities, and summarise: quantiles, histograms, probability of
   beating / missing each expectation, the distribution of the surprise (outcome / expectation - 1).
4. ``sensitivity`` - which driver explains the uncertainty of EPS or revenue: rank correlation, the correlation
   ratio :math:`\eta^2 = \mathrm{var}(E[Y\mid X_j]) / \mathrm{var}(Y)` (estimated by binning the simulation - it
   includes effects that travel through correlated drivers), and a tornado of E[Y] when one driver sits in its
   bottom vs top decile.
5. ``valuation`` - a discounted-cash-flow value per draw, so near-term scenarios map to value scenarios.

Valuation is deliberately simple and every dial is explicit (``ValuationDials``): next year's growth comes from the
simulated quarter, fades linearly to terminal growth over five years; the EBIT margin moves from the simulated
quarter's margin to an uncertain long-run margin; free cash flow follows the value-driver formula
:math:`FCF = NOPAT(1 - g/\text{ROIC})`; terminal value :math:`NOPAT_6(1-g_\infty/\text{ROIC})/(r-g_\infty)`. It is an
illustration of how outcome uncertainty propagates into value, not a price target.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

from .accounting import income_statement
from .drivers import DEFAULT_SPECS, DriverSet, fit_drivers

__all__ = ["Expectation", "prepare_history", "run", "sensitivity", "ValuationDials", "valuation", "naive_benchmark",
           "OUTCOME_LABELS"]

OUTCOME_LABELS = {"revenue": "Revenue", "gross_margin": "Gross margin", "opex": "Operating expenses",
                  "ebit": "EBIT", "ebitda": "EBITDA", "operating_margin": "Operating margin",
                  "net_income": "Net income", "eps_gaap": "EPS (GAAP)", "eps": "EPS (adjusted)", "fcf": "Free cash flow"}
SUMMARY_OUTCOMES = ["revenue", "gross_margin", "opex", "ebit", "ebitda", "operating_margin", "net_income", "eps_gaap",
                    "fcf"]
QUANTILES = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)


@dataclass
class Expectation:
    measure: str
    value: float
    kind: str = "user"            # guidance | consensus | naive | user
    period: str = ""
    source: str = ""
    unit: str = ""


def prepare_history(hist: pd.DataFrame, history_start: str | None = None,
                    mask_growth_before: str | None = None) -> pd.DataFrame:
    h = hist.copy()
    h["period_end"] = pd.to_datetime(h.period_end)
    h = h.sort_values("period_end")
    if history_start:
        # keep four extra quarters so the first year-over-year growth rates exist
        cut = pd.Timestamp(history_start) - pd.DateOffset(months=12)
        h = h[h.period_end >= cut]
        h["obs_ok"] = h.period_end >= pd.Timestamp(history_start)
    if mask_growth_before:
        h["growth_ok"] = h.period_end >= pd.Timestamp(mask_growth_before)
    return h.reset_index(drop=True)


def naive_benchmark(hist: pd.DataFrame, measure: str) -> float | None:
    """Same quarter last year grown at the trailing four-quarter year-over-year growth: a transparent stand-in
    when no guidance or consensus is available (clearly labelled 'naive' everywhere it is shown)."""
    h = hist.sort_values("period_end")
    if measure == "revenue" and len(h) >= 8:
        r = h.revenue.to_numpy()
        g = r[-4:].sum() / r[-8:-4].sum() - 1.0
        return float(r[-4] * (1.0 + g))
    if measure in ("gross_margin", "operating_margin") and len(h) >= 4:
        col = "gross_margin" if measure == "gross_margin" else None
        if col:
            return float(h[col].tail(4).mean())
        return float((h.operating_income / h.revenue).tail(4).mean())
    if measure == "eps_gaap" and len(h) >= 4:
        return float(h.eps_diluted.iloc[-4]) if "eps_diluted" in h else None
    return None


def _hist_counts(x: np.ndarray, bins: int = 40) -> dict:
    lo, hi = np.quantile(x, [0.005, 0.995])
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = float(np.nanmin(x)), float(np.nanmax(x)) + 1e-9
    counts, edges = np.histogram(np.clip(x, lo, hi), bins=bins, range=(lo, hi))
    return {"edges": edges.tolist(), "counts": counts.tolist()}


def run(ds: DriverSet, n: int = 20000, seed: int = 0, expectations: list[Expectation] | None = None,
        overrides: dict | None = None) -> dict:
    rng = np.random.default_rng(seed)
    sim = ds.simulate(n, rng, overrides=overrides)
    out = income_statement(sim)
    outcomes = {k: out[k] for k in SUMMARY_OUTCOMES if k in out}
    res = {"n": n, "seed": seed, "quantiles": {}, "mean": {}, "hist": {}, "expectations": [],
           "drivers_used": ds.names}
    for k, v in outcomes.items():
        v = v[np.isfinite(v)]
        res["quantiles"][k] = dict(zip([f"q{int(q * 100):02d}" for q in QUANTILES], np.quantile(v, QUANTILES).tolist()))
        res["mean"][k] = float(v.mean())
        res["hist"][k] = _hist_counts(v)
    for e in expectations or []:
        if e.measure not in outcomes:
            continue
        v = outcomes[e.measure]
        surpr = v / e.value - 1.0 if e.value not in (0, None) and e.measure not in ("gross_margin", "operating_margin") \
            else v - e.value
        res["expectations"].append({**asdict(e), "p_above": float(np.mean(v > e.value)),
                                    "p_below": float(np.mean(v < e.value)),
                                    "mc_se": float(np.sqrt(np.mean(v > e.value) * (1 - np.mean(v > e.value)) / n)),
                                    "surprise_quantiles": dict(zip([f"q{int(q * 100):02d}" for q in QUANTILES],
                                                                   np.quantile(surpr, QUANTILES).tolist())),
                                    "surprise_scale": "relative" if e.measure not in ("gross_margin", "operating_margin") else "difference"})
    res["_draws"] = {**{k: v for k, v in outcomes.items()}, **{k: v for k, v in sim.items() if k.startswith(("x:", "z:"))}}
    return res


def sensitivity(draws: dict, target: str, drivers: list[str], bins: int = 20) -> list[dict]:
    y = np.asarray(draws[target], dtype=float)
    ok = np.isfinite(y)
    rows = []
    vy = y[ok].var()
    for d in drivers:
        x = np.asarray(draws.get(f"x:{d}"), dtype=float)
        if x is None or x.size != y.size:
            continue
        m = ok & np.isfinite(x)
        xr = stats.rankdata(x[m]) / m.sum()
        b = np.minimum((xr * bins).astype(int), bins - 1)
        means = np.bincount(b, weights=y[m], minlength=bins) / np.maximum(np.bincount(b, minlength=bins), 1)
        eta2 = float(np.var(means[b]) / vy) if vy > 0 else 0.0
        lo = y[m][xr <= 0.1].mean()
        hi = y[m][xr >= 0.9].mean()
        rows.append({"driver": d, "spearman": float(stats.spearmanr(x[m], y[m]).statistic), "eta2": eta2,
                     "mean_if_low_decile": float(lo), "mean_if_high_decile": float(hi), "swing": float(hi - lo)})
    rows.sort(key=lambda r: -abs(r["swing"]))
    return rows


@dataclass
class ValuationDials:
    discount_rate: float = 0.10
    terminal_growth: float = 0.03
    long_run_margin: float = 0.15          # long-run EBIT margin (mean)
    long_run_margin_sd: float = 0.03
    roic: float = 0.15                     # return on new invested capital (mean)
    roic_sd: float = 0.03
    tax_rate: float = 0.21
    net_debt: float = 0.0                  # millions
    shares: float = 1.0                    # millions (diluted)
    margin_note: str = ""


def valuation(draws: dict, hist: pd.DataFrame, dials: ValuationDials, seed: int = 0, years: int = 5) -> dict:
    rng = np.random.default_rng(seed)
    n = np.asarray(draws["revenue"]).size
    h = hist.sort_values("period_end")
    ttm_rev = float(h.revenue.tail(4).sum())
    g1 = np.exp(np.asarray(draws.get("x:rev_growth", np.zeros(n)))) - 1.0
    g1 = np.clip(g1, -0.5, 1.5)
    m1 = np.clip(np.asarray(draws["operating_margin"], dtype=float), -0.5, 0.8)
    m_lr = rng.normal(dials.long_run_margin, dials.long_run_margin_sd, size=n)
    roic = np.clip(rng.normal(dials.roic, dials.roic_sd, size=n), 0.03, None)
    r, gT, t = dials.discount_rate, dials.terminal_growth, dials.tax_rate
    rev = np.full(n, ttm_rev)
    pv = np.zeros(n)
    for yr in range(1, years + 1):
        w = (yr - 1) / (years - 1) if years > 1 else 1.0
        g = (1 - w) * g1 + w * gT
        rev = rev * (1 + g)
        margin = (1 - yr / years) * m1 + (yr / years) * m_lr
        nopat = rev * margin * (1 - t)
        fcf = nopat * (1 - np.clip(g, 0, None) / roic)
        pv += fcf / (1 + r) ** yr
    nopat_next = rev * (1 + gT) * m_lr * (1 - t)
    tv = nopat_next * (1 - gT / roic) / (r - gT)
    ev = pv + tv / (1 + r) ** years
    per_share = (ev - dials.net_debt) / dials.shares
    q = np.quantile(per_share, [0.1, 0.25, 0.5, 0.75, 0.9])
    eps_draw = np.asarray(draws.get("eps_gaap", draws["revenue"]), dtype=float)
    rank = stats.rankdata(eps_draw) / n
    buckets = {"bear (bottom 20% of next-quarter EPS)": rank <= 0.2, "base (middle 60%)": (rank > 0.2) & (rank < 0.8),
               "bull (top 20%)": rank >= 0.8}
    return {"dials": asdict(dials), "ttm_revenue": ttm_rev, "value_per_share_quantiles": dict(zip(["q10", "q25", "q50", "q75", "q90"], q.tolist())),
            "value_per_share_mean": float(per_share.mean()),
            "by_scenario": {k: {"probability": float(m.mean()), "mean_value": float(per_share[m].mean())} for k, m in buckets.items()},
            "hist": _hist_counts(per_share), "share_of_value_in_terminal": float(np.mean(tv / (1 + r) ** years / ev))}
