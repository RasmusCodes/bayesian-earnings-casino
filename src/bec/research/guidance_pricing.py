r"""Is the predictable part of a guidance revision priced? (pre-registration addendum 2, section J)

Section I forecasts whether a company will lower, maintain or raise its full-year EPS guidance. Write the realised
direction as :math:`d \in \{-1, 0, +1\}` and the forecast's expected direction as
:math:`E[d] = P(\text{raise}) - P(\text{lower})`, so that :math:`d = E[d] + u` with :math:`u` the unexpected part.
The announcement return is regressed on both parts,

.. math:: \mathrm{CAR} = a + b_e\,E[d] + b_u\,u + e .

If the market already holds the predictable part in the price, nothing predictable is left to react to:
:math:`b_e = 0` while :math:`b_u > 0`. A market that reacted to the realised direction as though nothing had been
predictable gives :math:`b_e = b_u`. The share of the reaction that was anticipated is :math:`1 - b_e/b_u`.

Inference resamples calendar weeks (block bootstrap). A least-squares fit needs only :math:`X^\top X` and
:math:`X^\top y`, and a resample that draws week :math:`w` :math:`k_w` times has
:math:`X^\top X = \sum_w k_w X_w^\top X_w` (likewise :math:`X^\top y`), so each refit is one small linear solve on
per-week sums instead of a regression on re-stacked rows.

**What a forecast's calibration implies** (addendum 3). Let the market price everything it knows,
:math:`\mathrm{CAR} = a + b\,(d - E_m)` with :math:`E_m = E[d \mid \text{market information}]`, and let the market know
at least what the forecast knows. Then :math:`d - E_m` is uncorrelated with the forecast, and if the forecast has
calibration slope :math:`k` (:math:`E[d \mid E[d]] = c + k\,E[d]`) the population regression above gives exactly
:math:`b_e = b_u (1 - k)`: the anticipated share :math:`1 - b_e/b_u` equals :math:`k`, not 1. A timid forecast
(:math:`k > 1`) therefore makes :math:`b_e` negative with no over-reaction anywhere; only a gap between the
anticipated share and :math:`k` says the market anticipated more (or less) than it could know.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .guidance_models import CLASSES

__all__ = ["MODELS", "pricing_sample", "winsor_bounds", "ols", "week_sums", "ols_from_counts", "bootstrap_ols",
           "summarize_draws", "pricing_test", "split_test", "period_difference", "calibration_check",
           "quintile_cutoffs", "quintile_of", "quintile_table", "rule_positions"]

MODELS = ("G2", "G4", "G5")
KEYS = ["ticker", "pends"]
PANEL_COLS = KEYS + ["car_0_1", "car_m1_1", "car_post", "half_spread", "day0_offset", "eps_surp_price", "split_flag",
                     "rev_surp_pct", "fy_eps_guide_rev", "fy_eps_guide_surp"]


def pricing_sample(ev: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    """Section I's per-event forecasts joined with the event panel: S&P 500 members with CAR[0,+1].

    Adds ``d`` (-1 lower, 0 maintain, +1 raise), and for each model in ``MODELS`` the expected direction
    ``ed_<model>`` = P(raise) - P(lower) and the unexpected part ``u_<model>`` = d - E[d]; also the analysts' implied
    revision ``implied_rev`` = (consensus at the announcement - previous guidance midpoint) / price.
    """
    if preds.duplicated(KEYS).any() or ev.duplicated(KEYS).any():
        raise ValueError("events and forecasts must be unique by (ticker, pends)")
    cols = KEYS + ["anndats", "sp500", "y"] + [f"{m}_{c}" for m in MODELS for c in CLASSES]
    out = preds[cols].merge(ev[PANEL_COLS], on=KEYS, how="left", validate="one_to_one")
    out = out[out.sp500.astype(bool) & out.car_0_1.notna()].copy()
    out["d"] = out.y.astype(int) - 1
    for m in MODELS:
        out[f"ed_{m}"] = out[f"{m}_raise"] - out[f"{m}_lower"]
        out[f"u_{m}"] = out.d - out[f"ed_{m}"]
    out["implied_rev"] = out.fy_eps_guide_rev - out.fy_eps_guide_surp
    return out.sort_values(["anndats", "ticker"]).reset_index(drop=True)


def winsor_bounds(x, q: tuple[float, float] = (0.01, 0.99)) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    lo, hi = np.quantile(x[np.isfinite(x)], q)
    return float(lo), float(hi)


def ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(np.asarray(X, dtype=float), np.asarray(y, dtype=float), rcond=None)[0]


def week_sums(X: np.ndarray, y: np.ndarray, blocks) -> tuple[np.ndarray, np.ndarray]:
    """Per-block :math:`X_w^\\top X_w` (blocks, k, k) and :math:`X_w^\\top y_w` (blocks, k), blocks in sorted order."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    _, inv = np.unique(np.asarray(blocks), return_inverse=True)
    nb, k = inv.max() + 1, X.shape[1]
    XtX = np.zeros((nb, k, k))
    Xty = np.zeros((nb, k))
    np.add.at(XtX, inv, X[:, :, None] * X[:, None, :])
    np.add.at(Xty, inv, X * y[:, None])
    return XtX, Xty


def ols_from_counts(XtX: np.ndarray, Xty: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Least squares on a resample that holds block w ``counts[..., w]`` times; ``counts`` may be (B,) or (n, B)."""
    counts = np.asarray(counts, dtype=float)
    A = np.tensordot(counts, XtX, axes=(-1, 0))
    b = counts @ Xty
    return np.linalg.solve(A, b[..., None])[..., 0]


def bootstrap_ols(X: np.ndarray, y: np.ndarray, blocks, n_boot: int = 2000, seed: int = 0):
    """Point estimate and (n_boot, k) block-bootstrap draws of the least-squares coefficients."""
    XtX, Xty = week_sums(X, y, blocks)
    nb = XtX.shape[0]
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, nb, size=(n_boot, nb))
    counts = np.zeros((n_boot, nb))
    np.add.at(counts, (np.arange(n_boot)[:, None], draws), 1.0)
    return ols(X, y), ols_from_counts(XtX, Xty, counts)


def summarize_draws(est: float, draws: np.ndarray) -> dict:
    draws = np.asarray(draws, dtype=float)
    return {"estimate": float(est), "lo": float(np.quantile(draws, 0.025)), "hi": float(np.quantile(draws, 0.975)),
            "lower_95": float(np.quantile(draws, 0.05)), "upper_95": float(np.quantile(draws, 0.95)),
            "p_ge_0": float(np.mean(draws >= 0)), "p_le_0": float(np.mean(draws <= 0)),
            "p_two_sided": float(min(1.0, 2.0 * min(np.mean(draws <= 0), np.mean(draws >= 0)))),
            "boot_sd": float(draws.std(ddof=1))}


def _r2(X, y, beta) -> float:
    e = y - X @ beta
    return float(1.0 - e @ e / ((y - y.mean()) @ (y - y.mean())))


def pricing_test(car, ed, u, blocks, controls: np.ndarray | None = None, n_boot: int = 2000, seed: int = 0) -> dict:
    """CAR = a + b_e E[d] + b_u u (+ controls): b_e, b_u, b_e - b_u and the anticipated share 1 - b_e / b_u."""
    car, ed, u = (np.asarray(v, dtype=float) for v in (car, ed, u))
    parts = [np.ones_like(car), ed, u]
    if controls is not None:
        controls = np.asarray(controls, dtype=float)
        parts += [controls[:, j] for j in range(controls.shape[1])]
    X = np.column_stack(parts)
    est, B = bootstrap_ols(X, car, blocks, n_boot, seed)
    out = {"n": int(car.size), "n_weeks": int(np.unique(np.asarray(blocks)).size), "r2": _r2(X, car, est),
           "mean_car": float(car.mean()), "sd_ed": float(ed.std()), "sd_u": float(u.std()),
           "intercept": summarize_draws(est[0], B[:, 0]), "b_e": summarize_draws(est[1], B[:, 1]),
           "b_u": summarize_draws(est[2], B[:, 2]), "diff": summarize_draws(est[1] - est[2], B[:, 1] - B[:, 2]),
           "anticipated": summarize_draws(1.0 - est[1] / est[2], 1.0 - B[:, 1] / B[:, 2])}
    if controls is not None:
        out["controls"] = [summarize_draws(est[3 + j], B[:, 3 + j]) for j in range(controls.shape[1])]
    return out


def split_test(car, p_raise, p_lower, d, blocks, n_boot: int = 2000, seed: int = 0) -> dict:
    """Raises and cuts separately: CAR = a + c_r P(raise) + c_l P(lower) + b_r (1[raise] - P(raise))
    + b_l (1[lower] - P(lower)); anticipated shares 1 - c_r / b_r and 1 - c_l / b_l."""
    car, pr, pl, d = (np.asarray(v, dtype=float) for v in (car, p_raise, p_lower, d))
    X = np.column_stack([np.ones_like(car), pr, pl, (d > 0) - pr, (d < 0) - pl])
    est, B = bootstrap_ols(X, car, blocks, n_boot, seed)
    names = ["intercept", "c_raise", "c_lower", "b_raise", "b_lower"]
    out = {nm: summarize_draws(est[j], B[:, j]) for j, nm in enumerate(names)}
    out["anticipated_raise"] = summarize_draws(1.0 - est[1] / est[3], 1.0 - B[:, 1] / B[:, 3])
    out["anticipated_lower"] = summarize_draws(1.0 - est[2] / est[4], 1.0 - B[:, 2] / B[:, 4])
    out["n"] = int(car.size)
    return out


def period_difference(a: tuple, b: tuple, n_boot: int = 2000, seed: int = 0) -> dict:
    """b_e and b_u of period ``a`` minus period ``b``, each given as (car, ed, u, blocks). The periods must not share
    a block (calendar week), so independent block bootstraps of the two are a period-stratified bootstrap of both."""
    if np.intersect1d(np.asarray(a[3]), np.asarray(b[3])).size:
        raise ValueError("the two periods share calendar weeks")
    fits = []
    for j, (car, ed, u, blocks) in enumerate((a, b)):
        car, ed, u = (np.asarray(v, dtype=float) for v in (car, ed, u))
        fits.append(bootstrap_ols(np.column_stack([np.ones_like(car), ed, u]), car, blocks, n_boot, seed + j))
    (ea, Ba), (eb, Bb) = fits
    return {"b_e": summarize_draws(ea[1] - eb[1], Ba[:, 1] - Bb[:, 1]),
            "b_u": summarize_draws(ea[2] - eb[2], Ba[:, 2] - Bb[:, 2]),
            "n_a": int(np.asarray(a[0]).size), "n_b": int(np.asarray(b[0]).size)}


def calibration_check(car, ed, u, d, blocks, n_boot: int = 2000, seed: int = 0) -> dict:
    """Calibration slope k of the realised direction on E[d] (d = c + k E[d]), the b_e that a forecast of that
    calibration implies in a market that prices what it knows (b_u (1 - k), see the module notes), and the gap
    between the actual and the implied b_e. Both regressions resample the same weeks, so the gap has a joint
    interval; the anticipated share is compared with k the same way."""
    car, ed, u, d = (np.asarray(v, dtype=float) for v in (car, ed, u, d))
    one = np.ones_like(car)
    e1, B1 = bootstrap_ols(np.column_stack([one, ed, u]), car, blocks, n_boot, seed)
    e2, B2 = bootstrap_ols(np.column_stack([one, ed]), d, blocks, n_boot, seed)     # same seed: same resampled weeks
    k, Bk = e2[1], B2[:, 1]
    implied, B_implied = e1[2] * (1.0 - k), B1[:, 2] * (1.0 - Bk)
    return {"n": int(car.size), "slope": summarize_draws(k, Bk), "intercept": summarize_draws(e2[0], B2[:, 0]),
            "b_e": summarize_draws(e1[1], B1[:, 1]), "b_u": summarize_draws(e1[2], B1[:, 2]),
            "b_e_implied_by_calibration": summarize_draws(implied, B_implied),
            "gap": summarize_draws(e1[1] - implied, B1[:, 1] - B_implied),
            "anticipated_minus_slope": summarize_draws(1.0 - e1[1] / e1[2] - k, 1.0 - B1[:, 1] / B1[:, 2] - Bk)}


def quintile_cutoffs(reference) -> np.ndarray:
    ref = np.asarray(reference, dtype=float)
    return np.quantile(ref[np.isfinite(ref)], [0.2, 0.4, 0.6, 0.8])


def quintile_of(x, cuts: np.ndarray) -> np.ndarray:
    """0 (lowest) .. 4 (highest); NaN inputs give -1."""
    x = np.asarray(x, dtype=float)
    q = np.searchsorted(cuts, x, side="right")
    return np.where(np.isfinite(x), q, -1)


def quintile_table(q: np.ndarray, ed, d, car, implied_rev=None) -> list[dict]:
    ed, d, car = (np.asarray(v, dtype=float) for v in (ed, d, car))
    rows = []
    for k in range(5):
        m = q == k
        row = {"quintile": k + 1, "n": int(m.sum()), "mean_expected_direction": float(ed[m].mean()),
               "mean_realised_direction": float(d[m].mean()), "share_raise": float(np.mean(d[m] > 0)),
               "share_lower": float(np.mean(d[m] < 0)), "mean_car": float(car[m].mean()),
               "se_car": float(car[m].std(ddof=1) / np.sqrt(m.sum()))}
        if implied_rev is not None:
            ir = np.asarray(implied_rev, dtype=float)[m]
            ir = ir[np.isfinite(ir)]
            row.update({"implied_rev_n": int(ir.size), "implied_rev_mean_bp": float(1e4 * ir.mean()),
                        "implied_rev_median_bp": float(1e4 * np.median(ir)), "implied_rev_share_up": float(np.mean(ir > 0))})
        rows.append(row)
    return rows


def rule_positions(q: np.ndarray) -> np.ndarray:
    """Long one unit in the top quintile of E[d], short one unit in the bottom quintile."""
    q = np.asarray(q)
    return np.where(q == 4, 1.0, np.where(q == 0, -1.0, 0.0))
