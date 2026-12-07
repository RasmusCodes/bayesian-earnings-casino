r"""Bayesian driver models: each line of the quarter gets its own small Bayesian regression.

A company's next quarter is built from *drivers* rather than forecast as one number. Each driver is a transformed
series with a conjugate Normal-Inverse-Gamma regression on its own lags and, where it makes economic sense, on
other drivers ("parents"):

==================  ==============================  =======================================================
driver              series modelled                 regressors (default)
==================  ==============================  =======================================================
``rev_growth``      log(revenue / revenue 4q ago)   constant, previous quarter's value
``gross_margin``    gross profit / revenue          constant, last quarter, same quarter last year
``opex_growth``     log(opex / opex 4q ago)         constant, last quarter, **this quarter's revenue growth**
``da_ratio``        D&A / revenue                   constant, last quarter
``nonop_ratio``     non-operating income / revenue  constant, last quarter
``tax_rate``        effective tax rate              constant
``share_growth``    log(diluted shares / 4q ago)    constant, last quarter
``capex_ratio``     capex / revenue                 constant, last quarter
``other_cash_ratio`` (CFO - NI - D&A) / revenue     constant, last quarter
==================  ==============================  =======================================================

The opex regression on revenue growth is *operating leverage* made explicit: a coefficient below one means costs
grow more slowly than sales, so a revenue beat lifts margins in the simulation by construction, not by assumption.

Predictive simulation draws, for every scenario, the regression parameters :math:`(\beta, \sigma^2)` from their
posterior and then the innovation :math:`\sigma z` with :math:`z` from a Gaussian copula shared across drivers.
Parameter uncertainty therefore widens the distribution (Student-t predictive), and residual correlations
between drivers (estimated from history and shrunk toward a prior) make bad quarters cluster.

Priors: a weakly informative default, or a *population prior* fitted across many companies
(``population_prior``) - the hierarchical idea applied to regression coefficients: a company with a short or
noisy history borrows strength from its peers.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..inference.montecarlo import nearest_correlation
from ..inference.regression import NIGRegression

__all__ = ["DriverSpec", "DEFAULT_SPECS", "DriverPrior", "default_prior", "FittedDriver", "DriverSet", "fit_drivers",
           "driver_series", "population_prior"]


@dataclass(frozen=True)
class DriverSpec:
    name: str
    kind: str                 # "log_yoy" | "level" | "ratio"
    source: str               # history column (numerator for ratios)
    regressors: tuple[str, ...] = ("const", "lag1")
    bounds: tuple[float, float] = (-np.inf, np.inf)
    window: int = 24
    output: str | None = None  # accounting driver produced ("revenue", "gross_margin", ...)


DEFAULT_SPECS: tuple[DriverSpec, ...] = (
    DriverSpec("rev_growth", "log_yoy", "revenue", ("const", "lag1"), (-2.0, 2.0), output="revenue"),
    DriverSpec("gross_margin", "level", "gross_margin", ("const", "lag1", "lag4"), (-1.0, 1.0), output="gross_margin"),
    DriverSpec("opex_growth", "log_yoy", "opex", ("const", "lag1", "parent:rev_growth"), (-2.0, 2.0), output="opex"),
    DriverSpec("da_ratio", "ratio", "da", ("const", "lag1"), (0.0, 2.0), output="da"),
    DriverSpec("nonop_ratio", "ratio", "nonop", ("const", "lag1"), (-2.0, 2.0), output="nonop"),
    DriverSpec("tax_rate", "level", "tax_rate", ("const",), (-0.2, 0.6), output="tax_rate"),
    DriverSpec("share_growth", "log_yoy", "shares", ("const", "lag1"), (-1.0, 1.0), output="shares"),
    DriverSpec("capex_ratio", "ratio", "capex", ("const", "lag1"), (0.0, 3.0), output="capex"),
    DriverSpec("other_cash_ratio", "ratio", "other_cash", ("const", "lag1"), (-3.0, 3.0), output="other_cash"),
)


@dataclass(frozen=True)
class DriverPrior:
    """Prior for one driver regression, in *absolute* coefficient units.

    The conjugate NIG prior writes beta | sigma^2 ~ N(m, sigma^2 V). Taken literally, a low-noise series (a capex
    ratio with sigma 0.01) would get a coefficient prior a hundred times tighter than a noisy one, which is an
    artefact of the parameterisation, not a belief. So the prior is stored as a covariance for beta itself
    (``beta_cov``) and converted per company with that company's own noise estimate: V = beta_cov / s2_hat.
    ``a`` is the inverse-gamma shape (prior worth 2a observations for sigma^2); its scale is set so that the prior
    mean of sigma^2 equals s2_hat.
    """
    m: np.ndarray
    beta_cov: np.ndarray
    a: float = 3.0
    source: str = "default"


def default_prior(spec: DriverSpec, level_scale: float = 1.0) -> DriverPrior:
    """Weakly informative: lag coefficients ~ N(0.5, 0.5^2), operating leverage ~ N(0.7, 0.5^2), constant
    ~ N(0, (2 x level_scale)^2) where level_scale is the series' typical magnitude."""
    k = len(spec.regressors)
    m = np.zeros(k)
    sd = np.full(k, 0.5)
    for i, r in enumerate(spec.regressors):
        if r == "lag1":
            m[i] = 0.5
        elif r == "parent:rev_growth":
            m[i] = 0.7
        elif r == "const":
            sd[i] = 2.0 * max(level_scale, 1e-3)
    return DriverPrior(m, np.diag(sd ** 2), 3.0, "default")


def _nig_from_prior(prior: DriverPrior, s2_hat: float) -> NIGRegression:
    s2 = max(float(s2_hat), 1e-10)
    V = np.asarray(prior.beta_cov, dtype=float) / s2
    return NIGRegression(np.asarray(prior.m, dtype=float), V, prior.a, (prior.a - 1.0) * s2)


def robust_clip(s: pd.Series, k: float = 4.0) -> tuple[pd.Series, int]:
    """Clip a driver series at median +- k * 1.4826 * MAD; returns the clipped series and how many points moved.
    One-off items (a tax benefit, a gain on an investment) would otherwise set the noise level of the whole model."""
    v = s.dropna()
    if len(v) < 6:
        return s, 0
    med = float(v.median())
    mad = 1.4826 * float((v - med).abs().median())
    if mad <= 0:
        return s, 0
    lo, hi = med - k * mad, med + k * mad
    moved = int(((s < lo) | (s > hi)).sum())
    return s.clip(lo, hi), moved


def driver_series(hist: pd.DataFrame, spec: DriverSpec) -> pd.Series:
    """The transformed series a driver models, aligned with ``hist`` rows (quarterly, sorted by period).
    Rows with ``obs_ok == False`` (warm-up quarters kept only as year-over-year bases) give no observation."""
    s = _driver_series(hist, spec)
    if "obs_ok" in hist.columns:
        s = s.where(hist["obs_ok"].astype(bool))
    return s


def _driver_series(hist: pd.DataFrame, spec: DriverSpec) -> pd.Series:
    if spec.kind == "log_yoy":
        x = hist[spec.source].astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.log(x / x.shift(4))
        out[(x <= 0) | (x.shift(4) <= 0)] = np.nan
        if "growth_ok" in hist.columns:          # e.g. growth across an acquisition date
            out[~hist["growth_ok"].astype(bool)] = np.nan
        return out
    if spec.kind == "level":
        return hist[spec.source].astype(float)
    if spec.kind == "ratio":
        rev = hist["revenue"].astype(float)
        return (hist[spec.source].astype(float) / rev).where(rev > 0)
    raise ValueError(spec.kind)


def _design(series: pd.Series, spec: DriverSpec, parents: dict[str, pd.Series]) -> pd.DataFrame:
    cols = {}
    for r in spec.regressors:
        if r == "const":
            cols[r] = pd.Series(1.0, index=series.index)
        elif r.startswith("lag"):
            cols[r] = series.shift(int(r[3:]))
        elif r.startswith("parent:"):
            cols[r] = parents[r.split(":", 1)[1]]
        else:
            raise ValueError(r)
    return pd.DataFrame(cols)


@dataclass
class FittedDriver:
    spec: DriverSpec
    prior: DriverPrior
    posterior: NIGRegression
    n_obs: int
    last_values: np.ndarray        # transformed series, last 8 observations (oldest first)
    residuals: pd.Series           # standardised in-sample residuals (posterior mean) indexed by period
    fallback: bool = False         # True when too little history: prior-only predictive around the last value

    def coefficient_summary(self) -> dict:
        """Prior and posterior mean / sd of every coefficient (sd of beta = sqrt(V_jj * E[sigma^2]))."""
        names = list(self.spec.regressors)
        post_s2 = self.posterior.b / max(self.posterior.a - 1, 1e-9)
        sd = np.sqrt(np.diag(self.posterior.V) * post_s2)
        pn = getattr(self, "prior_nig", None)
        out = {"names": names, "mean": self.posterior.m.tolist(), "sd": sd.tolist(), "sigma": float(np.sqrt(post_s2)),
               "n_obs": self.n_obs, "prior_source": self.prior.source, "n_clipped": getattr(self, "n_clipped", 0),
               "fallback": self.fallback}
        if pn is not None:
            prior_s2 = pn.b / max(pn.a - 1, 1e-9)
            out["prior_mean"] = np.asarray(pn.m).tolist()
            out["prior_sd"] = np.sqrt(np.diag(pn.V) * prior_s2).tolist()
            out["prior_sigma"] = float(np.sqrt(prior_s2))
        return out


def fit_driver(hist: pd.DataFrame, spec: DriverSpec, prior: DriverPrior | None = None,
               parent_series: dict[str, pd.Series] | None = None, min_obs: int = 6) -> FittedDriver:
    s = driver_series(hist, spec)
    lo, hi = spec.bounds
    s = s.where((s >= lo) & (s <= hi))
    s, n_clipped = robust_clip(s)
    X = _design(s, spec, parent_series or {})
    df = pd.concat([s.rename("y"), X], axis=1).dropna().tail(spec.window)
    level = float(s.dropna().abs().median()) if s.notna().any() else 1.0
    prior = prior or default_prior(spec, level)
    # company noise estimate for the prior's scale: residual variance of least squares, or the series variance
    if len(df) >= len(spec.regressors) + 3:
        Xd, yd = df[list(spec.regressors)].to_numpy(), df["y"].to_numpy()
        beta_ls = np.linalg.lstsq(Xd, yd, rcond=None)[0]
        s2_hat = float(np.sum((yd - Xd @ beta_ls) ** 2) / max(len(yd) - Xd.shape[1], 1))
    else:
        s2_hat = float(s.dropna().var()) if s.notna().sum() > 2 else (0.1 * max(level, 1e-3)) ** 2
    s2_hat = max(s2_hat, 1e-10)
    prior_nig = _nig_from_prior(prior, s2_hat)
    if len(df) >= min_obs:
        post = prior_nig.update(df[list(spec.regressors)].to_numpy(), df["y"].to_numpy())
        fallback = False
    else:
        # too little data: centre the constant on the recent mean and keep the prior's spread
        recent = s.dropna().tail(4)
        m = np.asarray(prior.m, dtype=float).copy()
        if "const" in spec.regressors and len(recent):
            m[spec.regressors.index("const")] = float(recent.mean())
            for i, r in enumerate(spec.regressors):
                if r != "const":
                    m[i] = 0.0
        post = NIGRegression(m, prior_nig.V, prior_nig.a, prior_nig.b)
        fallback = True
    fitted = df[list(spec.regressors)].to_numpy() @ post.m if len(df) else np.array([])
    sig = np.sqrt(post.b / max(post.a - 1, 1e-9))
    resid = pd.Series((df["y"].to_numpy() - fitted) / sig if len(df) else [], index=df.index, dtype=float)
    last = s.dropna().to_numpy()[-8:] if s.notna().any() else np.array([])
    fd = FittedDriver(spec, prior, post, int(len(df)), last, resid, fallback)
    fd.prior_nig = prior_nig
    fd.n_clipped = n_clipped
    return fd


@dataclass
class DriverSet:
    drivers: dict[str, FittedDriver]
    corr: np.ndarray                      # copula correlation over driver innovations (order = names)
    names: list[str]
    history: pd.DataFrame
    corr_raw: np.ndarray | None = None
    info: dict = field(default_factory=dict)

    def simulate(self, n: int, rng: np.random.Generator, horizon: int = 1, overrides: dict | None = None,
                 z: np.ndarray | None = None, return_paths: bool = False, shift: dict | None = None,
                 sd_mult: dict | None = None, corr_scale: float = 1.0) -> dict[str, np.ndarray]:
        """Draw n scenarios of the next ``horizon`` quarters. Returns accounting drivers for the LAST simulated
        quarter (arrays of length n) plus each driver's transformed value (``x:<name>``) and the copula
        normals (``z:<name>``). ``overrides`` maps a driver name to a callable ``u -> value`` (quantile function in
        the transformed units) or a (mean, sd) pair, replacing the model's predictive for that driver.

        With ``return_paths=True`` every quarter's accounting drivers are returned with a leading horizon axis.
        ``shift`` adds a constant to a driver (in its modelled units), ``sd_mult`` scales its shock and
        ``corr_scale`` blends the copula correlation toward independence (0) - the same controls as the web terminal.
        """
        shift = shift or {}
        sd_mult = sd_mult or {}
        corr = self.corr if corr_scale == 1.0 else np.where(np.eye(len(self.names), dtype=bool), 1.0, corr_scale * self.corr)
        try:
            chol = np.linalg.cholesky(corr)
        except np.linalg.LinAlgError:
            chol = np.linalg.cholesky(nearest_correlation(corr) + 1e-12 * np.eye(len(self.names)))
        from scipy import stats as _st

        overrides = overrides or {}
        k = len(self.names)
        hist = self.history
        # level history for YoY bases (last 4 quarters), extended with simulated values as we go
        base = {c: np.tile(hist[c].astype(float).to_numpy()[-4:], (n, 1)) for c in
                ("revenue", "opex", "shares") if c in hist.columns}
        lags = {nm: np.tile(np.pad(d.last_values, (max(0, 8 - d.last_values.size), 0), constant_values=np.nan)[-8:], (n, 1))
                for nm, d in self.drivers.items()}
        params = {}
        for nm, d in self.drivers.items():
            beta, s2 = d.posterior.sample(n, rng)
            params[nm] = (beta, np.sqrt(s2))
        paths = []
        out_x, out_z = {}, {}
        for h in range(horizon):
            if z is None or h > 0:
                eps = rng.standard_normal((n, k))
                zz = eps @ chol.T
            else:
                zz = z
            cur_x = {}
            for j, nm in enumerate(self.names):
                d = self.drivers[nm]
                if nm in overrides:
                    ov = overrides[nm]
                    u = _st.norm.cdf(zz[:, j])
                    val = ov(u) if callable(ov) else ov[0] + ov[1] * zz[:, j]
                else:
                    beta, sig = params[nm]
                    cols = []
                    for r in d.spec.regressors:
                        if r == "const":
                            cols.append(np.ones(n))
                        elif r.startswith("lag"):
                            L = lags[nm][:, -int(r[3:])]
                            cols.append(np.where(np.isfinite(L), L, np.nanmean(d.last_values) if d.last_values.size else 0.0))
                        else:
                            cols.append(cur_x[r.split(":", 1)[1]])
                    Xd = np.column_stack(cols)
                    val = np.einsum("ij,ij->i", Xd, beta) + sig * zz[:, j] * sd_mult.get(nm, 1.0) + shift.get(nm, 0.0)
                lo, hi = d.spec.bounds
                val = np.clip(val, lo, hi)
                cur_x[nm] = val
                out_z[nm] = zz[:, j]
            # roll lags
            for nm in self.names:
                lags[nm] = np.column_stack([lags[nm][:, 1:], cur_x[nm]])
            acc = self._to_accounting(cur_x, base)
            for c in ("revenue", "opex", "shares"):
                if c in base and c in acc:
                    base[c] = np.column_stack([base[c][:, 1:], acc[c]])
            paths.append(acc)
            out_x = cur_x
        res = dict(paths[-1])
        for nm, v in out_x.items():
            res[f"x:{nm}"] = v
            res[f"z:{nm}"] = out_z[nm]
        if return_paths:
            res["paths"] = {key: np.stack([p[key] for p in paths]) for key in paths[0]}
        return res

    def _to_accounting(self, x: dict[str, np.ndarray], base: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        acc = {}
        last = self.history.iloc[-1]
        rev = base["revenue"][:, 0] * np.exp(x["rev_growth"]) if "rev_growth" in x else np.full(len(next(iter(x.values()))), float(last["revenue"]))
        acc["revenue"] = rev
        if "gross_margin" in x:
            acc["gross_margin"] = x["gross_margin"]
        if "opex_growth" in x and "opex" in base:
            acc["opex"] = base["opex"][:, 0] * np.exp(x["opex_growth"])
        for nm, out in (("da_ratio", "da"), ("nonop_ratio", "nonop"), ("capex_ratio", "capex"),
                        ("other_cash_ratio", "other_cash")):
            if nm in x:
                acc[out] = x[nm] * rev
        if "tax_rate" in x:
            acc["tax_rate"] = x["tax_rate"]
        if "share_growth" in x and "shares" in base:
            acc["shares"] = base["shares"][:, 0] * np.exp(x["share_growth"])
        elif "shares" in self.history.columns:
            acc["shares"] = np.full(rev.shape, float(last["shares"]))
        if "eps_adjustment" in self.history.columns:
            adj = self.history["eps_adjustment"].dropna().tail(4)
            acc["eps_adjustment"] = np.full(rev.shape, float(adj.mean()) if len(adj) else 0.0)
        return acc


def fit_drivers(hist: pd.DataFrame, specs: tuple[DriverSpec, ...] = DEFAULT_SPECS,
                priors: dict[str, DriverPrior] | None = None, corr_prior: np.ndarray | None = None,
                corr_prior_n: float = 20.0) -> DriverSet:
    """Fit every driver whose source column exists; estimate the copula correlation of innovations.

    The residual correlation over the common window is shrunk toward ``corr_prior`` (identity by default) with
    weight n / (n + corr_prior_n) - an empirical-Bayes compromise between noisy 20-quarter correlations and none.
    """
    hist = hist.sort_values("period_end").reset_index(drop=True)
    priors = priors or {}
    fitted: dict[str, FittedDriver] = {}
    series: dict[str, pd.Series] = {}
    for spec in specs:
        need = [spec.source] + (["revenue"] if spec.kind == "ratio" else [])
        if not all(c in hist.columns and hist[c].notna().sum() >= 2 for c in need):
            continue
        parents_needed = [r.split(":", 1)[1] for r in spec.regressors if r.startswith("parent:")]
        if any(p not in series for p in parents_needed):
            spec = DriverSpec(spec.name, spec.kind, spec.source,
                              tuple(r for r in spec.regressors if not r.startswith("parent:")), spec.bounds,
                              spec.window, spec.output)
        fd = fit_driver(hist, spec, priors.get(spec.name), series)
        fitted[spec.name] = fd
        series[spec.name] = driver_series(hist, spec)
    names = list(fitted)
    R = pd.concat({nm: fitted[nm].residuals for nm in names}, axis=1)
    k = len(names)
    prior_R = np.eye(k) if corr_prior is None else np.asarray(corr_prior, dtype=float)
    common = R.dropna()
    if len(common) >= 6 and k > 1:
        with np.errstate(invalid="ignore", divide="ignore"):  # a residual series that is constant gives NaN, set to 0
            raw = np.corrcoef(common.to_numpy().T)
        raw = np.where(np.isfinite(raw), raw, 0.0)
        np.fill_diagonal(raw, 1.0)
        w = len(common) / (len(common) + corr_prior_n)
        corr = nearest_correlation(w * raw + (1 - w) * prior_R)
    else:
        raw, corr = None, prior_R
    return DriverSet(fitted, corr, names, hist, raw, {"n_common": int(len(common))})


def population_prior(histories: list[pd.DataFrame], spec: DriverSpec, min_obs: int = 12,
                     inflate: float = 1.0) -> DriverPrior:
    """Empirical-Bayes prior for one driver from many companies' histories.

    Fit each company by least squares; the prior mean is the cross-sectional median of the coefficients and the
    prior covariance their robust cross-sectional covariance (absolute units, see ``DriverPrior``). A company's
    own noise level sets the variance part when the prior is used.
    """
    coefs = []
    for h in histories:
        h = h.sort_values("period_end").reset_index(drop=True)
        need = [spec.source] + (["revenue"] if spec.kind == "ratio" else [])
        if not all(c in h.columns for c in need):
            continue
        s = driver_series(h, spec)
        lo, hi = spec.bounds
        s = s.where((s >= lo) & (s <= hi))
        s, _ = robust_clip(s)
        parents = {}
        for r in spec.regressors:
            if r.startswith("parent:"):
                p = r.split(":", 1)[1]
                pspec = next(sp for sp in DEFAULT_SPECS if sp.name == p)
                parents[p] = driver_series(h, pspec)
        df = pd.concat([s.rename("y"), _design(s, spec, parents)], axis=1).dropna().tail(spec.window)
        if len(df) < min_obs:
            continue
        X, y = df[list(spec.regressors)].to_numpy(), df["y"].to_numpy()
        coefs.append(np.linalg.lstsq(X, y, rcond=None)[0])
    if len(coefs) < 10:
        return default_prior(spec)
    C = np.asarray(coefs)
    m = np.median(C, axis=0)
    # robust covariance of the coefficients across companies: winsorise at the 5/95 percentiles first
    lo, hi = np.percentile(C, [5, 95], axis=0)
    Cw = np.clip(C, lo, hi)
    cov = np.cov(Cw.T) if C.shape[1] > 1 else np.atleast_2d(Cw.var(ddof=1))
    cov = inflate * cov + 1e-8 * np.eye(C.shape[1])
    return DriverPrior(m, cov, 3.0, f"population ({len(coefs)} companies)")
