"""Figures for the tutorial (docs/figures/*.png): intermediate calculations, not just final outputs.

Everything here runs on synthetic examples with known answers, so the figures rebuild without any licensed data.
    python scripts/make_figures.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from bec.inference import diagnostics as dg  # noqa: E402
from bec.inference import models  # noqa: E402
from bec.inference.conjugate import BetaBinomial, NormalInverseGamma, NormalKnownVariance  # noqa: E402
from bec.inference.compare import psis_loo  # noqa: E402
from bec.inference.gibbs import gibbs_hierarchical_normal  # noqa: E402
from bec.inference.hierarchical import normal_grid_posterior  # noqa: E402
from bec.inference.hmc import hmc, leapfrog, run_hmc_chains  # noqa: E402
from bec.inference.mh import random_walk_metropolis  # noqa: E402
from bec.inference.montecarlo import gaussian_copula  # noqa: E402
from bec.research import metrics as M  # noqa: E402

OUT = ROOT / "docs" / "figures"
S = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.6, "axes.edgecolor": "#c3c2b7",
                     "axes.titlesize": 10, "text.parse_math": True, "legend.frameon": False})
Y8 = np.array([28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0])
S8 = np.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def fig_beta_updating():
    rng = np.random.default_rng(3)
    outcomes = (rng.uniform(size=24) < 0.8).astype(int)
    prior = BetaBinomial(9.9, 4.1)
    hist = prior.history(outcomes)
    x = np.linspace(0.001, 0.999, 500)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    for i, n in enumerate((0, 4, 12, 24)):
        ax[0].plot(x, hist[n].dist().pdf(x), color=S[i], lw=2, label=f"after {n} quarters")
    ax[0].axvline(0.8, color="#52514e", ls="--", lw=1)
    ax[0].set(title="Beta posterior of a beat rate (true rate 0.8)", xlabel="beat probability")
    ax[0].legend()
    means = [h.mean for h in hist]
    lo = [h.interval(0.9)[0] for h in hist]
    hi = [h.interval(0.9)[1] for h in hist]
    ax[1].fill_between(range(25), lo, hi, color=S[0], alpha=0.18, label="90% credible interval")
    ax[1].plot(means, color=S[0], lw=2, label="posterior mean")
    ax[1].plot(np.arange(1, 25), np.cumsum(outcomes) / np.arange(1, 25), color=S[1], lw=1.5, label="raw frequency")
    ax[1].set(title="Shrinkage fades as data accumulate", xlabel="quarters observed", ylim=(0.3, 1.0))
    ax[1].legend()
    save(fig, "01_beta_updating.png")


def fig_normal_and_nig():
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    prior = NormalKnownVariance(13000, 400, 1.0)
    post = prior.update_measurement(13442, 250)
    x = np.linspace(11800, 14400, 600)
    ax[0].plot(x, stats.norm.pdf(x, 13000, 400), color="#898781", ls="--", lw=2, label="model (prior)")
    ax[0].plot(x, stats.norm.pdf(x, 13442, 250), color=S[1], lw=2, label="guidance (likelihood)")
    ax[0].plot(x, post.dist().pdf(x), color=S[0], lw=2, label="posterior")
    ax[0].set(title="Precisions add: guidance as a measurement", xlabel="revenue ($M)")
    ax[0].legend()
    rng = np.random.default_rng(1)
    data = rng.normal(0.02, 0.03, 12)
    nig = NormalInverseGamma(0.0, 1.0, 2.0, 0.0008).update(data)
    mu = np.linspace(-0.03, 0.07, 200)
    s2 = np.linspace(1e-5, 0.004, 200)
    MU, S2 = np.meshgrid(mu, s2)
    lp = stats.norm.logpdf(MU, nig.m, np.sqrt(S2 / nig.kappa)) + stats.invgamma.logpdf(S2, nig.a, scale=nig.b)
    ax[1].contourf(MU, np.sqrt(S2), np.exp(lp - lp.max()), levels=12, cmap="Blues")
    ax[1].scatter([0.02], [0.03], color=S[1], zorder=3, label="truth")
    ax[1].set(title="Normal-Inverse-Gamma joint posterior (12 points)", xlabel="mean", ylabel="sd")
    ax[1].legend()
    save(fig, "02_normal_nig.png")


def fig_mh_tuning():
    f = models.gaussian(np.zeros(2), np.array([[1.0, 0.95], [0.95, 1.0]]))
    fig, ax = plt.subplots(2, 3, figsize=(10, 5.4))
    for j, sc in enumerate((0.05, 0.5, 3.0)):
        r = random_walk_metropolis(lambda x: f(x)[0], [-2.5, 2.5], 1500, np.random.default_rng(j), n_warmup=0,
                                   scale=sc, cov=np.eye(2), adapt=False, record=True)
        ax[0, j].plot(r.samples[:, 0], r.samples[:, 1], color=S[0], lw=0.6, alpha=0.8)
        ax[0, j].set(title=f"step {sc}: acceptance {r.accept_rate:.0%}", xlim=(-3.5, 3.5), ylim=(-3.5, 3.5))
        ax[1, j].plot(r.samples[:, 0], color=S[0], lw=0.7)
        ax[1, j].set(title=f"trace of x; ESS {dg.ess(r.samples[:, 0][None, :]):.0f} of 1500", xlabel="iteration")
    save(fig, "03_mh_tuning.png")


def fig_gibbs_vs_hmc():
    rho = 0.95
    rng = np.random.default_rng(2)
    x, y = -2.5, 2.5
    path = [(x, y)]
    for k in range(40):
        x = rho * y + np.sqrt(1 - rho ** 2) * rng.standard_normal()
        path.append((x, y))
        y = rho * x + np.sqrt(1 - rho ** 2) * rng.standard_normal()
        path.append((x, y))
    f = models.gaussian(np.zeros(2), np.array([[1.0, rho], [rho, 1.0]]))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    g = np.linspace(-3.5, 3.5, 200)
    GX, GY = np.meshgrid(g, g)
    Z = np.exp(-(GX ** 2 - 2 * rho * GX * GY + GY ** 2) / (2 * (1 - rho ** 2)))
    for a in ax:
        a.contour(GX, GY, Z, levels=5, colors="#c3c2b7", linewidths=0.8)
    p = np.array(path)
    ax[0].plot(p[:, 0], p[:, 1], color=S[1], lw=1)
    ax[0].set(title="Gibbs: 40 sweeps zig-zag along the ridge")
    res = hmc(f, [-2.5, 2.5], n_draws=12, rng=np.random.default_rng(4), n_warmup=0, step_size=0.15, n_leapfrog=20,
              adapt_mass=False, jitter=False, record_trajectories=12)
    for tr in res.trajectories:
        ax[1].plot(tr["path"][:, 0], tr["path"][:, 1], color=S[0], lw=1.2)
        ax[1].scatter(*tr["path"][-1], color=S[0], s=12)
    ax[1].set(title="HMC: 12 leapfrog trajectories (eps 0.15, L 20)")
    save(fig, "04_gibbs_vs_hmc.png")


def fig_leapfrog_energy():
    f = models.gaussian(np.zeros(2), np.diag([1.0, 0.05]))
    th0, p0 = np.array([1.0, 0.1]), np.array([0.5, 1.5])
    lp0, g0 = f(th0)
    H0 = -lp0 + 0.5 * p0 @ p0
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    eps_list = np.array([0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.44, 0.46])
    err = []
    for eps in eps_list:
        n = int(round(3.0 / eps))
        t, p, lp, *_ = leapfrog(th0, p0, g0, eps, n, f, np.ones(2))
        err.append(abs(-lp + 0.5 * p @ p - H0))
    ax[0].loglog(eps_list[:-2], err[:-2], "o-", color=S[0], lw=2, label="energy error after T = 3")
    ax[0].loglog(eps_list[:-2], 0.5 * np.array(err[0]) * (eps_list[:-2] / eps_list[0]) ** 2, "--", color="#898781", label="slope 2")
    ax[0].set(title="Leapfrog energy error is O(eps^2)", xlabel="step size")
    ax[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax[0].set_xticks([0.02, 0.05, 0.1, 0.2, 0.4], ["0.02", "0.05", "0.1", "0.2", "0.4"])
    ax[0].legend()
    for eps, c in ((0.3, S[0]), (0.46, S[7])):
        th, p = th0.copy(), p0.copy()
        lp, g = f(th)
        Hs = []
        for _ in range(60):
            th, p, lp, g, _, ok = leapfrog(th, p, g, eps, 1, f, np.ones(2))
            Hs.append(-lp + 0.5 * p @ p - H0)
        ax[1].plot(Hs, color=c, lw=2, label=f"eps {eps}")
    ax[1].set(title="Stability limit: eps < 2 sd_min = 0.447", xlabel="leapfrog step", ylabel="H - H0", yscale="symlog")
    ax[1].legend()
    save(fig, "05_leapfrog_energy.png")


def fig_diagnostics():
    rng = np.random.default_rng(5)
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.0))
    for rho, c in ((0.0, S[0]), (0.7, S[1]), (0.95, S[2])):
        x = np.zeros(4000)
        for t in range(1, x.size):
            x[t] = rho * x[t - 1] + rng.standard_normal()
        ac = dg.autocorrelation(x)[:40]
        ax[0].plot(ac, color=c, lw=2, label=f"AR(1) rho {rho}: ESS {dg.ess(x[None, :]):.0f} (theory {4000 * (1 - rho) / (1 + rho):.0f})")
    ax[0].set(title="Autocorrelation and effective sample size", xlabel="lag")
    ax[0].legend(fontsize=7)
    chains = rng.standard_normal((4, 600)) + np.array([[0.0], [0.0], [0.0], [1.5]])
    for k in range(4):
        ax[1].plot(chains[k], lw=0.6, color=S[k])
    ax[1].set(title=f"One chain stuck elsewhere: R-hat {dg.rhat(chains):.2f}", xlabel="iteration")
    good = rng.standard_normal((4, 600))
    for k in range(4):
        ax[2].plot(good[k], lw=0.6, color=S[k])
    ax[2].set(title=f"Mixed chains: R-hat {dg.rhat(good):.3f}", xlabel="iteration")
    save(fig, "06_diagnostics.png")


def fig_hierarchical():
    gp = normal_grid_posterior(Y8, S8, tau_prior="uniform", tau_max=60, n_grid=3000)
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.2))
    ax[0].plot(gp.tau, gp.weights / np.gradient(gp.tau), color=S[0], lw=2)
    ax[0].set(title="Exact marginal posterior p(tau | y)", xlabel="tau (between-school sd)", xlim=(0, 40))
    th = gp.posterior_mean_theta()
    for j in range(8):
        ax[1].plot([0, 1], [Y8[j], th[j]], color=S[0], lw=1, marker="o", ms=4)
    ax[1].set(title="Shrinkage: raw estimates (left) to posterior means", xticks=[0, 1], xticklabels=["raw y_j", "E[theta_j | y]"])
    f_c = models.hierarchical_normal_centered(Y8, S8, tau_prior="halfcauchy")
    f_n = models.hierarchical_normal_nc(Y8, S8, tau_prior="halfcauchy")
    for f, c, lab in ((f_c, S[7], "centred"), (f_n, S[0], "non-centred")):
        d, res = run_hmc_chains(f, np.zeros(10), n_chains=2, seed=8, n_draws=800, n_warmup=500, target_accept=0.8)
        post = f.unpack(d.reshape(-1, 10))
        div = sum(r.n_divergent for r in res)
        ax[2].scatter(post["theta"][:, 0], np.log(post["tau"]), s=3, color=c, alpha=0.4, label=f"{lab}: {div} divergences")
    ax[2].set(title="The funnel: theta_1 vs log tau", xlabel="theta_1", ylabel="log tau")
    ax[2].legend(fontsize=7, markerscale=3)
    save(fig, "07_hierarchical.png")


def fig_copula():
    rng = np.random.default_rng(6)
    R = np.array([[1.0, 0.6], [0.6, 1.0]])
    X, U = gaussian_copula(4000, R, [stats.t(4, 0.05, 0.03), stats.beta(40, 50)], rng)
    Xt, _ = gaussian_copula(4000, R, [stats.t(4, 0.05, 0.03), stats.beta(40, 50)], rng, copula="t", df=3)
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.2))
    ax[0].scatter(U[:, 0], U[:, 1], s=2, color=S[0], alpha=0.4)
    ax[0].set(title="Copula uniforms, rho 0.6", xlabel="u_1", ylabel="u_2")
    ax[1].scatter(X[:, 0], X[:, 1], s=2, color=S[0], alpha=0.4)
    ax[1].set(title="Same dependence, own marginals", xlabel="revenue growth (t_4)", ylabel="gross margin (Beta)")
    ax[2].scatter(Xt[:, 0], Xt[:, 1], s=2, color=S[1], alpha=0.4)
    ax[2].set(title="t copula (df 3): joint tails", xlabel="revenue growth", ylabel="gross margin")
    save(fig, "08_copula.png")


def fig_calibration_and_crps():
    rng = np.random.default_rng(7)
    p = rng.uniform(0.3, 0.95, 20000)
    y = (rng.uniform(size=p.size) < p).astype(float)
    timid = 0.62 + 0.4 * (p - 0.62)
    extreme = 1 / (1 + np.exp(-1.8 * np.log(p / (1 - p))))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for q, c, lab in ((p, S[0], "calibrated"), (timid, S[1], "too timid"), (extreme, S[2], "too extreme")):
        rt = M.reliability_table(y, q)
        ax[0].plot([r["p_mean"] for r in rt], [r["obs_rate"] for r in rt], "o-", color=c, lw=2, ms=4,
                   label=f"{lab}: log loss {M.log_loss(y, q).mean():.3f}, slope {M.calibration_slope(y, q)['slope']:.2f}")
    ax[0].plot([0.2, 1], [0.2, 1], ls="--", color="#c3c2b7")
    ax[0].set(title="Reliability diagram", xlabel="forecast probability", ylabel="observed frequency")
    ax[0].legend(fontsize=7)
    x = np.linspace(-4, 4, 400)
    yv = 0.8
    F = stats.norm.cdf(x)
    ax[1].plot(x, F, color=S[0], lw=2, label="forecast CDF F(x)")
    ax[1].step(x, (x >= yv).astype(float), color=S[1], lw=2, where="post", label="outcome step 1{x >= y}")
    ax[1].fill_between(x, F, (x >= yv).astype(float), color=S[0], alpha=0.15)
    ax[1].set(title=f"CRPS = shaded squared area = {M.crps_normal(yv, 0, 1):.3f}", xlabel="x")
    ax[1].legend(fontsize=7)
    save(fig, "09_calibration_crps.png")


def fig_psis():
    rng = np.random.default_rng(8)
    x = np.concatenate([rng.normal(0, 1, 60), [6.0]])
    mu = rng.normal(x.mean(), 1 / np.sqrt(x.size), 4000)
    ll = stats.norm.logpdf(x[None, :], mu[:, None], 1.0)
    loo = psis_loo(ll)
    fig, ax = plt.subplots(figsize=(5.5, 3))
    ax.scatter(np.arange(x.size), loo.k_hat, s=14, color=[S[7] if k > 0.7 else S[0] for k in loo.k_hat])
    ax.axhline(0.7, ls="--", color="#898781", lw=1)
    ax.set(title="PSIS-LOO Pareto k-hat per observation (last = outlier)", xlabel="observation", ylabel="k-hat")
    save(fig, "10_psis_khat.png")


def fig_guidance():
    """Section I maths on synthetic data: Dirichlet-multinomial shrinkage, the value of a record, ordered-logit stability."""
    from scipy import special
    from bec.inference.hierarchical import dirichlet_multinomial_empirical_bayes
    rng = np.random.default_rng(12)
    alpha = np.array([1.5, 3.5, 3.0])                       # lower, maintain, raise (population habit)
    G = 12000
    theta = rng.dirichlet(alpha, size=G)
    n = rng.integers(0, 16, size=G)
    counts = np.array([rng.multinomial(k, t) for k, t in zip(n, theta)], dtype=float)
    eb = dirichlet_multinomial_empirical_bayes(counts[n >= 3])
    a = eb["alpha"]
    own = (1 + counts) / (3 + n[:, None])
    hier = (a + counts) / (a.sum() + n[:, None])
    pooled = np.broadcast_to(counts.sum(axis=0) / counts.sum(), counts.shape)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
    idx = np.flatnonzero((n >= 2) & (n <= 6))[:40]
    for i in idx:
        ax[0].plot([0, 1], [own[i, 2], hier[i, 2]], color=S[0], lw=0.8, marker="o", ms=3, alpha=0.7)
    ax[0].axhline(a[2] / a.sum(), color="#898781", ls="--", lw=1)
    ax[0].set(title="P(raise) shrinks toward the population", xticks=[0, 1], xticklabels=["Dir(1,1,1) + counts", "Dir(EB alpha) + counts"],
              ylabel="P(next update is a raise)")
    ll = lambda P: -(theta * np.log(P)).sum(axis=1)          # expected log loss of the next update, given the true theta
    for P, c, lab in ((pooled, "#898781", "pooled mix"), (own, S[1], "company only"), (hier, S[0], "hierarchical (EB)")):
        m = [ll(P)[n == k].mean() if np.any(n == k) else np.nan for k in range(16)]
        ax[1].plot(range(16), m, color=c, lw=2, marker="o", ms=3, label=lab)
    ax[1].set(title="Expected log loss of the next update", xlabel="earlier updates n", ylabel="mean expected log loss")
    ax[1].text(0.03, 0.04, f"EB alpha = ({a[0]:.1f}, {a[1]:.1f}, {a[2]:.1f})\ntrue alpha = (1.5, 3.5, 3.0)", transform=ax[1].transAxes,
               va="bottom",
               fontsize=7, color="#5f5e5a")
    ax[1].legend(fontsize=7)
    eta = np.linspace(-45, 45, 901)
    c1, d = 0.0, 0.1
    a1, a2 = c1 - eta, c1 + d - eta
    naive = np.log(np.maximum(special.expit(a2) - special.expit(a1), 1e-300))
    stable = -np.logaddexp(0, -a1) - np.logaddexp(0, a2) + (d + np.log(-np.expm1(-d)))
    ax[2].plot(eta, stable, color=S[0], lw=2, label="stable (softplus form)")
    ax[2].plot(eta, naive, color=S[7], lw=1.2, ls="--", label="naive log(F2 - F1)")
    ax[2].set(title="log P(maintain), cutpoints 0 and 0.1", xlabel="linear score eta", ylabel="log probability", ylim=(-120, 5))
    ax[2].annotate("F1 and F2 both round to 1:\nnaive difference = 0", xy=(-37, -100), xytext=(-30, -75), fontsize=7,
                   arrowprops={"arrowstyle": "->", "color": "#898781"})
    ax[2].legend(fontsize=7, loc="upper right")
    save(fig, "11_guidance.png")


if __name__ == "__main__":
    for fn in (fig_beta_updating, fig_normal_and_nig, fig_mh_tuning, fig_gibbs_vs_hmc, fig_leapfrog_energy,
               fig_diagnostics, fig_hierarchical, fig_copula, fig_calibration_and_crps, fig_psis, fig_guidance):
        fn()
