"""Reference fits with production libraries (optional dependencies: ``pip install -e .[compare]``).

The from-scratch samplers are checked against:

* **NumPyro's NUTS** (JAX) - the same hierarchical models as ``bec.inference.models``, written in NumPyro's
  modelling language. NUTS chooses its own path length (No-U-Turn criterion) where our HMC uses a jittered fixed
  length, so we compare posterior summaries and efficiency (ESS per second), not individual draws.
* **ArviZ** - R-hat, ESS and PSIS-LOO computed by ArviZ on the same draws as ``bec.inference.diagnostics`` /
  ``bec.inference.compare``.

Nothing in the forecasting pipeline depends on these libraries; they are the "trusted second opinion".
"""
from __future__ import annotations

import time

import numpy as np

__all__ = ["numpyro_available", "nuts_hierarchical_normal", "nuts_hierarchical_logistic", "nuts_ordered_logit",
           "arviz_diagnostics", "arviz_loo"]


def numpyro_available() -> bool:
    try:
        import numpyro  # noqa: F401
        import jax  # noqa: F401
        return True
    except Exception:  # pragma: no cover - optional dependency
        return False


def _run_nuts(model, n_warmup: int, n_draws: int, n_chains: int, seed: int, **data):
    import jax
    from numpyro.infer import MCMC, NUTS

    kernel = NUTS(model, target_accept_prob=0.8)
    mcmc = MCMC(kernel, num_warmup=n_warmup, num_samples=n_draws, num_chains=n_chains, chain_method="sequential",
                progress_bar=False)
    t0 = time.perf_counter()
    mcmc.run(jax.random.PRNGKey(seed), **data)
    elapsed = time.perf_counter() - t0
    samples = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()}
    extra = mcmc.get_extra_fields(group_by_chain=True)
    div = int(np.asarray(extra.get("diverging", np.zeros(1))).sum())
    return samples, {"seconds": elapsed, "divergences": div}


def nuts_hierarchical_normal(y, s, n_warmup: int = 1000, n_draws: int = 1000, n_chains: int = 4, seed: int = 0,
                             tau_prior: str = "uniform", tau_scale: float = 5.0, centered: bool = False):
    """Eight-schools model in NumPyro (non-centred by default). Returns ({'mu','tau','theta'}, info)."""
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    def model(y, s):
        mu = numpyro.sample("mu", dist.ImproperUniform(dist.constraints.real, (), ()))
        if tau_prior == "uniform":
            tau = numpyro.sample("tau", dist.ImproperUniform(dist.constraints.positive, (), ()))
        elif tau_prior == "halfcauchy":
            tau = numpyro.sample("tau", dist.HalfCauchy(tau_scale))
        else:
            tau = numpyro.sample("tau", dist.HalfNormal(tau_scale))
        J = y.shape[0]
        with numpyro.plate("J", J):
            if centered:
                theta = numpyro.sample("theta", dist.Normal(mu, tau))
            else:
                eta = numpyro.sample("eta", dist.Normal(0.0, 1.0))
                theta = numpyro.deterministic("theta", mu + tau * eta)
            numpyro.sample("y", dist.Normal(theta, s), obs=y)

    samples, info = _run_nuts(model, n_warmup, n_draws, n_chains, seed, y=jnp.asarray(y, dtype=jnp.float32),
                              s=jnp.asarray(s, dtype=jnp.float32))
    return {k: samples[k] for k in ("mu", "tau", "theta")}, info


def nuts_hierarchical_logistic(X, y, group, n_groups: int, n_warmup: int = 500, n_draws: int = 500, n_chains: int = 2,
                               seed: int = 0, beta_sd: float = 1.0, mu_sd: float = 2.5, tau_scale: float = 1.0):
    """Same model as ``models.hierarchical_logistic_nc``."""
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    p = X.shape[1]

    def model(X, g, y):
        beta = numpyro.sample("beta", dist.Normal(jnp.zeros(p), beta_sd).to_event(1))
        mu = numpyro.sample("mu", dist.Normal(0.0, mu_sd))
        tau = numpyro.sample("tau", dist.HalfNormal(tau_scale))
        with numpyro.plate("G", n_groups):
            eta = numpyro.sample("eta", dist.Normal(0.0, 1.0))
        alpha = numpyro.deterministic("alpha", mu + tau * eta)
        numpyro.sample("y", dist.Bernoulli(logits=alpha[g] + X @ beta), obs=y)

    samples, info = _run_nuts(model, n_warmup, n_draws, n_chains, seed, X=jnp.asarray(X), g=jnp.asarray(group),
                              y=jnp.asarray(y))
    return {k: samples[k] for k in ("beta", "mu", "tau", "alpha")}, info


def nuts_ordered_logit(X, y, n_warmup: int = 500, n_draws: int = 500, n_chains: int = 2, seed: int = 0,
                       beta_sd: float = 1.0, cut_sd: float = 2.5):
    """Same model as ``models.ordered_logit``, with NumPyro's own ``OrderedLogistic`` likelihood."""
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    p = X.shape[1]

    def model(X, y):
        beta = numpyro.sample("beta", dist.Normal(jnp.zeros(p), beta_sd).to_event(1))
        c1 = numpyro.sample("c1", dist.Normal(0.0, cut_sd))
        u = numpyro.sample("u", dist.Normal(0.0, 1.0))
        numpyro.sample("y", dist.OrderedLogistic(X @ beta, jnp.stack([c1, c1 + jnp.exp(u)])), obs=y)

    samples, info = _run_nuts(model, n_warmup, n_draws, n_chains, seed, X=jnp.asarray(X), y=jnp.asarray(y))
    return {k: samples[k] for k in ("beta", "c1", "u")}, info


def arviz_diagnostics(draws: np.ndarray) -> dict[str, float]:
    """R-hat / ESS by ArviZ for a (chains, draws) array; supports ArviZ 0.x and 1.x."""
    try:
        import arviz_stats as azs  # ArviZ >= 1.0 splits stats into arviz_stats
        rh = float(np.asarray(azs.rhat(np.asarray(draws), method="rank", chain_axis=0, draw_axis=1)))
        eb = float(np.asarray(azs.ess(np.asarray(draws), method="bulk", chain_axis=0, draw_axis=1)))
        et = float(np.asarray(azs.ess(np.asarray(draws), method="tail", prob=(0.05, 0.95), chain_axis=0, draw_axis=1)))
        return {"rhat": rh, "ess_bulk": eb, "ess_tail": et}
    except Exception:
        import arviz as az
        x = np.asarray(draws)
        return {"rhat": float(az.rhat(x)), "ess_bulk": float(az.ess(x, method="bulk")),
                "ess_tail": float(az.ess(x, method="tail"))}


def arviz_loo(loglik: np.ndarray) -> dict[str, float]:
    """PSIS-LOO elpd by ArviZ for a (draws, observations) log-likelihood matrix (single chain layout)."""
    try:
        import arviz_stats as azs
        from arviz_base import from_dict
        dt = from_dict({"posterior": {"x": np.zeros((1, loglik.shape[0]))},
                        "log_likelihood": {"y": np.asarray(loglik)[None, :, :]}})
        res = azs.loo(dt, pointwise=True, reff=1.0)
        return {"elpd": float(res.elpd), "p_eff": float(res.p), "k_max": float(np.max(np.asarray(res.pareto_k)))}
    except Exception:
        import arviz as az
        idata = az.from_dict(posterior={"x": np.zeros((1, loglik.shape[0]))},
                             log_likelihood={"y": np.asarray(loglik)[None, :, :]})
        res = az.loo(idata, pointwise=True)
        return {"elpd": float(res.elpd_loo), "p_eff": float(res.p_loo), "k_max": float(np.max(res.pareto_k.values))}
