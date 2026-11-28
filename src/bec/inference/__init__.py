"""From-scratch Bayesian inference: conjugate updating, Monte Carlo, MCMC (MH, Gibbs, HMC), diagnostics,
hierarchical models, regression and model comparison. See ``docs/tutorial`` for the derivations."""
from .conjugate import BetaBinomial, DirichletMultinomial, GammaPoisson, NormalInverseGamma, NormalKnownVariance
from .intervals import coverage, equal_tailed, hpd_from_samples, hpd_of_distribution

__all__ = ["BetaBinomial", "DirichletMultinomial", "GammaPoisson", "NormalInverseGamma", "NormalKnownVariance",
           "coverage", "equal_tailed", "hpd_from_samples", "hpd_of_distribution"]
