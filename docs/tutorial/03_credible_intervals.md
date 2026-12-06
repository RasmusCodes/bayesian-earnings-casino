# 3. Credible intervals

## Intuition

A 90% credible interval contains the parameter with posterior probability 0.9 - a direct probability statement,
unlike a confidence interval. There are many such intervals; two are standard.

## Definitions

* **Equal-tailed**: $[F^{-1}(0.05), F^{-1}(0.95)]$ for a 90% interval. Invariant under monotone transforms: the
  interval for $\log\sigma$ maps exactly to the interval for $\sigma$.
* **Highest posterior density (HPD)**: the shortest interval with probability $\gamma$. For a unimodal density, every
  point inside has higher density than every point outside, so the endpoints have equal density.

**HPD from a distribution.** Minimise the width $w(p) = F^{-1}(p + \gamma) - F^{-1}(p)$ over the lower-tail mass
$p \in [0, 1-\gamma]$. At an interior optimum $w'(p) = 1/f(u) - 1/f(l) = 0$, i.e. $f(l) = f(u)$ - the equal-density
property (tested: `b.pdf(lo) == b.pdf(hi)`). For monotone densities (e.g. Beta(0.5, 3)) the optimum sits on the
boundary, so the code also compares the two edge solutions.

**HPD from samples** (Chen & Shao 1999): sort the $n$ draws and take the shortest window containing
$\lceil\gamma n\rceil$ of them. It converges to the HPD interval for unimodal posteriors; for multimodal posteriors
the shortest *set* is a union of intervals and a single interval is the wrong summary.

## Frequentist check

Credible intervals from a correct model should *cover* the truth at their nominal rate when the truth is drawn
from the prior. The research uses the same idea on real data: if 80% predictive intervals for surprises contain
79.7% of realised surprises (they do, for the hierarchical model on 2019-2025 revenue), the forecaster is calibrated
at that level. `bec.inference.intervals.coverage` computes it.

## A synthetic example

A company missed once in nine quarters. Under a flat prior the posterior of its miss rate is Beta(2, 9), skewed to the
right (left panel). The 90% equal-tailed interval is [0.037, 0.394], width 0.357; the 90% HPD interval is
[0.013, 0.343], width 0.330: the same mass, bought near the mode instead of in the thin right tail, and its ends have
equal density. The middle panel is the HPD search itself: the width $w(p)$ is smallest when 0.7% of the mass is left
below the interval, not the 5% of the equal-tailed choice.

The right panel holds the truth fixed and repeats the experiment ten quarters at a time. Only eleven outcomes are
possible, so at any one miss rate between 0.05 and 0.95 the coverage swings between 0.82 and 0.97 for the
equal-tailed interval and between 0.78 and 0.98 for the HPD interval. Near zero the equal-tailed interval fails
outright: after ten clean quarters it starts at 0.0047 and so misses every smaller rate, while the HPD interval
starts at zero. Averaged over the flat prior both cover 0.900, as they must: the guarantee is an average over the
prior, not a promise at every truth.

![Equal-tailed and HPD intervals, the HPD search, and coverage](../figures/12_credible_intervals.png)

## Implementation and checks

`bec.inference.intervals`: `equal_tailed`, `hpd_from_samples`, `hpd_of_distribution`. `tests/test_conjugate.py::test_intervals`
checks that the HPD of a symmetric normal equals the equal-tailed interval, that the HPD of a skewed Beta is shorter
with the same mass, and that the sample version converges to the analytic one with 200,000 draws.
