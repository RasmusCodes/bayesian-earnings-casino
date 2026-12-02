# 4. Monte Carlo and correlated assumptions

## Intuition

Most questions about a simulated quarter are expectations: the probability of a beat is
$E[\mathbf 1\{\text{EPS} > c\}]$, the mean value per share is $E[V]$. Monte Carlo replaces the integral by an average
over draws. Its accuracy depends on the number of draws, not on how many drivers the model has.

## Derivation

For iid draws $X_1..X_n$ and $\hat\mu = \frac1n\sum f(X_i)$: by the law of large numbers $\hat\mu \to E f(X)$; by the
central limit theorem $\hat\mu \approx N(\mu, \sigma_f^2/n)$, so the standard error is $\sigma_f/\sqrt n$. For a
probability, $\sigma_f^2 = p(1-p)$: with 10,000 scenarios a probability near 0.5 is known to $\pm 1$ percentage point
(95%), which is why the terminal prints that error next to every probability.

**Antithetic variates.** Use pairs $(Z, -Z)$. For an odd function the pair cancels exactly; in general the variance
of the pair average is $\frac{\sigma^2}{2}(1 + \rho)$ with $\rho = \mathrm{corr}(f(Z), f(-Z)) < 0$ for monotone $f$.

**Control variates.** If $C$ has known mean, $\hat\mu_{cv} = \bar f - \beta(\bar C - EC)$ is unbiased for any $\beta$;
its variance $\sigma_f^2 - 2\beta\,\mathrm{cov}(f, C) + \beta^2\sigma_C^2$ is minimised at
$\beta^* = \mathrm{cov}(f,C)/\sigma_C^2$, reducing variance by the factor $1 - \rho_{fC}^2$. Test: estimating
$E e^U = e - 1$ with $C = U$ cuts the standard error more than fourfold.

**Importance sampling.** $E_p f = E_q[f\,p/q]$. Self-normalised weights $w_i \propto p(X_i)/q(X_i)$ are computed on the
log scale (subtract the maximum before exponentiating). The effective sample size $(\sum w)^2/\sum w^2$ warns when a
few draws dominate - the same idea, made robust, is PSIS-LOO in chapter 9.

## Correlated assumptions: Cholesky and copulas

A bad quarter rarely hurts only one line. If $R = LL^\top$ (Cholesky), then $Z = L\varepsilon$ with
$\varepsilon \sim N(0, I)$ has covariance $L\,I\,L^\top = R$. A **Gaussian copula** maps each $Z_j$ to a uniform
$U_j = \Phi(Z_j)$ and then through any marginal quantile function, $X_j = F_j^{-1}(U_j)$: revenue growth can be a fat-tailed
Student-t and the gross margin a Beta, while the dependence comes from $R$. Ranks survive monotone maps, so the
Spearman correlation of $X$ is that of $Z$: $\rho_S = \tfrac6\pi\arcsin(\rho/2)$ (tested to 0.01).

A Gaussian copula has no joint tail dependence: extreme draws of different drivers become independent in the limit.
A **t copula** divides the normals by a shared $\sqrt{\chi^2_\nu/\nu}$, so a bad draw of the common factor pushes all
drivers into their tails together (test: 1.5x more joint 1% events at the same correlation; figure, right).

**Repairing correlation matrices.** Hand-entered or estimated-with-missing-data correlation matrices are often not
positive semi-definite, and Cholesky fails. `nearest_correlation` implements Higham (2002): alternate projections onto
the PSD cone (clip negative eigenvalues) and onto unit-diagonal symmetric matrices, with Dykstra's correction so
the iteration converges to the *nearest* matrix in the Frobenius norm, not just any valid one.

## Implementation and checks

`bec.inference.montecarlo`; `tests/test_montecarlo.py` (KS distance < 0.01 from each target marginal, Spearman
correlation within 0.01 of theory, the t copula's joint tails, variance-reduction factors, importance weights).

![Copulas](../figures/08_copula.png)

*The same rank dependence (rho 0.6) with uniform, own (t and Beta) and t-copula margins: the t copula's corners fill in.*
