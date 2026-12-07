# 11. From the maths to an earnings model

How chapters 1-10 become the scenario engine and the research, and what the data said.

## The scenario engine (`bec.forecast`)

**Drivers, not a number.** A quarter is assembled from drivers, each with its own conjugate Bayesian regression
(chapter 9) on its own history and, where it makes economic sense, on other drivers:

| Driver | Modelled series | Regressors |
|---|---|---|
| revenue | $g_t = \log(R_t/R_{t-4})$ | constant, $g_{t-1}$ |
| gross margin | $m_t$ | constant, $m_{t-1}$, $m_{t-4}$ |
| operating expenses | $\log(O_t/O_{t-4})$ | constant, its lag, **this quarter's revenue growth** |
| D&A, non-operating items, capex, other cash items | ratio to revenue | constant, lag |
| tax rate, share count growth | level / log growth | constant (, lag) |

The opex regression makes operating leverage explicit: a coefficient below one (population median 0.32) means costs
grow more slowly than sales, so a revenue beat lifts margins in the simulation by construction.

**Priors from peers.** Each driver's prior is a population prior: fit every one of ~1,000 S&P companies by least
squares and use the cross-sectional median and robust covariance of the coefficients (empirical Bayes, chapter 8).
Two traps handled on the way: the conjugate prior scales coefficient uncertainty by the noise level (chapter 9), so
priors are stored in absolute units; and one-off items (a tax benefit) would set a driver's noise level for years, so
each series is clipped at median +- 4 MAD first (flagged).

**Simulation.** For each scenario: draw $(\beta, \sigma^2)$ from each driver's NIG posterior (parameter
uncertainty), draw correlated shocks from a Gaussian copula whose correlation is the drivers' residual correlation
shrunk toward zero with weight $n/(n+20)$ (chapter 4), compute each driver in dependency order, and map through the
accounting identities (revenue x margin - opex = EBIT; + D&A = EBITDA; + non-operating, taxed when positive = net
income; / shares = EPS; + D&A + other cash - capex = FCF).

**Probabilities and odds.** $P(\text{beat}) = \frac1n\sum\mathbf 1\{Y_i > c\}$ with Monte Carlo error
$\sqrt{p(1-p)/n}$; fair decimal odds $1/p$. **Sensitivity**: the correlation ratio
$\eta^2_j = \mathrm{var}(E[Y\mid X_j])/\mathrm{var}(Y)$ estimated by binning the simulation (it includes effects that
travel through correlated drivers), Spearman correlations, and a tornado of $E[Y]$ in each driver's bottom vs top
decile. For Netflix's Q4 2026, gross margin explains about half of the EPS variance; revenue growth a tenth.

**Valuation per scenario.** Next year's growth comes from the simulated quarter and fades to terminal growth; the
margin moves from the simulated quarter's to an uncertain long-run margin; free cash flow follows the value-driver
formula $\text{FCF} = \text{NOPAT}(1 - g/\text{ROIC})$ and the terminal value $\text{NOPAT}(1-g_\infty/\text{ROIC})/(r-g_\infty)$.
Grouping the value draws by the quarter's EPS tercile shows how little one quarter moves value unless it changes the
long-run margin - terminal value is most of the total.

## The research (`bec.research`, `bec.reaction`)

The pre-registration (`reports/PREREGISTRATION.md`) fixed every model, metric and test before the validation and
test years were touched. In brief:

* **Beat probabilities (A).** Pooled rate (beta-binomial), company rate (Laplace's rule), hierarchical beta-binomial
  (chapter 8), and a Bayesian logistic regression with sector random intercepts fitted by this project's HMC (chapter 6), scored by
  log loss and calibration (chapter 10) with a weekly block bootstrap.
* **Surprise distributions (B, C).** Pooled normal and Student-t vs a hierarchical Student-t fitted by
  Metropolis-within-Gibbs (chapter 5) whose company posteriors are updated on a grid at every forecast origin.
* **Reactions (E).** Student-t regression by Gibbs (scale mixture) of the two-day announcement return on surprises,
  guidance news and expectations, kept separate from the outcome models.
* **Decisions (F).** Integrate the asymmetric reaction function over the predictive surprise distribution (Monte Carlo
  with a copula across EPS, revenue and margin surprises), size bets by quarter-Kelly, pay realistic costs.

## Known answers for sections E and F

`bec synthetic-demo` plants a reaction and checks that the code recovers it (`research/demo.py::reaction_demo`). The
two-day return of each synthetic announcement is

$$\mathrm{CAR}[0,+1] = -0.002 + 2.5\max(e, 0) + 1.5\min(e, 0) + 0.5\,s + 0.04\,t_4 ,$$

with $e$ the EPS surprise over price and $s$ the revenue surprise, both heavy-tailed. Fitted on 2004-2018 (11,800
announcements), the Student-t regression recovers the EPS slopes (2.49 $[2.05, 2.93]$ for beats, 1.75 $[0.84, 2.65]$
for misses) and the tails (5 degrees of freedom against a planted 4), and it beats the normal regression on the
2019-2025 log score (1.505 against 1.411 per announcement), with an out-of-sample $R^2$ of 0.161.

**Winsorising steepens the slopes.** The revenue slopes come out at 0.59 and 0.54 against a planted 0.50. The cause is
the winsorising that the pre-registration fixed for every feature (the training 1st/99th percentiles, a guard against
data errors): it pulls the largest surprises in but leaves the returns they caused, so the line through the clipped
points is steeper. The left panel averages eight synthetic data sets of 120 companies per setting. Without clipping
the same regression recovers 0.50 (0.503 and 0.514 with $t_4$ surprises, 0.500 and 0.487 with $t_{30}$); with clipping
it gives 0.541 and 0.555 with $t_4$ surprises and 0.528 and 0.517 with $t_{30}$: a bias of a few percent, larger when
the tails are heavy.

**Integrate, don't plug in.** The middle panel is why section F integrates. For an asymmetric reaction $g$ the expected
reaction $E[g(s)]$ differs from $g(E[s])$: with slopes 2.5 and 1.5 and a forecast centred at zero with a predictive sd
of 0.4% of the price, $E[g] = (2.5 - 1.5) \times 0.004/\sqrt{2\pi} = 0.16\%$, while the plug-in says zero.

**An edge only where the market ignores the forecast.** The synthetic panel knows each surprise's true predictive
distribution, so section F can run with a perfect forecaster (right panel, 2019-2025). In a market that reacts to the
whole surprise, expected returns come true one for one (slope of realised on expected +0.94 $[+0.79, +1.07]$) and
every strategy earns after costs (Sharpe 1.46 always long, 1.52 on the point forecast, 1.56 with quarter-Kelly sizing;
$t$ about 4). In a market that prices each company's habit and reacts only to the unpredictable part, the same
forecasts are worthless: slope +0.00 $[-0.39, +0.34]$, and no strategy earns its costs ($t$ between -1.0 and -0.6). The
real data look like the second market (item 4 below).

![Sections E and F with planted answers](../figures/13_reaction_decision.png)

`tests/test_reaction_decision.py` checks each piece: the planted slopes within three posterior standard deviations on
light-tailed surprises, the Monte Carlo expected reaction and its variance against the closed form above, the cost
and Kelly rules, the daily book, and the edge that appears only in the first market.

## What the data said

1. **Pooling helps; the right amount is learnable but drifts.** The hierarchical beat model beat the pooled rate
   (H1), the feature model beat both (H2), and a company's surprises are better forecast with shrinkage toward the
   population than without (H4) - enough to make a bias-corrected consensus more accurate than the consensus itself
   (H5). But the empirically estimated pooling was too strong for drifting company propensities.
2. **Calibrated is harder than accurate.** The best beat model was slightly too timid (H3 failed); the hierarchical
   surprise model's intervals covered at their nominal rates; normal models failed badly in the tails.
3. **Heavy tails are structural.** Student-t errors won every time they were tested (surprises, reactions).
4. **Predictable outcomes, unpredictable reactions.** Beats are predictable (AUC 0.72 on the test years, 0.73 in
   2026), and realised news explains 6% of announcement returns, but forecast announcement returns built from
   public information have no correlation with realised ones (0.002); no trading edge survived costs (H8, H9).
5. **Words add a little once the numbers are known, and it takes scale to see it.** Press-release tone
   (Loughran-McDonald lists, tables and safe-harbour text removed) is nearly uncorrelated with the surprises. On
   1,458 semiconductor announcements adding it to the reaction model did not improve out-of-sample predictions; on
   all 39,342 S&P 500 releases since 2004 (pre-registered, section K) it did, slightly: about +17 bp of announcement
   return per standard deviation of tone, out-of-sample R^2 from 6.56% to 6.66%. The semiconductor estimate pointed
   the same way; with 27 times fewer announcements its interval could not exclude zero.
6. **Bayesian combination needs honest variances.** A history-only driver model was three times worse than
   consensus, and naive precision-weighted fusion made the consensus forecast worse, because the driver model's
   posterior was overconfident relative to its real errors.
7. **Guidance habits are real but not one-dimensional.** A company's record of raising, maintaining and lowering its
   full-year guidance predicts its next update (after a raise, another raise 60% of the time against 47% overall).
   The hierarchy beat one market-wide mix but again pooled too hard, and an unordered model beat the ordered logit,
   because a habit of raising does not make a cut any less likely (section I, chapter 12). The market already knows
   the habit: announcement returns follow the surprise in a revision, not its forecastable part (section J).

## Where to go next

A dynamic hierarchy (company log-odds following a random walk) addresses the drifting propensities directly;
out-of-sample error variances would make forecast fusion work; and the decision test shows the next edge must come
from information that is not already public at the origin.
