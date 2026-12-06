# Pre-registration addendum 4: management tone in every S&P 500 earnings release (section K)

Written 2026-12-06, before any release of the new sample was downloaded, before tone was computed on any release
outside the exploratory semiconductor sample and before tone was related to any return outside that sample.
Committed to git before the analysis code and before the download; the commit hash is the timestamp.

**Why.** The original specification asks the reaction model to cover management commentary. The pre-registration
listed it only as exploratory (section E), and the exploratory study (report section 5, commit `c2a68b5`) used the 27
semiconductor companies whose releases happened to be cached locally: 1,458 announcements, a tone effect of +36 bp of
CAR[0,+1] per standard deviation over the full sample (95% interval -1 to +78 bp) and a test-period log-score gain of
-0.00006 [-0.0037, +0.0038]. That sample cannot tell an effect of a few tens of basis points from zero. Every listed
US company has furnished its earnings release to the SEC under Form 8-K item 2.02 since 23 August 2004, so the same
measurement can be made on the whole S&P 500 panel.

## What had been seen

* The exploratory study (numbers above), its code (`section_tone` in `scripts/run_research.py`,
  `src/bec/reaction/tone.py`) and its 3,170 releases.
* Section E's reaction model R2 (fitted 2004-2018; test log score 1.4212, out-of-sample R^2 6.3%) and its coefficients.
* For the new sample, filing metadata only: EDGAR's filing index of the sample's companies (65,503 original 8-K
  filings that list item 2.02, from 914 of 921 CIKs), the number of announcements matched to such a filing per year
  (table below) and the distribution of the gap between filing and announcement, which set the window. Within a
  window of -7 to +14 days, 37,780 of the 39,787 closest filings were accepted on the announcement date, 1,080 a day
  later, 456 a day earlier, 388 two to six days later, 30 two or three days earlier and 53 outside -3..+6.
* The text extraction written for this study (`src/bec/data/releases.py`) was checked against the earnings-engine
  extraction on 394 releases of the semiconductor sample, already studied. Word counts agree (median ratio 1.00 before
  and after cleaning; the middle 50% within -1% / +2%). Where they differ, the old extraction had merged paragraphs, so
  the safe-harbour filter also removed text that was not safe harbour. No dictionary was applied in that check.
* No release from outside the semiconductor sample had been downloaded or read, no tone had been computed on one, and
  no return had been related to anything new.

## Sample

* **Announcements**: section E's reaction sample (S&P 500 members at the announcement with CAR[0,+1] in CRSP and an
  EPS consensus of at least two estimates) dated **2004-08-23 to 2025-12-31**: 42,294 announcements, 943 companies.
* **Company identifier**: the CIK in Compustat (`comp.company`), available for 41,877 announcements. It is the current
  CIK: a company that reorganised under a new CIK (Google into Alphabet in 2015, Disney in 2019, Medtronic in 2015)
  loses its earlier filings. This shows in the match rate and is not repaired.
* **Filing**: an original 8-K (not 8-K/A) that lists item 2.02 in EDGAR's index. The gap is the acceptance date in New
  York time minus the I/B/E/S announcement date, in calendar days, within **-3 to +6**: an after-hours release on a
  Friday can carry the next Monday's date in I/B/E/S, and item 2.02 allows four business days, which a weekend
  stretches to six calendar days. An announcement takes the filing with the smallest absolute gap (ties: the earlier
  acceptance); a filing chosen by two announcements stays with the closer one and the other goes unmatched
  (`bec.data.releases.match_releases`).
* Matched announcements, 39,734 of 42,294 (93.9%):

| | 2004 | 2005 | 2006 | 2007 | 2008 | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| announcements | 534 | 1,965 | 1,950 | 1,973 | 1,981 | 1,978 | 1,981 | 1,978 | 1,990 | 1,984 | 1,993 |
| matched | 472 | 1,733 | 1,731 | 1,764 | 1,802 | 1,825 | 1,849 | 1,833 | 1,847 | 1,847 | 1,863 |
| rate | 88.4% | 88.2% | 88.8% | 89.4% | 91.0% | 92.3% | 93.3% | 92.7% | 92.8% | 93.1% | 93.5% |

| | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| announcements | 2,001 | 1,999 | 2,002 | 2,006 | 1,997 | 1,997 | 2,003 | 1,996 | 1,998 | 1,995 | 1,993 |
| matched | 1,871 | 1,885 | 1,898 | 1,915 | 1,922 | 1,929 | 1,945 | 1,935 | 1,953 | 1,957 | 1,958 |
| rate | 93.5% | 94.3% | 94.8% | 95.5% | 96.2% | 96.6% | 97.1% | 96.9% | 97.7% | 98.1% | 98.2% |

  Training years (to 2018): 26,135 of 28,315 matched; test years: 13,599 of 13,979.
* **Release text**: the filing's full submission file, its EX-99 exhibits converted to text by `bec.data.releases`
  (extractor `bec-releases-1`: HTML table rows become `a | b | c` lines, paragraphs are kept, rows of numbers aligned
  in plain text become the same rows). The release is EX-99.1, else EX-99.01, else EX-99, else an EX-99 exhibit
  described as a release, else the first EX-99 exhibit with text (`pick_release_text(docs, fallback_first=True)`).
  Filings that fail to download are retried for up to three passes; any still missing are reported.
* An announcement enters the analysis if its cleaned release (`clean_release_text`: table rows, contact lines and
  safe-harbour paragraphs removed) has at least 100 words, as in the exploratory study.
* **Periods**: train **2004-08-23 to 2018-12-31** (section E's training years from the first day of item 2.02), test
  **2019-2025**. 2026 has no CRSP returns.

## Variables

* **Net tone** = 100 x (positive - negative words) / words of the cleaned release, with the Loughran-McDonald master
  dictionary already used by the exploratory study (`data/raw/lm/LM_MasterDictionary.csv`); standardised with the
  training mean and standard deviation.
* **Abnormal tone** = net tone minus the mean net tone of the same company's (CIK's) earlier releases in this sample,
  at least four; standardised the same way. A company's first four releases have none: set to 0 with a presence
  indicator, as in the exploratory study.

## Model

Section E's R2: a Student-t regression of CAR[0,+1] on section E's 16 columns (constant; EPS and revenue surprises,
each split by sign; gross-margin surprise; next-quarter revenue, next-quarter EPS and fiscal-year EPS guidance against
the consensus, each with a presence indicator; run-up CAR[-21,-2]; dispersion; 3-month revision), winsorised at the
training 1st and 99th percentiles, Gibbs sampling with 1,500 draws after 500 warm-up (seed 61). Fitted on this
sample's training announcements and scored on its test announcements conditional on the realised news, as in
section E. Three variants on the same announcements: **(a)** numbers and guidance only; **(b)** (a) + net tone;
**(c)** (a) + abnormal tone and its presence indicator.

## Hypotheses

* **HT1**: (b) has a higher mean log predictive density than (a) on 2019-2025.
* **HT2**: (b)'s predictive mean has a lower mean squared error than (a)'s on 2019-2025 (a higher out-of-sample R^2).
* **HT3**: (c) has a higher mean log predictive density than (a) on 2019-2025.
* Inference: per-announcement differences, block bootstrap by calendar week of the announcement (2,000 resamples,
  seeds 71-73); p = share of resamples whose mean gain is at or below zero; Holm adjustment across HT1-HT3 at 5%. A
  hypothesis is supported if the Holm procedure rejects it.

**Power.** Section E's R2 has a residual scale of 4.07% and 5 degrees of freedom. A tone effect of b per standard
deviation then raises the expected log score by about (1/2)(nu + 1)/(nu + 3) b^2 / s^2: 0.0009 for b = 20 bp (the
exploratory training estimate was 23 bp), 0.0020 for 30 bp and 0.0002 for 10 bp. With about 13,000 test announcements
the standard error of the mean gain is about 0.0004 at 20 bp, so HT1 would be supported a little more often than not
at 20 bp, nearly always at 30 bp and seldom at 10 bp.

**Stated expectation.** The exploratory point estimates (+23 bp in training, +36 bp over the full sample) and the
literature (more positive releases meet better announcement returns given the numbers; e.g. Davis, Piger & Sedor
2012) point to a positive effect of a few tens of basis points: HT1 and HT2 supported. HT3 not supported (abnormal tone
was zero in the exploratory sample).

## Pre-specified summaries (no hypothesis)

* The tone coefficients (per standard deviation, 95% interval) of the training fit, of a fit on all 2004-2025
  announcements and of a fit on the test announcements alone.
* Correlations of net tone with the EPS surprise, the revenue surprise and the guidance news.
* Mean net tone, its standard deviation and the share of positive releases by year.
* Test-period mean CAR[0,+1] and mean residual of variant (a) by decile of net tone (training cutoffs).

## Robustness (fixed now, reported whatever they show)

For each: the log-score and R^2 gains of net tone over variant (a) on its own test announcements, and the tone
coefficient.

1. Matches within one day of the announcement (the exploratory study's rule).
2. CAR[-1,+1] instead of CAR[0,+1].
3. R1 (normal errors) instead of R2.
4. The shares of positive and of negative words as two features instead of net tone.
5. A second out-of-sample period: fit on 2004-08-23 to 2014-12-31, score on 2015-2018 (standardised on that fit's
   years).
6. Tone of the uncleaned release (tables and safe-harbour paragraphs left in).
7. Excluding every company with releases in the earnings-engine cache that the exploratory study used.

## Before the run

* **Data check, word counts only** (no dictionary, no tone): after the download, the share of matched announcements
  whose release has text and at least 100 cleaned words, by year. If it is below 90% in any year, the extraction is
  inspected on that year's filings (structure only) and fixed before any tone is computed; a fix is reported as a
  deviation.
* **Placebo dry run**: the full analysis with every return replaced by random noise and all outputs sent to a scratch
  folder, to test the code path. Then one real run.

## Reporting rules

Reported whatever the sign, with every check above. The README, report, project page and terminal will show HT1-HT3
next to the other hypotheses and in the overall count. The exploratory semiconductor study stays in the report as it
is. Anything else is exploratory.
