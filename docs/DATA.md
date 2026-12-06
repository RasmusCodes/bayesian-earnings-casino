# Data

| Source | What | Access | Licence | In the repo |
|---|---|---|---|---|
| SEC EDGAR XBRL `companyfacts` | quarterly statements of the template companies | free API (`data.sec.gov`) | public domain | yes: `templates/data/*_history.csv` |
| I/B/E/S (LSEG) via WRDS | consensus snapshots (EPS, revenue, gross margin, EBITDA, ...), actuals with announcement times, company guidance, surprise summaries | your WRDS account | licensed | **no** - only derived statistics |
| CRSP via WRDS | daily returns, prices, quotes (to 2025-12-31), S&P 500 membership and index | your WRDS account | licensed | **no** - only derived statistics |
| Compustat via WRDS | quarterly line items for population priors | your WRDS account | licensed | **no** - only aggregate prior parameters |
| SEC EDGAR 8-K item 2.02 press releases | text of earnings releases for the tone study (semiconductor companies) | read from a local cache (`BEC_RELEASES_DIR`, format in `bec/reaction/tone.py`) | public domain | no - only tone statistics |
| Loughran-McDonald master dictionary | positive / negative / uncertainty word lists | download from sraf.nd.edu, `BEC_LM_DICTIONARY` or `data/raw/lm/` | free for academic use | no |
| Synthetic | panels with known answers: beat probabilities, surprises, guidance revisions and how prices react to them | `bec.data.synthetic` | MIT | generated on demand |
| Your CSVs | history, expectations (e.g. your own consensus), events | `bec.data.csv_provider` | yours | never committed by the code |

## WRDS pull (`scripts/pull_wrds.py`, `bec/data/wrds.py`)

Universe: every security in the S&P 500 at any time since 2002 (`crsp.dsp500list_v2`, survivorship-free) plus the
template companies. I/B/E/S tickers come from WRDS's CRSP-I/B/E/S link (`score <= 2`). 38 tables, 9.3 million rows
(2026-11-27): see `data/raw/wrds/manifest.json` (rows, columns, query hash and query text per table).

Gotchas found and handled:

* The **unadjusted** non-EPS I/B/E/S tables hold only per-share measures (GAAP EPS, cash flow per share). Revenue,
  gross margin, EBITDA etc. are not per share, so split adjustment does not affect them: they come from the
  adjusted tables (`act_xepsus`, `statsum_xepsus`).
* EPS uses the unadjusted tables so the consensus and the actual share a basis with the same day's CRSP price;
  events whose CRSP cumulative price factor changed between the consensus snapshot and the announcement
  (a split in between) are flagged and dropped from EPS comparisons (45 of 44,005 events).
* Guidance codes (from `tr_ibes_guidance` lookup tables): `guidance_code` 01 = below consensus, 02 = above,
  03 = in line, 06 = no comparison; `range_desc` 01 = range, 02 = point; `diff_code` 01 = comparable basis.
* Fiscal-year EPS guidance and the consensus at that moment can be on different bases: 3 of 4,308 test-period
  guidance updates imply a gap of more than 50% of the share price between the consensus and the previous guidance.
  Statistics built on that gap (section J's implied revision) are reported as medians and rank correlations.
* CRSP's v2 daily file ends 2025-12-31; S&P membership too. For announcements in 2026 (I/B/E/S runs to
  August 2026) membership is carried forward from 2025-12-31 and flagged (`sp500_carried`); these events are used
  only for the outcome-only extension, never for returns.

## Point-in-time event panel (`bec/data/panel.py`)

One row per (I/B/E/S ticker, fiscal quarter):

* **origin** = announcement date - 3 days; the consensus is the latest monthly snapshot for the same fiscal period
  dated on or before the origin; the "lag" snapshot (for revision features) is the latest on or before origin - 90 days;
* **guidance known at the origin** for this quarter (latest issued on or before the origin);
* **announcement-time news** (reaction model only): next-quarter and fiscal-year guidance issued within a day of the
  announcement, compared with the I/B/E/S consensus at that moment (`mean_at_date`) and with the previous guidance;
  the same fiscal-year EPS pair (`fy_eps_guide_mid` vs `fy_eps_prev_guide_mid`, the previous I/B/E/S guidance record
  for that fiscal year) is the **outcome** of the guidance-revision models (section I: lower / maintain / raise,
  threshold $0.005), which are forecast from information dated three days earlier;
* **reaction day**: the first trading day on or after the announcement date, or the next one if the announcement
  time is 16:00 or later (37% of events); CAR[0,+1] = sum of daily stock minus S&P 500 (value-weighted, with
  dividends) returns over the reaction day and the next session; CAR[-1,+1] around the announcement date as a
  timing-robust check (correlation 0.92); run-up CAR[-21,-2]; drift CAR[+2,+61];
* **costs**: closing quoted half-spread two sessions before the announcement;
* **sector**: Compustat GICS sector (current classification - a known, minor look-ahead in grouping only).

## Template histories (`bec/data/sec.py`)

Quarters are recovered from XBRL facts: three-month facts where reported; year-to-date differences for cash-flow
items (Q2 = 6M - 3M, Q3 = 9M - 6M, Q4 = FY - 9M); Q4 = FY - (Q1 + Q2 + Q3) when no nine-month figure exists; latest
filed value wins for restated periods; tags tried in priority order, with year-to-date differences allowed to bridge
only tags of the same meaning (AAOI moved its capex tag in mid-2026; Coherent's annual D&A tag differs from its
quarterly one and must not be differenced against it). Company-specific notes are in each `templates/companies/*.yaml`.

## CSV import schemas

Header-only templates in `templates/csv/`.

**history** - one row per quarter, millions, ratios as fractions:
`period_end, revenue, gross_profit, operating_income, da, pretax, tax, net_income, eps_diluted, shares, cfo, capex`
(only `period_end` and `revenue` are required; `gross_margin` may replace `gross_profit`).

**expectations** - `ticker, period, measure, value, kind, source` with measure in revenue, gross_margin,
operating_margin, ebitda, eps_gaap, fcf, ebit, net_income and kind in consensus, guidance, user.

**events** - `ticker, pends, anndats, eps_actual, eps_meanest, eps_numest, sal_actual, sal_meanest, sal_numest,
price_origin, car_0_1` (the first five required).

Licensing rule of thumb: anything you import from a licensed source stays on your machine. The exports in
`results/` contain only aggregates; `results/private/` (git-ignored) holds per-event predictions.
