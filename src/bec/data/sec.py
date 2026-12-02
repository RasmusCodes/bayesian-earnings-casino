"""SEC EDGAR XBRL ``companyfacts`` -> a quarterly history in the shape the driver models expect.

Public data (US government, no licence restrictions), so template histories built from it can ship with the repo
and the web demo. The SEC asks automated clients to identify themselves: set ``BEC_SEC_USER_AGENT`` to something
like ``"Your Name your@email"``; otherwise a generic client string is sent. Responses are cached under
``data/cache/sec/``.

How quarters are recovered (the XBRL traps are real):

* income-statement items are reported for three-month periods in 10-Qs, but the fourth quarter usually appears only
  inside the annual figure: Q4 = fiscal year - nine months year-to-date;
* cash-flow items (operating cash flow, capex, D&A) are reported year-to-date: Q2 = 6M - 3M, Q3 = 9M - 6M,
  Q4 = FY - 9M;
* the same period can be reported several times (restatements, comparatives in later filings): the latest filed
  value wins;
* a concept can move between tags over the years (e.g. ``SalesRevenueNet`` -> ``RevenueFromContractWith...``):
  each item lists tags in priority order and, per quarter, the first tag that has a value is used.
"""
from __future__ import annotations

import gzip
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["CONCEPTS", "fetch_companyfacts", "quarterly_history", "load_history"]

GENERIC_UA = "bec-research-client/0.1"

#: item -> (unit, [tag groups in priority order], kind) ; kind: "flow" (income statement, quarterly + FY),
#: "ytd" (cash flow, year-to-date), "per_share", "shares". A group "A|B" holds tags with the same meaning that a
#: filer switched between: year-to-date differences may bridge them. Different groups are never mixed within a
#: difference (e.g. annual total D&A minus nine months of depreciation only would invent a fourth quarter).
CONCEPTS: dict[str, tuple[str, list[str], str]] = {
    "revenue": ("USD", ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
                        "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueGoodsNet"], "flow"),
    "cost_of_revenue": ("USD", ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold",
                                "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization"], "flow"),
    "gross_profit": ("USD", ["GrossProfit"], "flow"),
    "operating_income": ("USD", ["OperatingIncomeLoss"], "flow"),
    "pretax": ("USD", ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
                       "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
                       "IncomeLossFromContinuingOperationsBeforeIncomeTaxesDomestic"], "flow"),
    "tax": ("USD", ["IncomeTaxExpenseBenefit"], "flow"),
    "net_income": ("USD", ["NetIncomeLoss", "NetIncomeLossAvailableToCommonStockholdersBasic", "ProfitLoss"], "flow"),
    "eps_diluted": ("USD/shares", ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted"], "per_share"),
    "shares": ("shares", ["WeightedAverageNumberOfDilutedSharesOutstanding",
                          "WeightedAverageNumberOfShareOutstandingBasicAndDiluted"], "shares"),
    "da": ("USD", ["DepreciationDepletionAndAmortization", "DepreciationAmortizationAndAccretionNet",
                   "DepreciationAndAmortization", "Depreciation"], "ytd"),
    "cfo": ("USD", ["NetCashProvidedByUsedInOperatingActivities",
                    "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"], "ytd"),
    "capex": ("USD", ["PaymentsToAcquirePropertyPlantAndEquipment|PaymentsToAcquireOtherPropertyPlantAndEquipment",
                      "PaymentsToAcquireProductiveAssets"], "ytd"),
    "interest_expense": ("USD", ["InterestExpense", "InterestExpenseNonoperating", "InterestExpenseDebt"], "flow"),
    "rnd": ("USD", ["ResearchAndDevelopmentExpense",
                    "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost"], "flow"),
    "sga": ("USD", ["SellingGeneralAndAdministrativeExpense"], "flow"),
    "sbc": ("USD", ["ShareBasedCompensation", "AllocatedShareBasedCompensationExpense"], "ytd"),
}


def fetch_companyfacts(cik: int, cache_dir: str | Path, max_age_days: float = 7.0, user_agent: str | None = None) -> dict:
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"CIK{int(cik):010d}.json.gz"
    if path.exists() and (time.time() - path.stat().st_mtime) < max_age_days * 86400:
        return json.loads(gzip.decompress(path.read_bytes()))
    import requests
    ua = user_agent or os.environ.get("BEC_SEC_USER_AGENT") or GENERIC_UA
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(cik):010d}.json"
    r = requests.get(url, headers={"User-Agent": ua, "Accept-Encoding": "gzip, deflate"}, timeout=60)
    r.raise_for_status()
    path.write_bytes(gzip.compress(r.content))
    return r.json()


def _facts(cf: dict, tag: str, unit: str) -> pd.DataFrame:
    node = cf.get("facts", {}).get("us-gaap", {}).get(tag)
    if not node or unit not in node.get("units", {}):
        return pd.DataFrame()
    df = pd.DataFrame(node["units"][unit])
    if "start" not in df:
        return pd.DataFrame()
    df = df[df.form.isin(["10-Q", "10-K", "10-Q/A", "10-K/A", "10-KT", "20-F", "40-F"])].copy()
    df["start"] = pd.to_datetime(df.start)
    df["end"] = pd.to_datetime(df.end)
    df["filed"] = pd.to_datetime(df.filed)
    df["days"] = (df.end - df.start).dt.days
    return df.sort_values("filed").drop_duplicates(["start", "end"], keep="last")


def _quarterize(df: pd.DataFrame, kind: str) -> pd.Series:
    """Quarterly values indexed by period end from 3-month, year-to-date and annual facts."""
    if df.empty:
        return pd.Series(dtype=float)
    q = (df[df.days.between(80, 100)].sort_values("filed").drop_duplicates("end", keep="last")
         .set_index("end").val.astype(float))
    out = dict(q)
    if kind in ("flow", "ytd"):
        ytd = df[df.days.between(170, 290) | df.days.between(350, 380)]
        for start, g in ytd.groupby("start"):
            q1 = df[(df.start == start) & df.days.between(80, 100)]
            points = [(row.end, float(row.val), int(row.days)) for row in g.itertuples()]
            if not q1.empty:
                points = [(q1.end.iloc[-1], float(q1.val.iloc[-1]), int(q1.days.iloc[-1]))] + points
            points.sort(key=lambda t: t[2])
            for (e0, v0, d0), (e1, v1, d1) in zip(points[:-1], points[1:]):
                if 70 <= d1 - d0 <= 110 and e1 not in out:
                    out[e1] = v1 - v0
        # no nine-month figure: Q4 = fiscal year minus the three quarters inside it
        for row in df[df.days.between(350, 380)].itertuples():
            if row.end in out:
                continue
            inside = [v for e, v in out.items() if row.start < pd.Timestamp(e) < row.end]
            if len(inside) == 3:
                out[row.end] = float(row.val) - sum(inside)
    s = pd.Series(out, dtype=float).sort_index()
    s.index = pd.to_datetime(s.index)
    return s


def _item_facts(cf: dict, unit: str, tags: list[str]) -> pd.DataFrame:
    """Facts of every tag for one item; for the same period the higher-priority tag wins, so year-to-date
    differences can bridge a tag change mid-year (e.g. a capex tag that changed in the second quarter)."""
    frames = []
    for pri, tag in enumerate(tags):
        f = _facts(cf, tag, unit)
        if not f.empty:
            frames.append(f.assign(priority=pri))
    if not frames:
        return pd.DataFrame()
    allf = pd.concat(frames, ignore_index=True)
    allf = allf.sort_values(["priority", "filed"], ascending=[True, False])
    return allf.drop_duplicates(["start", "end"], keep="first")


def quarterly_history(cf: dict) -> pd.DataFrame:
    cols = {}
    for item, (unit, groups, kind) in CONCEPTS.items():
        merged = pd.Series(dtype=float)
        for grp in groups:
            q = _quarterize(_item_facts(cf, unit, grp.split("|")), kind)
            if not q.empty:
                merged = q if merged.empty else merged.combine_first(q)
        cols[item] = merged
    h = pd.DataFrame(cols).sort_index()
    h.index.name = "period_end"
    # merge quarter ends that differ by a few days (52/53-week fiscal calendars report slightly different dates)
    h = h.reset_index()
    h["key"] = h.period_end.dt.to_period("M")
    h = h.groupby("key").agg("last").reset_index(drop=True)
    h = h.set_index("period_end").sort_index()
    if "gross_profit" in h and "cost_of_revenue" in h:
        h["gross_profit"] = h.gross_profit.combine_first(h.revenue - h.cost_of_revenue)
    h["gross_margin"] = h.gross_profit / h.revenue
    # some filers stop tagging operating income (Coherent from fiscal 2026): fall back to gross profit - R&D - SG&A,
    # which leaves out restructuring and other operating items (flagged per row)
    fallback = h.operating_income.isna() & h.gross_profit.notna() & h.sga.notna()
    h["operating_income_fallback"] = np.where(fallback, "gp_minus_rnd_sga", "")
    h.loc[fallback, "operating_income"] = h.gross_profit - h.rnd.fillna(0.0) - h.sga
    # filers without an operating subtotal or SG&A line (lessors such as FTAI): EBIT = pre-tax income + interest
    fb2 = h.operating_income.isna() & h.pretax.notna() & h.interest_expense.notna()
    h.loc[fb2, "operating_income"] = h.pretax + h.interest_expense
    h.loc[fb2, "operating_income_fallback"] = "pretax_plus_interest"
    h["opex"] = h.gross_profit - h.operating_income
    h["nonop"] = h.pretax - h.operating_income
    h["tax_rate"] = (h.tax / h.pretax).where(h.pretax > 0)
    h["other_cash"] = h.cfo - h.net_income - h.da
    h["ebitda"] = h.operating_income + h.da
    h["fcf"] = h.cfo - h.capex
    for c in ("revenue", "cost_of_revenue", "gross_profit", "operating_income", "pretax", "tax", "net_income", "da",
              "cfo", "capex", "sbc", "opex", "nonop", "other_cash", "ebitda", "fcf", "rnd", "sga", "interest_expense"):
        if c in h:
            h[c] = h[c] / 1e6                                   # millions
    if "shares" in h:
        h["shares"] = h.shares / 1e6
        # Q4 weighted diluted shares are often not reported: carry the previous quarter
        h["shares"] = h.shares.ffill(limit=1)
    # quarterly EPS where only annual is reported: net income / diluted shares
    if "eps_diluted" in h:
        h["eps_diluted"] = h.eps_diluted.combine_first(h.net_income / h.shares)
    h = h[h.revenue.notna()]
    return h.reset_index()


def load_history(cik: int, cache_dir: str | Path, **kw) -> pd.DataFrame:
    return quarterly_history(fetch_companyfacts(cik, cache_dir, **kw))


INSTANTS = {
    "cash": ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
    "short_investments": ["ShortTermInvestments", "MarketableSecuritiesCurrent"],
    "debt_current": ["LongTermDebtCurrent", "DebtCurrent", "ShortTermBorrowings"],
    "debt_noncurrent": ["LongTermDebtNoncurrent", "LongTermDebt"],
    "shares_outstanding": ["EntityCommonStockSharesOutstanding", "CommonStockSharesOutstanding"],
}


def latest_instants(cf: dict) -> dict:
    """Latest balance-sheet values (millions; shares in millions) with their dates - inputs for valuation."""
    out = {}
    for item, tags in INSTANTS.items():
        for tag in tags:
            ns = "dei" if tag.startswith("Entity") else "us-gaap"
            node = cf.get("facts", {}).get(ns, {}).get(tag)
            if not node:
                continue
            unit = "shares" if "Shares" in tag else "USD"
            rows = node.get("units", {}).get(unit)
            if not rows:
                continue
            df = pd.DataFrame(rows)
            df["end"] = pd.to_datetime(df.end)
            last = df.sort_values(["end", "filed"]).iloc[-1]
            out[item] = {"value": float(last.val) / 1e6, "as_of": str(last.end.date()), "tag": tag}
            break
    return out
