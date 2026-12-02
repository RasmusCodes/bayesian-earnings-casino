"""Compustat quarterly (WRDS) -> per-company histories in the driver-model format.

Used only to estimate *population priors* for the driver regressions (cross-sectional medians and covariances of
coefficients across ~1,000 S&P 500 companies). Only those aggregate numbers are published.

Basis note: Compustat's cost of goods sold excludes depreciation (it is reported separately), so gross margins here
are higher than GAAP gross margins in SEC filings and "opex" includes D&A. The priors are on dimensionless
dynamics (persistence, operating leverage), which this basis difference barely touches.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["fundq_histories"]


def _ytd_to_quarter(df: pd.DataFrame, col: str) -> pd.Series:
    g = df.groupby(["gvkey", "fyearq"], sort=False)[col]
    prev = g.shift(1)
    q = df[col] - prev
    first = df.fqtr == 1
    return q.where(~first, df[col])


def fundq_histories(raw_dir: str | Path, min_quarters: int = 16) -> dict[str, pd.DataFrame]:
    f = pd.read_parquet(Path(raw_dir) / "comp_fundq.parquet")
    f = f[f.curcdq.fillna("USD") == "USD"].sort_values(["gvkey", "datadate", "rdq"])
    f = f.drop_duplicates(["gvkey", "datadate"], keep="last")
    f = f.sort_values(["gvkey", "fyearq", "fqtr"])
    f["cfo"] = _ytd_to_quarter(f, "oancfy")
    f["capex"] = _ytd_to_quarter(f, "capxy")
    h = pd.DataFrame({
        "gvkey": f.gvkey, "period_end": f.datadate, "report_date": f.rdq,
        "revenue": f.saleq, "gross_profit": f.saleq - f.cogsq, "operating_income": f.oiadpq, "da": f.dpq,
        "pretax": f.piq, "tax": f.txtq, "net_income": f.niq, "shares": f.cshfdq, "eps_diluted": f.epsfxq,
        "cfo": f.cfo, "capex": f.capex,
    })
    h["gross_margin"] = h.gross_profit / h.revenue
    h["opex"] = h.gross_profit - h.operating_income
    h["nonop"] = h.pretax - h.operating_income
    h["tax_rate"] = (h.tax / h.pretax).where(h.pretax > 0)
    h["other_cash"] = h.cfo - h.net_income - h.da
    out = {}
    for gk, g in h.groupby("gvkey", sort=False):
        g = g.sort_values("period_end").reset_index(drop=True)
        if g.revenue.notna().sum() >= min_quarters and (g.revenue > 0).sum() >= min_quarters:
            out[gk] = g
    return out
