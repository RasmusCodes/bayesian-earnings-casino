"""CSV import: bring your own history, expectations (e.g. consensus from your own licensed source) or events.

Schemas (also in docs/DATA.md and as header-only files in templates/csv/):

* **history** - one row per fiscal quarter, amounts in millions, ratios as fractions:
  ``period_end`` (YYYY-MM-DD, required), ``revenue`` (required), ``gross_profit`` or ``gross_margin``,
  ``operating_income``, ``da``, ``pretax``, ``tax``, ``net_income``, ``eps_diluted``, ``shares``, ``cfo``, ``capex``.
* **expectations** - ``ticker, period, measure, value, kind, source``; measure in revenue / gross_margin /
  operating_margin / ebitda / eps_gaap / fcf; kind in consensus / guidance / user.
* **events** - announcement-level research input: ``ticker, pends, anndats`` plus, per measure, ``<m>_actual``,
  ``<m>_meanest``, ``<m>_numest`` (m = eps, sal, grm, ebi) and optionally ``price_origin``, ``car_0_1``.

Validation is strict about what the models need and permissive about extras; every problem is reported at once.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..forecast.scenario import Expectation

__all__ = ["load_history_csv", "load_expectations_csv", "load_events_csv", "HISTORY_COLUMNS", "EXPECTATION_COLUMNS",
           "EVENT_COLUMNS"]

HISTORY_COLUMNS = ["period_end", "revenue", "gross_profit", "gross_margin", "operating_income", "da", "pretax", "tax",
                   "net_income", "eps_diluted", "shares", "cfo", "capex"]
EXPECTATION_COLUMNS = ["ticker", "period", "measure", "value", "kind", "source"]
EVENT_COLUMNS = ["ticker", "pends", "anndats", "eps_actual", "eps_meanest", "eps_numest", "sal_actual", "sal_meanest",
                 "sal_numest", "price_origin", "car_0_1"]
MEASURES = {"revenue", "gross_margin", "operating_margin", "ebitda", "eps_gaap", "fcf", "ebit", "net_income"}


class CSVSchemaError(ValueError):
    pass


def _require(df: pd.DataFrame, cols: list[str], what: str) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise CSVSchemaError(f"{what}: missing required columns {missing}")


def load_history_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    _require(df, ["period_end", "revenue"], "history")
    problems = []
    df["period_end"] = pd.to_datetime(df.period_end, errors="coerce")
    if df.period_end.isna().any():
        problems.append("unparseable period_end values")
    for c in df.columns:
        if c != "period_end" and c in HISTORY_COLUMNS:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if (df.revenue <= 0).any():
        problems.append("revenue must be positive")
    if df.period_end.duplicated().any():
        problems.append("duplicate period_end")
    if problems:
        raise CSVSchemaError("history: " + "; ".join(problems))
    df = df.sort_values("period_end").reset_index(drop=True)
    if "gross_margin" not in df and "gross_profit" in df:
        df["gross_margin"] = df.gross_profit / df.revenue
    if "gross_profit" not in df and "gross_margin" in df:
        df["gross_profit"] = df.gross_margin * df.revenue
    if "operating_income" in df and "gross_profit" in df:
        df["opex"] = df.gross_profit - df.operating_income
    if "pretax" in df and "operating_income" in df:
        df["nonop"] = df.pretax - df.operating_income
    if "tax" in df and "pretax" in df:
        df["tax_rate"] = (df.tax / df.pretax).where(df.pretax > 0)
    if {"cfo", "net_income", "da"} <= set(df.columns):
        df["other_cash"] = df.cfo - df.net_income - df.da
    return df


def load_expectations_csv(path: str | Path, ticker: str | None = None) -> list[Expectation]:
    df = pd.read_csv(path)
    _require(df, ["ticker", "measure", "value"], "expectations")
    bad = sorted(set(df.measure) - MEASURES)
    if bad:
        raise CSVSchemaError(f"expectations: unknown measures {bad}; use {sorted(MEASURES)}")
    if ticker:
        df = df[df.ticker.str.upper() == ticker.upper()]
    out = []
    for r in df.itertuples():
        out.append(Expectation(measure=r.measure, value=float(r.value), kind=str(getattr(r, "kind", "user") or "user"),
                               period=str(getattr(r, "period", "") or ""), source=str(getattr(r, "source", "") or "")))
    return out


def load_events_csv(path: str | Path) -> pd.DataFrame:
    """Announcement-level input for the research models; derives beat flags and surprises like the WRDS panel."""
    df = pd.read_csv(path)
    _require(df, ["ticker", "pends", "anndats", "eps_actual", "eps_meanest"], "events")
    for c in ("pends", "anndats"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    if df[["pends", "anndats"]].isna().any().any():
        raise CSVSchemaError("events: unparseable dates")
    df["origin"] = df.anndats - pd.Timedelta(days=3)
    df["sp500"] = df.get("sp500", True)
    df["split_flag"] = df.get("split_flag", 0.0)
    if "eps_numest" not in df:
        df["eps_numest"] = 2.0
    df["eps_beat"] = (df.eps_actual > df.eps_meanest).astype(float)
    if {"sal_actual", "sal_meanest"} <= set(df.columns):
        df["rev_beat"] = (df.sal_actual > df.sal_meanest).astype(float)
        df["rev_surp_pct"] = df.sal_actual / df.sal_meanest - 1
        if "sal_numest" not in df:
            df["sal_numest"] = 2.0
    if "price_origin" in df:
        df["eps_surp_price"] = (df.eps_actual - df.eps_meanest) / df.price_origin
    return df.sort_values(["anndats", "ticker"]).reset_index(drop=True)
