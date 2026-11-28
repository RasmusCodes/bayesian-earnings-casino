r"""From drivers to a quarter's financial statements.

The identities (all quarterly, reported currency, millions unless noted):

.. math::
    \text{Gross profit} &= \text{Revenue} \times \text{GM} \\
    \text{EBIT} &= \text{Gross profit} - \text{Opex} \\
    \text{EBITDA} &= \text{EBIT} + \text{D\&A} \\
    \text{Pre-tax income} &= \text{EBIT} + \text{Non-operating (net interest and other)} \\
    \text{Net income} &= \text{Pre-tax} \times (1 - \text{tax rate}) \\
    \text{EPS (GAAP)} &= \text{Net income} / \text{diluted shares} \\
    \text{EPS (adjusted)} &= \text{EPS (GAAP)} + \text{per-share adjustments} \\
    \text{FCF} &= \text{Net income} + \text{D\&A} + \text{other operating cash items} - \text{Capex}

Conventions: GM is the reported (GAAP) gross margin, so cost of revenue includes the depreciation allocated to
production; Opex is everything between gross profit and operating income; D&A is the cash-flow-statement figure.
Tax is applied to positive pre-tax income only (a loss quarter books no tax benefit by default), a common
simplification that matters for loss-making companies and is stated in the scenario output.

The functions are vectorised: pass arrays of simulated drivers and get arrays of outcomes, one per scenario.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["DRIVERS", "OUTCOMES", "income_statement"]

#: driver name -> meaning (units)
DRIVERS = {
    "revenue": "revenue (millions)",
    "gross_margin": "gross profit / revenue (fraction)",
    "opex": "operating expenses between gross profit and EBIT (millions)",
    "da": "depreciation and amortisation (millions)",
    "nonop": "net interest and other non-operating income, negative = expense (millions)",
    "tax_rate": "effective tax rate on positive pre-tax income (fraction)",
    "shares": "diluted weighted shares (millions)",
    "eps_adjustment": "adjusted minus GAAP EPS (per share): stock comp, amortisation, one-offs",
    "other_cash": "other operating cash flow items incl. working capital (millions)",
    "capex": "capital expenditure (millions, positive number)",
}

OUTCOMES = ["revenue", "gross_margin", "gross_profit", "opex", "ebit", "ebitda", "ebitda_margin", "pretax",
            "net_income", "eps_gaap", "eps", "fcf", "operating_margin"]


@dataclass(frozen=True)
class TaxPolicy:
    tax_losses: bool = False      # True: negative pre-tax income gets a tax credit at the same rate


def income_statement(d: dict[str, np.ndarray], tax: TaxPolicy = TaxPolicy()) -> dict[str, np.ndarray]:
    """Map driver draws (dict of equal-length arrays or scalars) to outcome arrays."""
    rev = np.asarray(d["revenue"], dtype=float)
    gm = np.asarray(d["gross_margin"], dtype=float)
    gp = rev * gm
    opex = np.asarray(d.get("opex", 0.0), dtype=float)
    da = np.asarray(d.get("da", 0.0), dtype=float)
    ebit = gp - opex
    ebitda = ebit + da
    pretax = ebit + np.asarray(d.get("nonop", 0.0), dtype=float)
    rate = np.clip(np.asarray(d.get("tax_rate", 0.21), dtype=float), -0.5, 0.9)
    taxes = rate * pretax if tax.tax_losses else rate * np.maximum(pretax, 0.0)
    ni = pretax - taxes
    shares = np.asarray(d.get("shares", 1.0), dtype=float)
    eps_gaap = ni / shares
    eps = eps_gaap + np.asarray(d.get("eps_adjustment", 0.0), dtype=float)
    fcf = ni + da + np.asarray(d.get("other_cash", 0.0), dtype=float) - np.asarray(d.get("capex", 0.0), dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        ebitda_margin = np.where(rev != 0, ebitda / rev, np.nan)
        op_margin = np.where(rev != 0, ebit / rev, np.nan)
    shape = np.broadcast(rev, gm, opex, da, shares).shape
    out = {"revenue": rev, "gross_margin": gm, "gross_profit": gp, "opex": opex, "ebit": ebit, "ebitda": ebitda,
           "ebitda_margin": ebitda_margin, "pretax": pretax, "net_income": ni, "eps_gaap": eps_gaap, "eps": eps,
           "fcf": fcf, "operating_margin": op_margin}
    return {k: np.broadcast_to(v, shape).astype(float) for k, v in out.items()}
