r"""Management commentary: Loughran-McDonald tone of earnings press releases.

Words in a financial document are counted against the Loughran & McDonald (2011) sentiment lists, which were built
for 10-Ks because general-purpose lists misread finance ("liability", "tax" and "cost" are not negative there).
For one press release

.. math::
    \text{net tone} = 100 \times \frac{\#\text{positive} - \#\text{negative}}{\#\text{words}},\qquad
    \text{uncertainty} = 100 \times \frac{\#\text{uncertainty}}{\#\text{words}} .

Before counting, three things are removed because they would measure format rather than management's message:

* **table rows** - in the extracted text, financial statements are pipe-separated rows whose labels ("Net loss",
  "Impairment", "Restructuring") would inflate negativity for every company every quarter;
* **safe-harbour paragraphs** - the forward-looking-statement boilerplate is a list of risks and uncertainties;
* **contact blocks** - lines with e-mail addresses or phone numbers.

*Abnormal tone* is a release's tone minus the average of the same company's earlier releases (at least four):
firms have house styles, and the news is in the deviation (Davis, Piger & Sedor 2012 use the same idea).

The Loughran-McDonald master dictionary is free for academic use and is not redistributed here: download
``LoughranMcDonald_MasterDictionary`` (https://sraf.nd.edu) and point ``BEC_LM_DICTIONARY`` at the CSV, or place it at
``data/raw/lm/LM_MasterDictionary.csv``.
"""
from __future__ import annotations

import gzip
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = ["LMDictionary", "load_lm", "clean_release_text", "tone", "read_release_cache", "pick_release_text",
           "release_tones", "abnormal_tone"]

WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
SAFE_HARBOR = re.compile(r"forward[- ]looking statement|safe harbor|private securities litigation reform act", re.I)
CONTACT = re.compile(r"@[a-z0-9.-]+\.[a-z]{2,}|\(\d{3}\)\s*\d{3}[-.\s]\d{4}|\b\d{3}[-.]\d{3}[-.]\d{4}\b", re.I)


@dataclass(frozen=True)
class LMDictionary:
    positive: frozenset
    negative: frozenset
    uncertainty: frozenset
    version: str = ""


def load_lm(path: str | Path | None = None) -> LMDictionary:
    """Read the master dictionary CSV: a word is in a category when that column is non-zero (the year it was added)."""
    path = Path(path or os.environ.get("BEC_LM_DICTIONARY") or Path(__file__).resolve().parents[3] / "data" / "raw" / "lm" / "LM_MasterDictionary.csv")
    if not path.exists():
        raise FileNotFoundError(f"Loughran-McDonald dictionary not found at {path}; see the module docstring")
    df = pd.read_csv(path, usecols=["Word", "Negative", "Positive", "Uncertainty"], keep_default_na=False)
    df["Word"] = df.Word.astype(str).str.upper()
    sets = {c: frozenset(df.loc[pd.to_numeric(df[c], errors="coerce").fillna(0) != 0, "Word"]) for c in ("Positive", "Negative", "Uncertainty")}
    return LMDictionary(sets["Positive"], sets["Negative"], sets["Uncertainty"], path.name)


def clean_release_text(text: str) -> str:
    keep = []
    for para in re.split(r"\n\s*\n", text):
        if SAFE_HARBOR.search(para):
            continue
        lines = []
        for ln in para.splitlines():
            if ln.count("|") >= 2 or CONTACT.search(ln):
                continue
            lines.append(ln)
        if lines:
            keep.append("\n".join(lines))
    return "\n\n".join(keep)


def tone(text: str, lm: LMDictionary, clean: bool = True) -> dict:
    body = clean_release_text(text) if clean else text
    words = [w.upper() for w in WORD.findall(body)]
    n = len(words)
    pos = sum(w in lm.positive for w in words)
    neg = sum(w in lm.negative for w in words)
    unc = sum(w in lm.uncertainty for w in words)
    if n == 0:
        return {"n_words": 0, "pos": 0, "neg": 0, "unc": 0, "net_tone": np.nan, "uncertainty": np.nan,
                "pos_share": np.nan, "neg_share": np.nan}
    return {"n_words": n, "pos": pos, "neg": neg, "unc": unc, "net_tone": 100.0 * (pos - neg) / n,
            "uncertainty": 100.0 * unc / n, "pos_share": 100.0 * pos / n, "neg_share": 100.0 * neg / n}


def pick_release_text(docs: list[dict], fallback_first: bool = False) -> str | None:
    """The earnings press release among a filing's documents: EX-99.1 first, then any EX-99 described as a release.

    ``fallback_first=True`` (the S&P 500 study, addendum 4) then takes the first EX-99 exhibit with text, which
    catches unusual labels such as EX-99.A or EX-99.(1)."""
    for want in ("EX-99.1", "EX-99.01", "EX-99"):
        for d in docs:
            if str(d.get("type", "")).upper() == want and d.get("text"):
                return d["text"]
    for d in docs:
        if str(d.get("type", "")).upper().startswith("EX-99") and "release" in str(d.get("description", "")).lower() and d.get("text"):
            return d["text"]
    if fallback_first:
        for d in docs:
            if str(d.get("type", "")).upper().startswith("EX-99") and d.get("text"):
                return d["text"]
    return None


def read_release_cache(root: str | Path, fallback_first: bool = False) -> pd.DataFrame:
    """Read a folder of 8-K item 2.02 filings stored as ``<cik>/<accession>.json.gz`` with keys
    accn, cik, ticker, acceptance_utc, items and docs[{type, description, text}] (the earnings-engine cache format,
    which ``bec.data.releases`` also writes)."""
    rows = []
    for f in sorted(Path(root).glob("*/*.json.gz")):
        try:
            d = json.loads(gzip.decompress(f.read_bytes()))
        except Exception:
            continue
        if "2.02" not in str(d.get("items", "")):
            continue
        text = pick_release_text(d.get("docs") or [], fallback_first=fallback_first)
        if not text:
            continue
        rows.append({"cik": int(d["cik"]), "ticker_release": d.get("ticker"), "accn": d.get("accn"),
                     "acceptance_utc": pd.Timestamp(d["acceptance_utc"]), "text": text})
    return pd.DataFrame(rows)


def abnormal_tone(rel: pd.DataFrame, min_history: int = 4, col: str = "net_tone", by: str = "cik",
                  when: str = "acceptance_utc") -> pd.Series:
    """A release's tone minus the mean tone of the same company's earlier releases (missing with fewer than
    ``min_history`` of them), aligned to ``rel``'s index."""
    r = rel.sort_values([by, when], kind="mergesort")
    prior = r.groupby(by)[col].transform(lambda s: s.shift(1).expanding(min_periods=min_history).mean())
    return (r[col] - prior).reindex(rel.index)


def release_tones(root: str | Path, lm: LMDictionary, fallback_first: bool = False, raw: bool = False,
                  accns: set | None = None) -> pd.DataFrame:
    """Tone of every release in a cache, one file at a time (the texts are not kept in memory).

    Same reading as :func:`read_release_cache` followed by :func:`tone`; ``raw=True`` adds the tone of the uncleaned
    text (``raw_*`` columns); ``accns`` limits the pass to those accessions."""
    rows = []
    for f in sorted(Path(root).glob("*/*.json.gz")):
        if accns is not None and f.name[:-8] not in accns:
            continue
        try:
            d = json.loads(gzip.decompress(f.read_bytes()))
        except Exception:
            continue
        if "2.02" not in str(d.get("items", "")):
            continue
        text = pick_release_text(d.get("docs") or [], fallback_first=fallback_first)
        if not text:
            continue
        row = {"cik": int(d["cik"]), "accn": d.get("accn"), "acceptance_utc": pd.Timestamp(d["acceptance_utc"]),
               **tone(text, lm)}
        if raw:
            row.update({f"raw_{k}": v for k, v in tone(text, lm, clean=False).items()})
        rows.append(row)
    return pd.DataFrame(rows)
