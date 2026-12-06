"""Tone measures on hand-made text with a tiny dictionary (known counts)."""
import gzip
import json

import numpy as np
import pytest

import pandas as pd

from bec.reaction.tone import (LMDictionary, abnormal_tone, clean_release_text, pick_release_text, read_release_cache,
                               release_tones, tone)

LM = LMDictionary(frozenset({"STRONG", "RECORD", "IMPROVED"}), frozenset({"LOSS", "DECLINE", "WEAK"}),
                  frozenset({"MAY", "UNCERTAIN"}))

RELEASE = """Acme reports record revenue

Revenue improved strongly this quarter. Demand was strong but margins may decline.

Contacts: Jane Doe | jane@acme.com | (555) 123-4567

Net loss | 10 | 12
Gross profit | 40 | 38

Forward-looking statements: results may differ; risks include weak demand, loss of customers and uncertain markets.
"""


def test_cleaning_drops_tables_contacts_and_safe_harbor():
    c = clean_release_text(RELEASE)
    assert "Net loss" not in c and "jane@acme.com" not in c and "Forward-looking" not in c
    assert "Demand was strong" in c


def test_tone_counts_known_text():
    t = tone(RELEASE, LM)
    # words kept: "Acme reports record revenue" (4) + "Revenue improved strongly this quarter" (5)
    # + "Demand was strong but margins may decline" (7) = 16; positive RECORD, IMPROVED, STRONG; negative DECLINE
    assert t["n_words"] == 16
    assert (t["pos"], t["neg"], t["unc"]) == (3, 1, 1)
    assert t["net_tone"] == pytest.approx(100 * 2 / 16)
    raw = tone(RELEASE, LM, clean=False)
    assert raw["neg"] > t["neg"]                     # boilerplate and tables would have added negativity
    assert np.isnan(tone("", LM)["net_tone"])


def test_release_cache_reader(tmp_path):
    d = {"accn": "1-26-1", "cik": 42, "ticker": "ACME", "acceptance_utc": "2026-05-01 20:05:00+00:00", "items": "2.02,9.01",
         "docs": [{"type": "EX-99.2", "text": "slides"}, {"type": "EX-99.1", "description": "press release", "text": RELEASE}]}
    (tmp_path / "0000000042").mkdir()
    (tmp_path / "0000000042" / "1-26-1.json.gz").write_bytes(gzip.compress(json.dumps(d).encode()))
    df = read_release_cache(tmp_path)
    assert len(df) == 1 and df.cik.iloc[0] == 42 and df.text.iloc[0].startswith("Acme")
    assert pick_release_text([{"type": "EX-99", "text": "x"}]) == "x"


def test_release_tones_streams_the_cache(tmp_path):
    def put(accn, items, docs):
        rec = {"accn": accn, "cik": 42, "ticker": "ACME", "acceptance_utc": "2026-05-01 20:05:00+00:00", "items": items,
               "docs": docs}
        (tmp_path / "0000000042").mkdir(exist_ok=True)
        (tmp_path / "0000000042" / f"{accn}.json.gz").write_bytes(gzip.compress(json.dumps(rec).encode()))
    put("1-26-1", "2.02,9.01", [{"type": "EX-99.1", "text": RELEASE}])
    put("1-26-2", "7.01", [{"type": "EX-99.1", "text": RELEASE}])                 # not item 2.02: skipped
    put("1-26-3", "2.02", [{"type": "EX-99.A", "description": "", "text": RELEASE}])
    t = release_tones(tmp_path, LM, raw=True)
    assert t.accn.tolist() == ["1-26-1"]                                           # EX-99.A needs the fallback
    assert t.net_tone.iloc[0] == pytest.approx(tone(RELEASE, LM)["net_tone"])
    assert t.raw_neg.iloc[0] == tone(RELEASE, LM, clean=False)["neg"]
    both = release_tones(tmp_path, LM, fallback_first=True)
    assert sorted(both.accn) == ["1-26-1", "1-26-3"] and "raw_net_tone" not in both
    assert release_tones(tmp_path, LM, fallback_first=True, accns={"1-26-3"}).accn.tolist() == ["1-26-3"]


def test_abnormal_tone_uses_earlier_releases_only():
    t = pd.Timestamp("2020-01-01", tz="UTC")
    rel = pd.DataFrame({"cik": [1] * 6 + [2] * 2,
                        "acceptance_utc": [t + pd.Timedelta(days=90 * k) for k in (5, 0, 1, 2, 3, 4)] + [t, t + pd.Timedelta(days=90)],
                        "net_tone": [10.0, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 8.0]}, index=list("abcdefgh"))
    a = abnormal_tone(rel)
    assert a.index.tolist() == list("abcdefgh")                                    # aligned to the input order
    assert a[["b", "c", "d", "e", "g", "h"]].isna().all()                           # fewer than four earlier releases
    assert a["f"] == pytest.approx(5.0 - 2.5)                                      # 5th release minus mean of first four
    assert a["a"] == pytest.approx(10.0 - 3.0)                                     # 6th: mean of the five before it
