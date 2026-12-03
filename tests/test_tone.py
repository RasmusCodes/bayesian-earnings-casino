"""Tone measures on hand-made text with a tiny dictionary (known counts)."""
import gzip
import json

import numpy as np
import pytest

from bec.reaction.tone import LMDictionary, clean_release_text, pick_release_text, read_release_cache, tone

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
