"""EDGAR release matching and text extraction on hand-made filings (no network)."""
import gzip
import json

import pandas as pd
import pytest

from bec.data import releases as R
from bec.reaction.tone import clean_release_text, pick_release_text, read_release_cache

HTML = """<HTML><HEAD><TITLE>ex99</TITLE><STYLE>p {color: red}</STYLE></HEAD><BODY>
<P ALIGN=center><B>Acme Reports Record Rev</B><B>enue</B></P>
<p>Revenue improved
strongly&nbsp;this quarter.<br>Demand was strong&#8217;s best.</p>
<script>var x = "loss loss loss";</script>
<TABLE>
<TR><TD>Net loss<TD>$<TD>(10<TD>)<TD>$<TD>(12<TD>)
<TR><TD>Gross profit</TD><TD>40</TD><TD>38</TD></TR>
<tr><td>&nbsp;</td><td>&nbsp;</td></tr>
</TABLE>
<table><tr><td><p>Outlook paragraph one.</p><p>Outlook paragraph two.</p></td><td>&nbsp;</td></tr></table>
<div>Forward-looking statements: results may differ; risks include weak demand.</div>
</BODY></HTML>"""

PLAIN = """                         ACME CORPORATION REPORTS RESULTS

     Revenue improved this quarter.  Demand was strong.

<TABLE>
<CAPTION>
                                   Three Months Ended
                                   2005        2004
<S>                              <C>         <C>
Net sales                        $ 1,234     $ 1,100
Net loss                           (12)        (10)
</TABLE>

Forward-looking statements: actual results may differ.
"""


def submission(*docs):
    parts = ["<SEC-DOCUMENT>0000000042-05-000001.txt"]
    for typ, desc, body in docs:
        parts.append(f"<DOCUMENT>\n<TYPE>{typ}\n<SEQUENCE>1\n<FILENAME>f.htm\n<DESCRIPTION>{desc}\n<TEXT>\n{body}\n</TEXT>\n</DOCUMENT>")
    return "\n".join(parts) + "\n</SEC-DOCUMENT>"


def test_html_tables_rows_and_paragraphs():
    t = R.html_to_text(HTML)
    assert "Acme Reports Record Revenue" in t                     # inline tags do not split words
    assert "Revenue improved strongly this quarter." in t           # a source line break is a space
    assert "Demand was strong's best." in t                         # <br>, entities, curly quote
    assert "var x" not in t and "color" not in t and "ex99" not in t
    assert "Net loss | (10 | (12" in t                              # unclosed cells; $ and ) cells dropped
    assert "Gross profit | 40 | 38" in t
    assert "Outlook paragraph one.\n\nOutlook paragraph two." in t  # one-cell layout box keeps paragraphs
    c = clean_release_text(t)
    assert "Net loss" not in c and "Gross profit" not in c and "Forward-looking" not in c
    assert "Outlook paragraph two." in c and "Demand was strong" in c


def test_plain_text_tables_become_rows():
    t = R.plain_to_text(PLAIN)
    assert "Net sales | $ 1,234 | $ 1,100" in t and "Net loss | (12) | (10)" in t
    assert "<S>" not in t and "<TABLE>" not in t
    assert "Revenue improved this quarter. Demand was strong." in t   # prose stays prose
    c = clean_release_text(t)
    assert "Net sales" not in c and "Forward-looking" not in c and "Demand was strong" in c


def test_exhibit_text_dispatch():
    assert R.exhibit_text("begin 644 logo.jpg\nM_]C_X``0") == ""
    assert R.exhibit_text("<html><body><p>Hi there</p></body></html>") == "Hi there"
    assert R.exhibit_text("Plain words only\n\nNext para") == "Plain words only\n\nNext para"
    # a document whose <head> never closes still yields its body
    assert "Body text" in R.html_to_text("<html><head><title>t</title><body><p>Body text</p></body></html>")


def test_split_exhibits_and_pick():
    sub = submission(("8-K", "current report", "<html><p>cover</p></html>"),
                     ("EX-99.1", "PRESS RELEASE", HTML), ("EX-99.2", "slides", PLAIN), ("GRAPHIC", "logo", "begin 644 x"))
    docs = R.split_exhibits(sub)
    assert [d["type"] for d in docs] == ["EX-99.1", "EX-99.2"]
    assert docs[0]["description"] == "PRESS RELEASE" and "Acme Reports" in docs[0]["text"]
    assert pick_release_text(docs).startswith("Acme")
    odd = [{"type": "EX-99.A", "description": "", "text": "release body"}]
    assert pick_release_text(odd) is None
    assert pick_release_text(odd, fallback_first=True) == "release body"


def test_item202_filter():
    f = pd.DataFrame({"form": ["8-K", "8-K", "8-K/A", "8-K", "10-Q", "8-K"],
                      "items": ["2.02,9.01", "7.01,9.01", "2.02", "12", "", "1.01, 2.02"]})
    assert R.item202(f).index.tolist() == [0, 5]


def ts(s):
    return pd.Timestamp(s, tz="UTC")


def test_match_closest_window_ties_and_one_to_one():
    ev = pd.DataFrame({"ticker": ["A", "A", "B", "C", "D", "E"],
                       "pends": pd.to_datetime(["2020-03-31", "2020-06-30", "2020-03-31", "2020-03-31", "2020-03-31", "2020-03-31"]),
                       "anndats": pd.to_datetime(["2020-04-20", "2020-04-22", "2020-04-20", "2020-04-20", "2020-04-20", "2020-04-20"]),
                       "cik": [1, 1, 2, 3, 4, 5]})
    fl = pd.DataFrame({"cik": [1, 2, 2, 3, 4, 5, 5],
                       "accn": ["a1", "b1", "b2", "c1", "d1", "e1", "e2"],
                       # a1: 2020-04-20 16:05 New York (20:05Z) -> serves A's first quarter (gap 0) rather than the
                       # second announcement (gap -2); B: -1 and +1 tie -> the earlier; C: accepted 02:30Z on
                       # 04-25 = 22:30 on 04-24 New York, gap +4, outside (-1, 3); D: gap +3, inside;
                       # E: same day twice -> the earlier acceptance
                       "acceptance_utc": [ts("2020-04-20 20:05"), ts("2020-04-19 21:00"), ts("2020-04-21 21:00"),
                                          ts("2020-04-25 02:30"), ts("2020-04-23 12:00"), ts("2020-04-20 21:00"),
                                          ts("2020-04-20 11:00")]})
    m = R.match_releases(ev, fl, window=(-1, 3)).set_index("ticker")
    assert m.loc["A", "accn"] == "a1" and m.loc["A", "gap"] == 0 and len(m.loc[["A"]]) == 1
    assert m.loc["B", "accn"] == "b1" and m.loc["B", "gap"] == -1
    assert "C" not in m.index
    assert m.loc["D", "gap"] == 3
    assert m.loc["E", "accn"] == "e2"
    wide = R.match_releases(ev, fl, window=(-3, 5)).set_index("ticker")
    assert wide.loc["C", "gap"] == 4                                  # 22:30 New York is still 04-24
    assert wide.accn.is_unique                                        # a1 serves one announcement only


def test_match_joint_filing_listed_under_two_ciks():
    # a parent and its subsidiary file one 8-K: EDGAR lists the accession under both CIKs
    ev = pd.DataFrame({"ticker": ["SO", "X"], "pends": pd.to_datetime(["2017-03-31", "2017-03-31"]),
                       "anndats": pd.to_datetime(["2017-05-03", "2017-05-03"]), "cik": [92122, 7]})
    fl = pd.DataFrame({"cik": [92122, 1004155, 7], "accn": ["j1", "j1", "x1"],
                       "acceptance_utc": [ts("2017-05-03 12:21")] * 2 + [ts("2017-05-03 20:00")],
                       "items": ["2.02,9.01", "2.02,9.01", "2.02"]})
    m = R.match_releases(ev, fl)
    assert len(m) == 2 and m.accn.is_unique and not m.duplicated(["ticker", "pends"]).any()
    assert m.set_index("ticker").loc["SO", "items"] == "2.02,9.01"    # the item list travels with the match


class FakeClient:
    def __init__(self, bodies):
        self.bodies = bodies
        self.calls = []
        self.n_requests = 0
        self.n_bytes = 0

    def get(self, url, allow_404=False):
        self.calls.append(url)
        self.n_requests += 1
        acc = url.rsplit("/", 1)[1][:-4]
        body = self.bodies.get(acc)
        if body is None and allow_404:
            return None
        return body.encode("cp1252")


def test_fetch_resumable_and_readable(tmp_path):
    good = submission(("EX-99.1", "press release", "Acme’s quarter was good.\n\nMore words here."))
    client = FakeClient({"0000000042-05-000001": good})
    todo = pd.DataFrame({"cik": [42, 42], "accn": ["0000000042-05-000001", "0000000042-05-000002"],
                         "acceptance_utc": [ts("2005-04-20 20:05"), ts("2005-07-20 20:05")],
                         "ticker": ["ACME", "ACME"], "items": ["2.02,9.01", "2.02"]})
    stats = R.fetch_all(client, todo, tmp_path, workers=2, log=lambda m: None)
    assert stats == {"ok": 1, "404": 1}
    rec = json.loads(gzip.decompress(R.release_path(tmp_path, 42, "0000000042-05-000001").read_bytes()))
    assert rec["sha256"] and rec["bytes"] > 0 and rec["extractor"] == R.EXTRACTOR_VERSION
    df = read_release_cache(tmp_path)
    assert len(df) == 1 and df.cik.iloc[0] == 42 and df.text.iloc[0].startswith("Acme's quarter")   # cp1252 quote
    assert R.read_status(tmp_path)["0000000042-05-000002"] == "404"
    n = len(client.calls)
    assert R.fetch_all(client, todo, tmp_path, workers=2, log=lambda m: None) == {}   # nothing left to fetch
    assert len(client.calls) == n


def test_client_rate_ceiling_and_user_agent(monkeypatch):
    with pytest.raises(ValueError):
        R.EdgarClient(rate_per_sec=10)
    monkeypatch.delenv("BEC_SEC_USER_AGENT", raising=False)
    assert R.EdgarClient().user_agent == R.GENERIC_UA
    monkeypatch.setenv("BEC_SEC_USER_AGENT", "Test Client test@example.org")
    assert R.EdgarClient().user_agent == "Test Client test@example.org"


def test_filing_index_from_cache(tmp_path):
    recent = {"accessionNumber": ["0000000042-20-000003", "0000000042-20-000002"], "form": ["8-K", "10-Q"],
              "filingDate": ["2020-04-21", "2020-04-30"],
              "acceptanceDateTime": ["2020-04-20T20:05:00.000Z", "2020-04-30T12:00:00.000Z"],
              "items": ["2.02,9.01", ""], "primaryDocument": ["a.htm", "b.htm"]}
    js = {"filings": {"recent": recent, "files": [{"name": "CIK0000000042-submissions-001.json"}]}}
    older = {"accessionNumber": ["0000000042-05-000001"], "form": ["8-K"], "filingDate": ["2005-04-21"],
             "acceptanceDateTime": ["2005-04-20T20:05:00.000Z"], "items": ["2.02"], "primaryDocument": ["c.txt"]}
    (tmp_path / "CIK0000000042.json.gz").write_bytes(gzip.compress(json.dumps(js).encode()))
    (tmp_path / "CIK0000000042-submissions-001.json.gz").write_bytes(gzip.compress(json.dumps(older).encode()))
    df = R.filing_index(FakeClient({}), 42, tmp_path)
    assert len(df) == 3 and set(df.cik) == {42}
    assert R.item202(df).accn.tolist() == ["0000000042-20-000003", "0000000042-05-000001"]
    assert df.acceptance_utc.iloc[0] == ts("2020-04-20 20:05")
