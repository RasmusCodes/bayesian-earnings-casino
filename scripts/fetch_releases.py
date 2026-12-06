"""Find and download the 8-K item 2.02 press release behind each S&P 500 announcement (public EDGAR data).

    python scripts/fetch_releases.py index      # EDGAR filing index of every company in the sample (~1,500 requests)
    python scripts/fetch_releases.py match      # pair announcements with item 2.02 filings; match rates by year
    python scripts/fetch_releases.py fetch      # download the matched filings' exhibits as text (resumable)
    python scripts/fetch_releases.py report     # coverage by year: matched, fetched, press-release text found
    python scripts/fetch_releases.py all

Sample (pre-registration addendum 4): section E's reaction sample - S&P 500 members at the announcement with
CAR[0,+1] in CRSP and an EPS consensus of at least two estimates - announced from 2004-08-23 (the first day of item
2.02) to 2025-12-31. Companies are identified by their Compustat CIK. Matching rule and text extraction:
``bec.data.releases``.

Outputs: release texts in ``data/raw/releases/<cik>/<accession>.json.gz`` (git-ignored; the format
``bec.reaction.tone.read_release_cache`` reads; ``BEC_RELEASES_DIR`` overrides the folder), the EDGAR submissions
files in ``data/raw/edgar_submissions/``, the item 2.02 filing list and the matches in ``data/processed/`` (git-ignored:
the matches carry I/B/E/S announcement dates) and counts by year in ``results/reaction/release_match.json``.

SEC asks automated clients to identify themselves: set ``BEC_SEC_USER_AGENT`` for the run (never written to disk);
otherwise a generic client string is sent. Requests are throttled to 5 per second (SEC allows 10).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bec.data import releases as R  # noqa: E402
from bec.export.writer import write_json  # noqa: E402

EVENTS = ROOT / "data" / "processed" / "events.parquet"
COMP = ROOT / "data" / "raw" / "wrds" / "comp_company.parquet"
SUBS = ROOT / "data" / "raw" / "edgar_submissions"
REL = Path(os.environ.get("BEC_RELEASES_DIR") or ROOT / "data" / "raw" / "releases")
FILINGS = ROOT / "data" / "processed" / "item202_filings.parquet"
MATCHES = ROOT / "data" / "processed" / "release_matches.parquet"
OUT = ROOT / "results" / "reaction" / "release_match.json"
END = "2025-12-31"
WINDOW = (-3, 6)                  # calendar days, acceptance date (New York) minus announcement date: a Friday
#                                   after-hours release dated Monday by I/B/E/S (-3) to the four-business-day deadline (+6)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sample() -> pd.DataFrame:
    """Section E's reaction sample from the first day of item 2.02, with the company's Compustat CIK."""
    ev = pd.read_parquet(EVENTS)
    d = ev[ev.sp500 & ev.car_0_1.notna() & ev.eps_meanest.notna() & (ev.eps_numest >= 2)]
    d = d[(d.anndats >= R.ITEM_202_START) & (d.anndats <= END)]
    comp = pd.read_parquet(COMP)[["gvkey", "cik"]].dropna()
    comp["cik"] = pd.to_numeric(comp.cik, errors="coerce")
    comp = comp.dropna().drop_duplicates("gvkey")
    d = d[["ticker", "pends", "anndats", "gvkey"]].merge(comp, on="gvkey", how="left")
    d["cik"] = d.cik.astype("Int64")
    return d.sort_values(["anndats", "ticker"]).reset_index(drop=True)


def step_index(workers: int = 4) -> pd.DataFrame:
    s = sample()
    ciks = sorted(int(c) for c in s.cik.dropna().unique())
    log(f"index: {len(s):,} announcements, {len(ciks):,} CIKs")
    client = R.EdgarClient(rate_per_sec=5.0)
    frames = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, df in enumerate(ex.map(lambda c: R.filing_index(client, c, SUBS), ciks), 1):
            frames.append(df)
            if i % 100 == 0:
                log(f"index: {i}/{len(ciks)} CIKs, {client.n_requests} requests")
    allf = pd.concat(frames, ignore_index=True)
    f = R.item202(allf)
    f = f[["cik", "accn", "form", "filing_date", "acceptance_utc", "items", "primary_doc"]].reset_index(drop=True)
    FILINGS.parent.mkdir(parents=True, exist_ok=True)
    f.to_parquet(FILINGS, index=False)
    log(f"index: {len(allf):,} filings, {len(f):,} 8-K item 2.02 filings from {f.cik.nunique()} CIKs; "
        f"{client.n_requests} requests")
    return f


def by_year(s: pd.DataFrame, cols: dict[str, pd.Series]) -> list[dict]:
    yr = s.anndats.dt.year
    out = []
    for y in sorted(yr.unique()):
        m = (yr == y).to_numpy()
        row = {"year": int(y), "announcements": int(m.sum())}
        for k, v in cols.items():
            row[k] = int(np.asarray(v)[m].sum())
        row["match_rate"] = row.get("matched", 0) / row["announcements"]
        out.append(row)
    return out


def step_match(window=WINDOW, write: bool = True) -> pd.DataFrame:
    s = sample()
    f = pd.read_parquet(FILINGS)
    m = R.match_releases(s, f, window=window)
    key = s.set_index(["ticker", "pends"]).index
    matched = key.isin(m.set_index(["ticker", "pends"]).index)
    gaps = m.gap.value_counts().sort_index()
    payload = {"window_days": list(window), "announcements": int(len(s)), "with_cik": int(s.cik.notna().sum()),
               "matched": int(matched.sum()), "match_rate": float(matched.mean()),
               "gap_days": {str(int(k)): int(v) for k, v in gaps.items()},
               "by_year": by_year(s, {"with_cik": s.cik.notna(), "matched": matched})}
    if write:
        MATCHES.parent.mkdir(parents=True, exist_ok=True)
        m.to_parquet(MATCHES, index=False)        # items come with the match (a joint filing is listed once per CIK)
        write_json(OUT, "release_match", payload, experiment_id="EXP-K-releases",
                   config={"window_days": list(window), "first_day": str(R.ITEM_202_START.date()), "last_day": END,
                           "forms": ["8-K"], "item": "2.02", "cik_source": "Compustat comp.company"},
                   provenance=["ibes", "crsp", "compustat", "sec_8k"], result_kind="in_sample")
    log(f"match: window {window}: {matched.sum():,} of {len(s):,} announcements ({matched.mean():.1%}); "
        f"gaps {payload['gap_days']}")
    return m


def step_fetch(workers: int = 4) -> dict:
    m = pd.read_parquet(MATCHES)
    todo = m[["cik", "accn", "acceptance_utc", "ticker", "items"]].drop_duplicates("accn")
    client = R.EdgarClient(rate_per_sec=5.0)
    return R.fetch_all(client, todo, REL, workers=workers, log=log)


def step_report() -> dict:
    """Coverage by year after the download: fetched, press release found, at least 100 words after cleaning.

    The pre-run data check of addendum 4: word counts only (no dictionary is loaded, no tone is computed)."""
    import gzip
    import json

    from bec.reaction.tone import WORD, clean_release_text, pick_release_text
    s = sample()
    m = pd.read_parquet(MATCHES)
    if m.duplicated(["ticker", "pends"]).any() or m.accn.duplicated().any():
        raise SystemExit("report: duplicate rows in the matches; rerun the match step")
    fetched, has_text, long_enough, types = {}, {}, {}, {}
    for r in m.itertuples():
        p = R.release_path(REL, r.cik, r.accn)
        if not p.exists():
            continue
        d = json.loads(gzip.decompress(p.read_bytes()))
        fetched[r.accn] = True
        text = pick_release_text(d.get("docs") or [], fallback_first=True)
        has_text[r.accn] = text is not None
        long_enough[r.accn] = text is not None and len(WORD.findall(clean_release_text(text))) >= 100
        for doc in d.get("docs") or []:
            types[doc["type"]] = types.get(doc["type"], 0) + 1
    mm = s.merge(m[["ticker", "pends", "accn"]], on=["ticker", "pends"], how="left")
    got = mm.accn.map(fetched).fillna(False).astype(bool)
    txt = mm.accn.map(has_text).fillna(False).astype(bool)
    w100 = mm.accn.map(long_enough).fillna(False).astype(bool)
    doc = json.loads(OUT.read_text(encoding="utf-8"))
    payload = doc["payload"]
    payload["fetched"] = int(got.sum())
    payload["with_release_text"] = int(txt.sum())
    payload["with_100_words"] = int(w100.sum())
    payload["exhibit_types"] = dict(sorted(types.items(), key=lambda kv: -kv[1])[:15])
    payload["by_year"] = by_year(mm, {"with_cik": mm.cik.notna(), "matched": mm.accn.notna(), "fetched": got,
                                      "with_release_text": txt, "with_100_words": w100})
    status = R.read_status(REL)
    payload["fetch_status"] = {k: sum(1 for v in status.values() if v.split(":")[0] == k) for k in ("ok", "404", "error")}
    write_json(OUT, "release_match", payload, experiment_id="EXP-K-releases", config=doc["config"],
               provenance=["ibes", "crsp", "compustat", "sec_8k"], result_kind="in_sample")
    log(f"report: matched {mm.accn.notna().sum():,}, fetched {got.sum():,}, with release text {txt.sum():,}, "
        f"100+ words {w100.sum():,} of {len(mm):,} announcements")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["index", "match", "fetch", "report", "all"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--window", type=int, nargs=2, default=list(WINDOW), help="match window in calendar days")
    ap.add_argument("--dry", action="store_true", help="match: print counts only, write nothing")
    a = ap.parse_args()
    if a.step in ("index", "all"):
        step_index(a.workers)
    if a.step in ("match", "all"):
        step_match(tuple(a.window), write=not a.dry)
    if a.step in ("fetch", "all"):
        step_fetch(a.workers)
    if a.step in ("report", "all"):
        step_report()


if __name__ == "__main__":
    main()
