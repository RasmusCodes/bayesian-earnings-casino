r"""EDGAR earnings releases: the 8-K item 2.02 filing behind each announcement, its press release kept as text.

Since 23 August 2004 a US company that publishes its quarterly results must furnish the press release to the SEC on
Form 8-K under item 2.02 ("Results of Operations and Financial Condition"), almost always as exhibit 99.1. This
module finds that filing for each announcement in the panel and stores the release text in the cache format that
:func:`bec.reaction.tone.read_release_cache` reads: ``<root>/<cik>/<accession>.json.gz``.

Steps (``scripts/fetch_releases.py`` runs them):

1. **Filing index.** EDGAR's submissions file of each company (``data.sec.gov/submissions/CIK##########.json`` and
   its older pages) lists every filing with its form, 8-K item numbers and acceptance time (UTC).
2. **Match** (:func:`match_releases`). An announcement takes the company's 8-K with item 2.02 whose acceptance date
   in US Eastern time is closest to the I/B/E/S announcement date, within a window of calendar days; ties go to the
   earlier filing, and a filing serves only the announcement closest to it. Amendments (8-K/A) are not used.
3. **Text** (:func:`fetch_release`). One request per matched filing: the full submission file (``<accession>.txt``)
   holds every document with its ``<TYPE>`` tag, so exhibits are found without guessing file names (the approach of
   the earnings-engine project, whose cache format this keeps). Each EX-99 exhibit becomes text:

   * HTML: table rows become one line each, cells joined by ``" | "`` (so ``clean_release_text`` can drop financial
     statements); a row with a single non-empty cell is a layout box and keeps its paragraphs; block elements end a
     paragraph (blank line); source line breaks inside a paragraph are spaces, as in a browser;
   * plain text (common before 2008): lines whose cells are separated by runs of spaces and include a number are
     turned into the same ``" | "`` rows; EDGAR's ASCII table tags (``<TABLE>``, ``<S>``, ``<C>``, ``<PAGE>``) are removed.

   Raw files are not kept (about 0.9 MB each); a record stores the SHA-256 and size of the bytes it came from.

Fetching is polite and resumable: one throttle shared by all worker threads (default 5 requests per second, half of
SEC's fair-access limit), retries with back-off on 429/5xx, a ten-minute pause and then a stop on 403 (SEC's
rate-limit answer), records written atomically, and a status log so that a re-run skips finished filings. SEC asks
automated clients to identify themselves: set ``BEC_SEC_USER_AGENT`` (e.g. ``"Your Name your@email"``); otherwise a
generic client string is sent. Nothing here writes the user agent anywhere.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd

from .sec import GENERIC_UA

__all__ = ["EdgarClient", "EdgarError", "filing_index", "item202", "match_releases", "html_to_text", "plain_to_text",
           "exhibit_text", "split_exhibits", "release_path", "fetch_release", "fetch_all", "read_status",
           "ITEM_202_START", "EXTRACTOR_VERSION"]

SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SUBMISSIONS_PAGE = "https://data.sec.gov/submissions/{name}"
ARCHIVE_TXT = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc_nodash}/{acc}.txt"
#: first day of 8-K item 2.02 (SEC release 33-8400)
ITEM_202_START = pd.Timestamp("2004-08-23")
EXTRACTOR_VERSION = "bec-releases-1"
RETRY = {429, 500, 502, 503, 504}


def _utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}.{threading.get_ident()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


# ============================================================================================== HTTP client
class EdgarError(RuntimeError):
    def __init__(self, status: int, url: str):
        super().__init__(f"HTTP {status} for {url}")
        self.status = status
        self.url = url


class EdgarClient:
    """Throttled EDGAR client that worker threads share (one ``requests`` session per thread).

    ``rate_per_sec`` is a ceiling on request starts across all threads; it may not exceed 8 (SEC allows 10)."""

    def __init__(self, rate_per_sec: float = 5.0, user_agent: str | None = None, timeout: float = 90.0,
                 pause_on_403: float = 660.0):
        if not 0 < rate_per_sec <= 8:
            raise ValueError("rate_per_sec must be in (0, 8]: stay well under SEC's 10 requests per second")
        self.user_agent = user_agent or os.environ.get("BEC_SEC_USER_AGENT") or GENERIC_UA
        self.min_interval = 1.0 / rate_per_sec
        self.timeout = timeout
        self.pause_on_403 = pause_on_403
        self._lock = threading.Lock()
        self._next = 0.0
        self._local = threading.local()
        self.n_requests = 0
        self.n_bytes = 0

    def _session(self):
        s = getattr(self._local, "session", None)
        if s is None:
            import requests
            s = requests.Session()
            s.headers.update({"User-Agent": self.user_agent, "Accept-Encoding": "gzip, deflate"})
            self._local.session = s
        return s

    def _throttle(self) -> None:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next)
            self._next = start + self.min_interval
        if start > now:
            time.sleep(start - now)

    def get(self, url: str, allow_404: bool = False) -> bytes | None:
        import requests
        last: Exception | None = None
        paused = False
        for attempt in range(6):
            self._throttle()
            try:
                r = self._session().get(url, timeout=self.timeout)
            except requests.RequestException as exc:
                last = exc
                time.sleep(5 * (attempt + 1))
                continue
            with self._lock:
                self.n_requests += 1
                self.n_bytes += len(r.content)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404 and allow_404:
                return None
            if r.status_code == 403 and not paused:       # SEC's answer to too many requests: wait it out once
                paused = True
                time.sleep(self.pause_on_403)
                continue
            if r.status_code in RETRY and attempt < 5:
                ra = r.headers.get("Retry-After", "")
                time.sleep(min(int(ra) if ra.isdigit() else 10 * 2 ** attempt, 300))
                continue
            raise EdgarError(r.status_code, url)
        raise EdgarError(-1, f"{url} ({type(last).__name__ if last else 'retries exhausted'})")


# ============================================================================================ filing index
INDEX_COLS = {"accessionNumber": "accn", "form": "form", "filingDate": "filing_date",
              "acceptanceDateTime": "acceptance_raw", "items": "items", "primaryDocument": "primary_doc"}


def _index_frame(blocks: list[dict], cik: int) -> pd.DataFrame:
    frames = []
    for b in blocks:
        n = len(b.get("accessionNumber") or []) if b else 0
        if n:
            frames.append(pd.DataFrame({k: (b.get(k) if len(b.get(k) or []) == n else [None] * n) for k in INDEX_COLS}))
    if not frames:
        return pd.DataFrame(columns=["cik", *INDEX_COLS.values(), "acceptance_utc"])
    df = pd.concat(frames, ignore_index=True).rename(columns=INDEX_COLS)
    df.insert(0, "cik", int(cik))
    # EDGAR's acceptanceDateTime ends in 'Z' and is UTC (an after-close release accepted at 16:05 New York time
    # reads 20:05Z or 21:05Z)
    df["acceptance_utc"] = pd.to_datetime(df.acceptance_raw, utc=True, errors="coerce")
    df["items"] = df["items"].fillna("").astype(str)
    return df.drop_duplicates("accn").reset_index(drop=True)


def filing_index(client: EdgarClient, cik: int, cache_dir: str | Path | None = None) -> pd.DataFrame:
    """Every filing of one CIK (the recent block and the older pages), each JSON cached gzipped in ``cache_dir``."""
    def load(url: str, name: str):
        p = Path(cache_dir) / name if cache_dir is not None else None
        if p is not None and p.exists():
            return json.loads(gzip.decompress(p.read_bytes()))
        body = client.get(url, allow_404=True)
        if body is None:
            return None
        if p is not None:
            _atomic_write(p, gzip.compress(body))
        return json.loads(body)

    js = load(SUBMISSIONS.format(cik=int(cik)), f"CIK{int(cik):010d}.json.gz")
    if js is None:
        return _index_frame([], cik)
    blocks = [js.get("filings", {}).get("recent", {})]
    for f in js.get("filings", {}).get("files", []):
        blocks.append(load(SUBMISSIONS_PAGE.format(name=f["name"]), f["name"] + ".gz"))
    return _index_frame(blocks, cik)


def item202(filings: pd.DataFrame) -> pd.DataFrame:
    """Original 8-K filings (not 8-K/A) that list item 2.02."""
    has = filings["items"].fillna("").astype(str).map(lambda s: "2.02" in [x.strip() for x in s.split(",")])
    return filings[(filings["form"] == "8-K") & has].copy()


def match_releases(events: pd.DataFrame, filings: pd.DataFrame, window: tuple[int, int] = (-3, 6)) -> pd.DataFrame:
    """Pair announcements with item 2.02 filings.

    ``events``: ``ticker, pends, anndats, cik`` (an announcement may appear once per candidate CIK); ``filings``:
    ``cik, accn, acceptance_utc`` (and ``items``, carried through if present). A filing made jointly by several
    registrants is listed once per CIK; each announcement sees only its own company's listing. ``gap`` = acceptance
    date in US Eastern time minus the announcement date, in calendar days; candidates need
    ``window[0] <= gap <= window[1]``. Each announcement takes its smallest ``|gap|`` (ties: the earlier filing); a
    filing chosen by several announcements stays with the closest (ties: the earlier announcement), and the others go
    unmatched. One row per matched announcement, and each filing at most once."""
    cols = ["cik", "accn", "acceptance_utc"] + (["items"] if "items" in filings.columns else [])
    f = filings[cols].dropna(subset=["acceptance_utc"]).copy()
    f["ann_et"] = f.acceptance_utc.dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    e = events[["ticker", "pends", "anndats", "cik"]].dropna(subset=["cik"]).copy()
    e["cik"] = e.cik.astype("int64")
    f["cik"] = f.cik.astype("int64")
    m = e.merge(f, on="cik")
    m["gap"] = (m.ann_et - pd.to_datetime(m.anndats).dt.normalize()).dt.days
    m = m[m.gap.between(window[0], window[1])].copy()
    m["absgap"] = m.gap.abs()
    m = m.sort_values(["ticker", "pends", "absgap", "acceptance_utc"], kind="mergesort").drop_duplicates(["ticker", "pends"])
    m = m.sort_values(["accn", "absgap", "anndats"], kind="mergesort").drop_duplicates("accn")
    return m.drop(columns="absgap").sort_values(["anndats", "ticker"], kind="mergesort").reset_index(drop=True)


# ========================================================================================= text extraction
TRANSLATE = str.maketrans({"\xa0": " ", " ": " ", " ": " ", " ": " ", "​": "", "–": "-",
                           "—": "-", "−": "-", "‘": "'", "’": "'", "“": '"', "”": '"',
                           "•": "*", "�": " ", "\x92": "'", "\x93": '"', "\x94": '"', "\x96": "-",
                           "\x97": "-"})
DROP_CELLS = {"", "$", "%", ")", "(", "€", "£"}
BLOCK_TAGS = {"p", "div", "li", "ul", "ol", "dl", "dt", "dd", "h1", "h2", "h3", "h4", "h5", "h6", "center",
              "blockquote", "address", "section", "article", "header", "footer", "hr", "form"}
SKIP_TAGS = {"script", "style", "head", "title", "xml"}
ASCII_TABLE_TAG = re.compile(r"</?(?:table|caption|s|c|page|fn|f\d+)>", re.I)
HTML_MARKER = re.compile(r"<(?:html|body|p|div|br|td|tr|font|span|b|i)[\s>/]", re.I)
NUMERIC = re.compile(r"[\s$€£%(),.+\-]")


def _normalize(text: str) -> str:
    """Collapse spaces within lines, strip lines, keep at most one blank line between paragraphs."""
    out, blank = [], 0
    for ln in text.translate(TRANSLATE).split("\n"):
        ln = re.sub(r"[ \t\r\f\v]+", " ", ln).strip()
        if ln:
            out.append(ln)
            blank = 0
        else:
            blank += 1
            if blank == 1:
                out.append("")
    return "\n".join(out).strip()


def _is_number(cell: str) -> bool:
    c = cell.strip()
    if not c:
        return False
    if re.fullmatch(r"[-=_*]+", c):                      # dash placeholders for zero
        return True
    core = NUMERIC.sub("", c)
    return core.isdigit()


def _plain_row(line: str) -> str:
    """A plain-text line whose cells (separated by 2+ spaces or tabs) include a number -> ``a | b | c``."""
    if "|" in line:
        return line
    cells = [c.strip() for c in re.split(r"\t+| {2,}", line.strip())]
    cells = [c for c in cells if c not in DROP_CELLS]
    if len(cells) >= 2 and any(_is_number(c) for c in cells):
        return " | ".join(cells)
    return line


def plain_to_text(raw: str) -> str:
    raw = raw.replace("\r\n", "\n").replace("\r", "\n").translate(TRANSLATE)
    lines = []
    for ln in raw.split("\n"):
        ln = ASCII_TABLE_TAG.sub("", ln)
        lines.append(_plain_row(ln) if ln.strip() else "")
    return _normalize("\n".join(lines))


class _Table:
    __slots__ = ("rows", "row", "cell")

    def __init__(self):
        self.rows: list[list[str]] = []
        self.row: list[str] | None = None
        self.cell: list[str] | None = None


class _HTMLText(HTMLParser):
    """HTML -> text with tables as ``a | b`` rows and paragraphs separated by blank lines."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.tables: list[_Table] = []
        self.skip = 0
        self.pre: list[str] | None = None

    # -- routing
    def _sink(self) -> list[str] | None:
        if self.tables:
            t = self.tables[-1]
            return t.cell                                     # None: text between cells is dropped
        return self.out

    def _emit(self, s: str) -> None:
        sink = self._sink()
        if sink is not None:
            sink.append(s)

    # -- tables
    def _end_cell(self, t: _Table) -> None:
        if t.cell is not None:
            if t.row is None:
                t.row = []
            t.row.append("".join(t.cell))
            t.cell = None

    def _end_row(self, t: _Table) -> None:
        self._end_cell(t)
        if t.row is not None:
            t.rows.append(t.row)
            t.row = None

    @staticmethod
    def _render(rows: list[list[str]]) -> str:
        lines = []
        for cells in rows:
            flat = [re.sub(r"\s+", " ", c.translate(TRANSLATE)).strip() for c in cells]
            keep = [(c, f) for c, f in zip(cells, flat) if f not in DROP_CELLS]
            if not keep:
                continue
            if len(keep) == 1:                                # layout box: keep its paragraphs
                lines.append("\n\n" + keep[0][0] + "\n\n")
            else:
                lines.append(" | ".join(f for _, f in keep) + "\n")
        return "\n\n" + "".join(lines) + "\n\n"

    # -- parser callbacks
    def handle_starttag(self, tag, attrs):
        if tag == "body":                                     # closes a <head> or <title> left open
            self.skip = 0
            return
        if tag in SKIP_TAGS:
            self.skip += 1
            return
        if self.skip:
            return
        if tag == "pre":
            self.pre = []
            return
        if tag == "table":
            self.tables.append(_Table())
        elif tag == "tr" and self.tables:
            self._end_row(self.tables[-1])
            self.tables[-1].row = []
        elif tag in ("td", "th") and self.tables:
            t = self.tables[-1]
            self._end_cell(t)
            if t.row is None:
                t.row = []
            t.cell = []
        elif tag == "br":
            self._emit("\n")
        elif tag in BLOCK_TAGS:
            self._emit("\n\n")

    def handle_startendtag(self, tag, attrs):
        if tag == "br" and not self.skip:
            self._emit("\n")
        elif tag == "hr" and not self.skip:
            self._emit("\n\n")

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS:
            self.skip = max(0, self.skip - 1)
            return
        if self.skip:
            return
        if tag == "pre" and self.pre is not None:
            body = "".join(self.pre)
            self.pre = None
            self._emit("\n\n" + "\n".join(_plain_row(ln) for ln in body.split("\n")) + "\n\n")
            return
        if tag == "table" and self.tables:
            t = self.tables.pop()
            self._end_row(t)
            self._emit(self._render(t.rows))
        elif tag in ("td", "th") and self.tables:
            self._end_cell(self.tables[-1])
        elif tag == "tr" and self.tables:
            self._end_row(self.tables[-1])
        elif tag in BLOCK_TAGS:
            self._emit("\n\n")

    def handle_data(self, data):
        if self.skip:
            return
        if self.pre is not None:
            self.pre.append(data)
            return
        self._emit(re.sub(r"[ \t\r\n\f\v]+", " ", data))      # source line breaks are spaces in HTML

    def text(self) -> str:
        while self.tables:                                    # unclosed tables at the end of the document
            t = self.tables.pop()
            self._end_row(t)
            self._emit(self._render(t.rows))
        return _normalize("".join(self.out))


def html_to_text(raw: str) -> str:
    p = _HTMLText()
    p.feed(raw)
    p.close()
    return p.text()


def exhibit_text(raw: str) -> str:
    """Text of one document body: HTML or plain text; uuencoded or PDF bodies give an empty string."""
    head = raw.lstrip()[:400].lower()
    if head.startswith("begin 6") or head.startswith("<pdf>") or head.startswith("%pdf"):
        return ""
    if HTML_MARKER.search(raw[:200000]):
        return html_to_text(raw)
    return plain_to_text(raw)


DOC_RE = re.compile(r"<DOCUMENT>(.*?)</DOCUMENT>", re.S | re.I)


def _tag(block: str, name: str) -> str:
    m = re.search(rf"<{name}>([^\n<]*)", block, re.I)
    return m.group(1).strip() if m else ""


def split_exhibits(sub_txt: str) -> list[dict]:
    """EX-99 documents of a full submission file, in filing order: type, filename, description, text."""
    docs = []
    for m in DOC_RE.finditer(sub_txt):
        block = m.group(1)
        typ = _tag(block, "TYPE").upper()
        if not typ.startswith("EX-99"):
            continue
        body = re.search(r"<TEXT>(.*?)</TEXT>", block, re.S | re.I)
        docs.append({"type": typ, "filename": _tag(block, "FILENAME"), "description": _tag(block, "DESCRIPTION"),
                     "text": exhibit_text(body.group(1) if body else "")})
    return docs


def _decode(body: bytes) -> str:
    try:
        return body.decode("utf-8")
    except UnicodeDecodeError:
        return body.decode("cp1252", errors="replace")


# ================================================================================================ fetching
def release_path(root: str | Path, cik: int, accn: str) -> Path:
    return Path(root) / f"{int(cik):010d}" / f"{accn}.json.gz"


def fetch_release(client: EdgarClient, row: dict, root: str | Path) -> str:
    """Download one filing's full submission file and store its EX-99 exhibits as text. Returns a status."""
    p = release_path(root, row["cik"], row["accn"])
    if p.exists():
        return "cached"
    url = ARCHIVE_TXT.format(cik=int(row["cik"]), acc_nodash=row["accn"].replace("-", ""), acc=row["accn"])
    body = client.get(url, allow_404=True)
    if body is None:
        return "404"
    docs = split_exhibits(_decode(body))
    rec = {"accn": row["accn"], "cik": int(row["cik"]), "ticker": row.get("ticker"),
           "acceptance_utc": str(row["acceptance_utc"]), "items": row.get("items", "2.02"), "url": url,
           "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(), "fetched_at": _utcnow(),
           "extractor": EXTRACTOR_VERSION, "docs": docs}
    _atomic_write(p, gzip.compress(json.dumps(rec).encode("utf-8")))
    return f"ok:{len(docs)}"


def read_status(root: str | Path) -> dict[str, str]:
    """Last recorded status per accession from ``<root>/_status.jsonl``."""
    p = Path(root) / "_status.jsonl"
    out: dict[str, str] = {}
    if p.exists():
        for ln in p.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(ln)
            except json.JSONDecodeError:
                continue
            out[r["accn"]] = r["status"]
    return out


def fetch_all(client: EdgarClient, todo: pd.DataFrame, root: str | Path, workers: int = 4, log=print,
              log_every: int = 250) -> dict[str, int]:
    """Fetch every filing in ``todo`` (columns cik, accn, acceptance_utc, ticker, items) not yet in the cache.

    Filings already stored, or recorded as 404, are skipped; errors are logged and retried on the next run. A 403
    that survives the ten-minute pause stops the run (re-run later to resume)."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    status = read_status(root)
    rows = [r for r in todo.to_dict("records")
            if not release_path(root, r["cik"], r["accn"]).exists() and status.get(r["accn"]) != "404"]
    log(f"releases: {len(todo):,} filings, {len(todo) - len(rows):,} already done, {len(rows):,} to fetch")
    stats: dict[str, int] = {}
    lock = threading.Lock()
    stop = threading.Event()
    t0 = time.time()

    def one(r):
        if stop.is_set():
            return r["accn"], "skipped"
        try:
            st = fetch_release(client, r, root)
        except EdgarError as exc:
            st = f"error:{exc.status}"
            if exc.status == 403:
                stop.set()
        except Exception as exc:                              # keep going; retried on the next run
            st = f"error:{type(exc).__name__}"
        with lock:
            with (root / "_status.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"accn": r["accn"], "status": st, "at": _utcnow()}) + "\n")
        return r["accn"], st

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, r) for r in rows]
        for fu in as_completed(futs):
            _, st = fu.result()
            key = st.split(":")[0] if not st.startswith("error") else st
            stats[key] = stats.get(key, 0) + 1
            done += 1
            if done % log_every == 0 or done == len(rows):
                el = time.time() - t0
                log(f"releases: {done:,}/{len(rows):,} {stats} requests {client.n_requests:,} "
                    f"({client.n_requests / max(el, 1e-9):.2f}/s, {client.n_bytes / 1e9:.2f} GB) {el / 60:.1f} min")
    if stop.is_set():
        log("releases: stopped on HTTP 403 - re-run later to resume")
    return stats
