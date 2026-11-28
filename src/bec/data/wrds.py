"""Optional WRDS provider: I/B/E/S consensus, actuals and guidance; CRSP daily returns; Compustat quarterly.

You need your own WRDS account. This module never sees a password: it takes the username from ``WRDS_USERNAME``
or from the WRDS line of the standard PostgreSQL password file (``%APPDATA%/postgresql/pgpass.conf`` on Windows,
``~/.pgpass`` elsewhere), and libpq reads the password from that file itself. Create the file once with WRDS's
own instructions (or ``wrds.Connection().create_pgpass_file()``).

Data are licensed: raw rows are cached under ``data/raw/wrds/`` (git-ignored) and never published. Only derived
statistics (calibration tables, regression coefficients, aggregate rates) leave the machine.

Universe: every security in the S&P 500 at any time from 2002 (``crsp.dsp500list_v2``; survivorship-free) plus the
template companies (AAOI, FTAI, Coherent Corp. = I/B/E/S ``IIVI``, Caterpillar, Netflix). I/B/E/S tickers come from
WRDS's CRSP-I/B/E/S link table. Per-share I/B/E/S values are pulled from the *unadjusted* tables so they share a
basis with the same day's CRSP price (split adjustments are handled in ``bec.data.panel``).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
from pathlib import Path

import pandas as pd

HOST, PORT, DB = "wrds-pgdata.wharton.upenn.edu", 9737, "wrds"
START = "2002-01-01"
END = "2025-12-31"                  # CRSP daily (dsf_v2) ends here as of Nov 2026
TEMPLATE_IBES = ("AAOI", "FTAI", "IIVI", "CAT", "NFLX")
TEMPLATE_PERMNOS = (11752, 14145, 15351, 18542, 89393)

UNIVERSE = (f"(select distinct permno from crsp.dsp500list_v2 where mbrenddt >= '{START}' "
            f"union select unnest(array[{','.join(map(str, TEMPLATE_PERMNOS))}]) "
            f"union select distinct permno from wrdsapps_link_crsp_ibes.ibcrsphist "
            f"where ticker in ({','.join(repr(t) for t in TEMPLATE_IBES)}))")
IBES_TICKERS = (f"(select distinct ticker from wrdsapps_link_crsp_ibes.ibcrsphist where permno in {UNIVERSE} "
                f"and score <= 2 union select unnest(array[{','.join(repr(t) for t in TEMPLATE_IBES)}]))")
LINKED_GVKEYS = (f"(select distinct gvkey from crsp.ccmxpf_lnkhist where lpermno in {UNIVERSE} "
                 "and linktype in ('LU','LC') and linkprim in ('P','C'))")

XEPS_MEASURES = ("SAL", "GRM", "EBI", "EBT", "NET", "GPS", "CPS", "CPX", "OPR")
LEVEL_MEASURES = ("SAL", "GRM", "EBI", "EBT", "NET", "CPX", "OPR")
CONS_COLS = ("ticker, statpers, measure, fiscalp, fpi, estflag, curcode, numest, numup, numdown, medest, meanest, "
             "stdev, highest, lowest, fpedats")
ACT_COLS = "ticker, pends, measure, pdicity, anndats, anntims, actdats, acttims, value, curr_act, usfirm"
FUNDQ_COLS = ("gvkey, datadate, fyearq, fqtr, fyr, rdq, curcdq, saleq, cogsq, xsgaq, xrdq, dpq, oiadpq, oibdpq, xintq, "
              "piq, txtq, niq, ibq, epsfxq, epspxq, cshfdq, cshprq, cshoq, oancfy, capxy, atq, ceqq, invtq, rectq, "
              "apq, cheq, dlttq, dlcq, prccq")


def _q(xs) -> str:
    return ",".join(repr(x) for x in xs)


#: name -> (query, date columns). Daily CRSP is added per year by ``crsp_daily_queries``.
TABLES: dict[str, tuple[str, list[str]]] = {
    "sp500_members": (f"select permno, mbrstartdt, mbrenddt from crsp.dsp500list_v2 where mbrenddt >= '{START}'",
                      ["mbrstartdt", "mbrenddt"]),
    "ibes_link": (f"select ticker, permno, ncusip, sdate, edate, score from wrdsapps_link_crsp_ibes.ibcrsphist "
                  f"where permno in {UNIVERSE}", ["sdate", "edate"]),
    "ibes_act_eps": (f"select {ACT_COLS} from ibes.actu_epsus where ticker in {IBES_TICKERS} and pdicity = 'QTR' "
                     f"and pends >= '{START}'", ["pends", "anndats", "actdats"]),
    "ibes_act_xeps": (f"select {ACT_COLS} from ibes.actu_xepsus where ticker in {IBES_TICKERS} and pdicity = 'QTR' "
                      f"and pends >= '{START}' and measure in ({_q(XEPS_MEASURES)})", ["pends", "anndats", "actdats"]),
    "ibes_cons_eps": (f"select {CONS_COLS} from ibes.statsumu_epsus where ticker in {IBES_TICKERS} and fiscalp = 'QTR' "
                      f"and fpi in ('6','7') and statpers >= '{START}'", ["statpers", "fpedats"]),
    "ibes_cons_xeps": (f"select {CONS_COLS} from ibes.statsumu_xepsus where ticker in {IBES_TICKERS} "
                       f"and fiscalp = 'QTR' and fpi = '6' and statpers >= '{START}' "
                       f"and measure in ({_q(XEPS_MEASURES)})", ["statpers", "fpedats"]),
    # The *unadjusted* non-EPS tables hold only per-share measures (GPS, CPS). Revenue, margins, EBITDA etc. are not
    # per share, so split adjustment does not touch them: take them from the adjusted tables.
    "ibes_act_xeps_level": (f"select {ACT_COLS} from ibes.act_xepsus where ticker in {IBES_TICKERS} "
                            f"and pdicity = 'QTR' and pends >= '{START}' and measure in ({_q(LEVEL_MEASURES)})",
                            ["pends", "anndats", "actdats"]),
    "ibes_cons_xeps_level": (f"select {CONS_COLS} from ibes.statsum_xepsus where ticker in {IBES_TICKERS} "
                             f"and fiscalp = 'QTR' and fpi in ('6','7') and statpers >= '{START}' "
                             f"and measure in ({_q(LEVEL_MEASURES)})", ["statpers", "fpedats"]),
    "ibes_guidance": (f"select ticker, pdicity, measure, curr, units, range_desc, diff_code, act_std, action, "
                      f"guidance_code, actdats, anndats, anntims, prd_yr, prd_mon, eefymo, val_1, val_2, mean_at_date, "
                      f"usfirm from ibes.det_guidance where ticker in {IBES_TICKERS} and anndats >= '{START}'",
                      ["actdats", "anndats"]),
    "ibes_surprise": (f"select ticker, measure, fiscalp, pyear, pmon, anndats, actual, surpmean, surpstdev, suescore "
                      f"from ibes.surpsum where ticker in {IBES_TICKERS} and fiscalp = 'QTR' and anndats >= '{START}'",
                      ["anndats"]),
    "sp500_index": ("select caldt, vwretd, sprtrn, spindx from crsp.dsp500_v2 where caldt >= '2001-01-01'", ["caldt"]),
    "ccm_link": (f"select gvkey, lpermno, lpermco, linktype, linkprim, linkdt, linkenddt from crsp.ccmxpf_lnkhist "
                 f"where lpermno in {UNIVERSE} and linktype in ('LU','LC') and linkprim in ('P','C')",
                 ["linkdt", "linkenddt"]),
    "comp_fundq": (f"select {FUNDQ_COLS} from comp.fundq where indfmt = 'INDL' and datafmt = 'STD' and popsrc = 'D' "
                   f"and consol = 'C' and gvkey in {LINKED_GVKEYS} and datadate >= '1998-01-01'", ["datadate", "rdq"]),
    "comp_company": (f"select gvkey, conm, cik, sic, naics, gsector, ggroup, gind, gsubind from comp.company "
                     f"where gvkey in {LINKED_GVKEYS}", []),
}

DAILY_COLS = ("permno, dlycaldt, dlyret, dlyretx, dlyprc, dlycap, dlybid, dlyask, dlyvol, dlycumfacpr, shrout, siccd, "
              "ticker")
TEXT_COLS = {"ticker": str, "gvkey": str, "measure": str, "fiscalp": str, "fpi": str, "estflag": str, "curcode": str,
             "pdicity": str, "curr_act": str, "ncusip": str, "linktype": str, "linkprim": str, "conm": str, "cik": str,
             "naics": str, "gsector": str, "ggroup": str, "gind": str, "gsubind": str, "curr": str, "units": str,
             "range_desc": str, "diff_code": str, "act_std": str, "action": str, "guidance_code": str, "curcdq": str,
             "sic": str, "anntims": str, "acttims": str}


def crsp_daily_queries(first: int = 2002, last: int = 2025) -> dict[str, tuple[str, list[str]]]:
    return {f"crsp_daily_{y}": (f"select {DAILY_COLS} from crsp.dsf_v2 where permno in {UNIVERSE} "
                                f"and dlycaldt between '{y}-01-01' and '{y}-12-31'", ["dlycaldt"])
            for y in range(first, last + 1)}


# ------------------------------------------------------------------------------------------------- connection
def pgpass_path() -> Path:
    return Path(os.environ["APPDATA"]) / "postgresql" / "pgpass.conf" if os.name == "nt" else Path.home() / ".pgpass"


def wrds_username() -> str | None:
    if os.environ.get("WRDS_USERNAME"):
        return os.environ["WRDS_USERNAME"]
    p = pgpass_path()
    if not p.exists():
        return None
    prefix = f"{HOST}:{PORT}:{DB}:"
    for ln in p.read_text(encoding="utf-8").splitlines():
        if ln.startswith(prefix):
            return ln[len(prefix):].split(":", 1)[0] or None
    return None


def available() -> bool:
    return wrds_username() is not None


def engine():
    from sqlalchemy import create_engine
    user = wrds_username()
    if not user:
        raise RuntimeError("No WRDS login found: create the PostgreSQL password file for WRDS first (see module doc).")
    return create_engine(f"postgresql+psycopg2://{user}@{HOST}:{PORT}/{DB}",
                         connect_args={"sslmode": "require", "connect_timeout": 90})


def read_query(sql: str, dates=(), eng=None) -> pd.DataFrame:
    """One query through COPY ... TO STDOUT (CSV): fast and light. Empty fields are missing; text keys stay text."""
    eng = eng or engine()
    buf = io.BytesIO()
    raw = eng.raw_connection()
    try:
        cur = raw.cursor()
        try:
            cur.copy_expert(f"COPY ({sql}) TO STDOUT WITH (FORMAT csv, HEADER true)", buf)
        finally:
            cur.close()
    finally:
        raw.close()
    buf.seek(0)
    header = buf.readline().decode("utf-8").strip().split(",")
    buf.seek(0)
    dtypes = {c: TEXT_COLS[c] for c in header if c in TEXT_COLS}
    df = pd.read_csv(buf, dtype=dtypes, keep_default_na=False, na_values=[""], low_memory=False)
    for c in dates:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], format="%Y-%m-%d", errors="coerce").astype("datetime64[ns]")
    return df


def pull(out_dir: Path, names: list[str] | None = None, force: bool = False, log=print) -> dict:
    """Pull every table (skipping files already present) and record a manifest with rows, columns and query hash."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    tables = {**TABLES, **crsp_daily_queries()}
    eng = engine()
    for name, (sql, dates) in tables.items():
        if names and name not in names:
            continue
        path = out_dir / f"{name}.parquet"
        if path.exists() and not force and name in manifest:
            continue
        t0 = time.time()
        df = read_query(sql, dates, eng)
        tmp = path.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
        manifest[name] = {"rows": int(len(df)), "columns": list(df.columns),
                          "query_sha256": hashlib.sha256(sql.encode()).hexdigest(), "query": sql,
                          "pulled_at": pd.Timestamp.now("UTC").isoformat(timespec="seconds"),
                          "seconds": round(time.time() - t0, 1)}
        manifest_path.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
        log(f"{name}: {len(df):,} rows in {time.time() - t0:.1f}s")
    return manifest
