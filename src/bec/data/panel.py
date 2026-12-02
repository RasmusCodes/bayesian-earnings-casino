"""Point-in-time earnings-event panel from the raw WRDS files.

One row per (I/B/E/S ticker, fiscal quarter) announcement with

* **outcomes** - actual EPS (street basis), revenue, gross margin, EBITDA, as I/B/E/S recorded them;
* **expectations at the forecast origin** - the latest monthly I/B/E/S consensus snapshot dated at least
  ``ORIGIN_LAG_DAYS`` before the announcement (mean, median, dispersion, analyst count, up/down revisions), plus the
  snapshot ~90 days earlier for revision features;
* **company guidance known at the origin** for this quarter (latest issued before the origin);
* **news released with the announcement** - guidance for the next quarter and the fiscal year, compared with the
  consensus at that moment (I/B/E/S ``mean_at_date``) and with the previous guidance (raise / maintain / lower);
* **returns** from CRSP: market-adjusted announcement return CAR[0,+1] around the reaction day (announcements at or
  after 16:00 react the next session), CAR[-1,+1] around the announcement date as a timing-robust check, the
  pre-announcement run-up CAR[-21,-2] and the post-announcement drift CAR[+2,+61];
* **costs** - the closing quoted half-spread two sessions before the announcement;
* **membership** - whether the company was in the S&P 500 on the announcement date (point in time).

Nothing that happens after the origin enters the forecasting features; the announcement-time news fields are
used only by the market-reaction model, which conditions on the announcement by design.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ORIGIN_LAG_DAYS = 3          # consensus snapshot must be dated <= announcement date - 3 days
REV_LOOKBACK_DAYS = 90       # revision feature: change since the snapshot ~90 days before the origin
GUIDE_MEASURES = ("SAL", "EPS", "GRM")
LEVEL_MEASURES = ("SAL", "GRM", "EBI")
GUIDANCE_CODES = {"01": "below_consensus", "02": "above_consensus", "03": "in_line", "06": "no_comparison"}
RANGE_CODES = {"01": "range", "02": "point", "03": "more_than", "04": "at_least", "10": "less_than",
               "17": "not_to_exceed"}


def _read(raw: Path, name: str) -> pd.DataFrame:
    return pd.read_parquet(raw / f"{name}.parquet")


def _hhmm(t: pd.Series) -> pd.Series:
    """'16:05:00' -> 1605 (float); missing -> NaN."""
    s = t.astype("string").str.slice(0, 5).str.replace(":", "", regex=False)
    return pd.to_numeric(s, errors="coerce")


# --------------------------------------------------------------------------------------------- consensus
def _consensus_at(events: pd.DataFrame, cons: pd.DataFrame, origin_col: str, prefix: str) -> pd.DataFrame:
    """For each event, the latest snapshot for the same fiscal period end with statpers <= origin."""
    c = cons.rename(columns={"fpedats": "pends"}).sort_values("statpers")
    e = events[["ticker", "pends", origin_col]].copy().sort_values(origin_col)
    m = pd.merge_asof(e, c, left_on=origin_col, right_on="statpers", by=["ticker", "pends"], direction="backward")
    keep = ["meanest", "medest", "stdev", "numest", "numup", "numdown", "highest", "lowest", "statpers"]
    m = m[["ticker", "pends", origin_col] + keep].rename(columns={k: f"{prefix}_{k}" for k in keep})
    return m.drop(columns=[origin_col])


def build_events(raw_dir: str | Path, start: str = "2003-01-01") -> pd.DataFrame:
    raw = Path(raw_dir)
    act = _read(raw, "ibes_act_eps")
    act = act[(act.measure == "EPS") & (act.curr_act == "USD") & act.value.notna() & act.anndats.notna()]
    act = act.sort_values("actdats").drop_duplicates(["ticker", "pends"], keep="last")
    ev = act[["ticker", "pends", "anndats", "anntims", "value", "usfirm"]].rename(columns={"value": "eps_actual"})
    ev = ev[ev.pends >= pd.Timestamp(start)].copy()
    ev["ann_hhmm"] = _hhmm(ev.anntims)
    ev["origin"] = ev.anndats - pd.Timedelta(days=ORIGIN_LAG_DAYS)
    ev["origin_lag"] = ev.origin - pd.Timedelta(days=REV_LOOKBACK_DAYS)

    # level actuals (revenue, gross margin, EBITDA) and GAAP EPS
    lv = _read(raw, "ibes_act_xeps_level")
    lv = lv[lv.measure.isin(LEVEL_MEASURES) & lv.value.notna()].sort_values("actdats")
    lv = lv.drop_duplicates(["ticker", "pends", "measure"], keep="last")
    piv = lv.pivot_table(index=["ticker", "pends"], columns="measure", values="value", aggfunc="last")
    piv.columns = [f"{m.lower()}_actual" for m in piv.columns]
    ev = ev.merge(piv.reset_index(), on=["ticker", "pends"], how="left")

    # consensus: EPS (unadjusted, same basis as the actual) and level measures
    ce = _read(raw, "ibes_cons_eps")
    ce = ce[(ce.fpi == "6") & (ce.curcode == "USD")]
    for col, pref in (("origin", "eps"), ("origin_lag", "eps_lag")):
        ev = ev.merge(_consensus_at(ev, ce, col, pref), on=["ticker", "pends"], how="left")
    cl = _read(raw, "ibes_cons_xeps_level")
    cl = cl[(cl.fpi == "6") & (cl.curcode == "USD")]
    for meas in LEVEL_MEASURES:
        sub = cl[cl.measure == meas]
        for col, pref in (("origin", meas.lower()), ("origin_lag", f"{meas.lower()}_lag")):
            ev = ev.merge(_consensus_at(ev, sub, col, pref), on=["ticker", "pends"], how="left")
    ev = ev.drop(columns=[c for c in ev.columns if c.endswith("_lag_statpers")])
    return ev


# ---------------------------------------------------------------------------------------------- guidance
def _guidance_frame(raw: Path) -> pd.DataFrame:
    g = _read(raw, "ibes_guidance")
    g = g[g.measure.isin(GUIDE_MEASURES) & (g.curr == "USD") & g.val_1.notna()].copy()
    g["period_end_month"] = pd.to_datetime(dict(year=g.prd_yr.astype(int), month=g.prd_mon.astype(int), day=1))
    both = g.val_2.notna()
    g["low"] = np.where(both, np.minimum(g.val_1, g.val_2), g.val_1)
    g["high"] = np.where(both, np.maximum(g.val_1, g.val_2), g.val_1)
    g["mid"] = (g["low"] + g["high"]) / 2.0
    g["is_range"] = g.range_desc.eq("01")
    g["kind"] = g.range_desc.map(RANGE_CODES).fillna("other")
    g["vs_consensus_code"] = g.guidance_code.map(GUIDANCE_CODES).fillna("other")
    g["comparable"] = g.diff_code.eq("01")
    return g.sort_values(["ticker", "measure", "pdicity", "period_end_month", "anndats"])


def add_guidance(ev: pd.DataFrame, raw_dir: str | Path) -> pd.DataFrame:
    raw = Path(raw_dir)
    g = _guidance_frame(raw)
    q = g[(g.pdicity == "QTR") & g.measure.isin(("SAL", "EPS", "GRM"))]
    ev = ev.copy()
    ev["period_end_month"] = ev.pends.dt.to_period("M").dt.to_timestamp()
    ev["next_period_month"] = (ev.pends.dt.to_period("M") + 3).dt.to_timestamp()
    out = [ev]
    for meas in ("SAL", "EPS", "GRM"):
        sub = q[q.measure == meas]
        # (a) guidance for THIS quarter known at the origin: latest issued on or before the origin
        a = pd.merge_asof(ev[["ticker", "pends", "origin", "period_end_month"]].sort_values("origin"),
                          sub[["ticker", "period_end_month", "anndats", "low", "high", "mid", "kind",
                               "mean_at_date", "comparable"]].sort_values("anndats"),
                          left_on="origin", right_on="anndats", by=["ticker", "period_end_month"], direction="backward")
        a = a.rename(columns={"anndats": "issued", "mean_at_date": "cons_at_issue"})
        pref = f"guide_{meas.lower()}"
        a = a[["ticker", "pends", "issued", "low", "high", "mid", "kind", "cons_at_issue", "comparable"]]
        a.columns = ["ticker", "pends"] + [f"{pref}_{c}" for c in a.columns[2:]]
        out.append(a.set_index(["ticker", "pends"]))
        # (b) guidance for the NEXT quarter released with this announcement (within +-1 day)
        nxt = sub[["ticker", "period_end_month", "anndats", "mid", "mean_at_date", "comparable"]].rename(
            columns={"period_end_month": "next_period_month", "anndats": "g_ann"})
        b = ev[["ticker", "pends", "anndats", "next_period_month"]].merge(nxt, on=["ticker", "next_period_month"], how="inner")
        b = b[(b.g_ann >= b.anndats - pd.Timedelta(days=1)) & (b.g_ann <= b.anndats + pd.Timedelta(days=1))]
        b = b.sort_values("g_ann").drop_duplicates(["ticker", "pends"], keep="last")
        pref = f"nextq_{meas.lower()}"
        b = b[["ticker", "pends", "mid", "mean_at_date", "comparable"]]
        b.columns = ["ticker", "pends", f"{pref}_guide_mid", f"{pref}_cons_at_guide", f"{pref}_comparable"]
        out.append(b.set_index(["ticker", "pends"]))
    # (c) annual guidance released with the announcement, vs the previous annual guidance for the same fiscal year
    ann = g[(g.pdicity == "ANN") & g.measure.isin(("SAL", "EPS"))].copy()
    ann["prev_mid"] = ann.groupby(["ticker", "measure", "period_end_month"]).mid.shift(1)
    for meas in ("SAL", "EPS"):
        sub = ann[ann.measure == meas][["ticker", "anndats", "mid", "prev_mid", "mean_at_date", "comparable"]]
        c = ev[["ticker", "pends", "anndats"]].merge(sub.rename(columns={"anndats": "g_ann"}), on="ticker")
        c = c[(c.g_ann >= c.anndats - pd.Timedelta(days=1)) & (c.g_ann <= c.anndats + pd.Timedelta(days=1))]
        c = c.sort_values("g_ann").drop_duplicates(["ticker", "pends"], keep="last")
        pref = f"fy_{meas.lower()}"
        c = c[["ticker", "pends", "mid", "prev_mid", "mean_at_date", "comparable"]]
        c.columns = ["ticker", "pends", f"{pref}_guide_mid", f"{pref}_prev_guide_mid", f"{pref}_cons_at_guide",
                     f"{pref}_comparable"]
        out.append(c.set_index(["ticker", "pends"]))
    base = out[0].set_index(["ticker", "pends"])
    return base.join(out[1:], how="left").reset_index()


# ----------------------------------------------------------------------------------------------- returns
def load_crsp_daily(raw_dir: str | Path, permnos=None) -> pd.DataFrame:
    raw = Path(raw_dir)
    files = sorted(raw.glob("crsp_daily_*.parquet"))
    cols = ["permno", "dlycaldt", "dlyret", "dlyprc", "dlybid", "dlyask", "dlycumfacpr", "dlycap", "siccd", "ticker"]
    frames = []
    for f in files:
        d = pd.read_parquet(f, columns=cols)
        if permnos is not None:
            d = d[d.permno.isin(permnos)]
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    return d.sort_values(["permno", "dlycaldt"]).reset_index(drop=True)


def add_returns(ev: pd.DataFrame, raw_dir: str | Path) -> pd.DataFrame:
    raw = Path(raw_dir)
    link = _read(raw, "ibes_link")
    link = link[link.score <= 2].sort_values(["ticker", "score"])
    m = ev[["ticker", "pends", "anndats"]].merge(link[["ticker", "permno", "sdate", "edate", "score"]], on="ticker")
    # the link table ends with the CRSP data (2025-12-31): a link still alive then stays open for later announcements
    link_end = link.edate.max()
    m = m[(m.anndats >= m.sdate) & ((m.anndats <= m.edate) | (m.edate >= link_end))]
    m = m.sort_values("score").drop_duplicates(["ticker", "pends"])
    ev = ev.merge(m[["ticker", "pends", "permno"]], on=["ticker", "pends"], how="left")

    mem = _read(raw, "sp500_members")
    mm = ev[["ticker", "pends", "permno", "anndats"]].dropna(subset=["permno"]).merge(mem, on="permno")
    mm = mm[(mm.anndats >= mm.mbrstartdt) & (mm.anndats <= mm.mbrenddt)].drop_duplicates(["ticker", "pends"])
    ev["sp500"] = ev.set_index(["ticker", "pends"]).index.isin(mm.set_index(["ticker", "pends"]).index)
    # CRSP membership ends with the data (2025-12-31): for later announcements (outcome-only extension) carry the
    # last known membership forward and flag it, so nothing PIT-dependent silently uses it
    last_day = mem.mbrenddt.max()
    still = set(mem.loc[mem.mbrenddt >= last_day, "permno"])
    carried = (ev.anndats > last_day) & ev.permno.isin(still)
    ev["sp500_carried"] = carried
    ev["sp500"] = ev["sp500"] | carried

    idx = _read(raw, "sp500_index").sort_values("caldt")
    dates = idx.caldt.to_numpy(dtype="datetime64[D]")
    mkt = idx.vwretd.to_numpy(dtype=float)
    crsp = load_crsp_daily(raw, ev.permno.dropna().unique())
    out_cols = {k: np.full(len(ev), np.nan) for k in
                ("car_0_1", "car_m1_1", "car_pre", "car_post", "ret_0_1", "mkt_0_1", "price_origin", "half_spread",
                 "split_flag", "mcap_origin", "sic", "day0_offset")}
    ev = ev.reset_index(drop=True)
    by_perm = {p: g for p, g in crsp.groupby("permno", sort=False)}
    ann = ev.anndats.to_numpy(dtype="datetime64[D]")
    hh = ev.ann_hhmm.to_numpy(dtype=float)
    stat = ev["eps_statpers"].to_numpy(dtype="datetime64[D]")
    for i, p in enumerate(ev.permno.to_numpy()):
        if not np.isfinite(p) or p not in by_perm:
            continue
        g = by_perm[p]
        d = g.dlycaldt.to_numpy(dtype="datetime64[D]")
        r = g.dlyret.to_numpy(dtype=float)
        # align stock days with the index (inner join by date)
        pos_m = np.searchsorted(dates, d)
        ok = (pos_m < dates.size) & (dates[np.minimum(pos_m, dates.size - 1)] == d)
        if not ok.any():
            continue
        d, r = d[ok], r[ok]
        mr = mkt[pos_m[ok]]
        prc = np.abs(g.dlyprc.to_numpy(dtype=float)[ok])
        bid, ask = g.dlybid.to_numpy(dtype=float)[ok], g.dlyask.to_numpy(dtype=float)[ok]
        fac = g.dlycumfacpr.to_numpy(dtype=float)[ok]
        cap = g.dlycap.to_numpy(dtype=float)[ok]
        sic = g.siccd.to_numpy(dtype=float)[ok]
        a0 = np.searchsorted(d, ann[i])                    # first trading day on/after the announcement date
        if a0 >= d.size:
            continue
        late = np.isfinite(hh[i]) and hh[i] >= 1600
        r0 = a0 + (1 if (late and d[a0] == ann[i]) else 0)  # reaction day
        if r0 + 1 >= d.size or a0 - 21 < 0:
            continue
        ar = r - mr
        out_cols["day0_offset"][i] = r0 - a0
        out_cols["car_0_1"][i] = np.nansum(ar[r0:r0 + 2]) if np.isfinite(ar[r0:r0 + 2]).all() else np.nan
        out_cols["ret_0_1"][i] = np.prod(1 + r[r0:r0 + 2]) - 1
        out_cols["mkt_0_1"][i] = np.prod(1 + mr[r0:r0 + 2]) - 1
        out_cols["car_m1_1"][i] = np.nansum(ar[a0 - 1:a0 + 2]) if np.isfinite(ar[a0 - 1:a0 + 2]).all() else np.nan
        out_cols["car_pre"][i] = np.nansum(ar[a0 - 21:a0 - 1])
        if r0 + 61 < d.size:
            out_cols["car_post"][i] = np.nansum(ar[r0 + 2:r0 + 62])
        o = a0 - 2                                          # origin trading day (two sessions before)
        out_cols["price_origin"][i] = prc[o]
        if np.isfinite(bid[o]) and np.isfinite(ask[o]) and ask[o] > bid[o] > 0:
            out_cols["half_spread"][i] = (ask[o] - bid[o]) / (ask[o] + bid[o])
        out_cols["mcap_origin"][i] = cap[o]
        out_cols["sic"][i] = sic[o]
        # split between the consensus snapshot and the announcement -> per-share comparison unreliable
        s0 = np.searchsorted(d, stat[i]) if not np.isnat(stat[i]) else o
        s0 = min(max(s0, 0), d.size - 1)
        out_cols["split_flag"][i] = float(np.isfinite(fac[s0]) and np.isfinite(fac[a0]) and abs(fac[s0] - fac[a0]) > 1e-9)
    for k, v in out_cols.items():
        ev[k] = v
    return ev


# ------------------------------------------------------------------------------------- sectors, surprises
def add_sector(ev: pd.DataFrame, raw_dir: str | Path) -> pd.DataFrame:
    raw = Path(raw_dir)
    ccm = _read(raw, "ccm_link")
    comp = _read(raw, "comp_company")
    ccm["linkenddt"] = ccm.linkenddt.fillna(pd.Timestamp("2099-12-31"))
    m = ev[["ticker", "pends", "permno", "anndats"]].dropna(subset=["permno"]).merge(
        ccm.rename(columns={"lpermno": "permno"}), on="permno")
    m = m[(m.anndats >= m.linkdt) & (m.anndats <= m.linkenddt)]
    m = m.sort_values("linkprim").drop_duplicates(["ticker", "pends"])
    m = m.merge(comp[["gvkey", "gsector", "conm"]], on="gvkey", how="left")
    return ev.merge(m[["ticker", "pends", "gvkey", "gsector", "conm"]], on=["ticker", "pends"], how="left")


def add_derived(ev: pd.DataFrame) -> pd.DataFrame:
    ev = ev.copy()
    ev["eps_beat"] = np.where(ev.eps_actual.notna() & ev.eps_meanest.notna(), (ev.eps_actual > ev.eps_meanest).astype(float), np.nan)
    ev["eps_meet"] = np.where(ev.eps_actual.notna() & ev.eps_meanest.notna(),
                              (np.abs(ev.eps_actual - ev.eps_meanest) < 0.005).astype(float), np.nan)
    ev["rev_beat"] = np.where(ev.sal_actual.notna() & ev.sal_meanest.notna(), (ev.sal_actual > ev.sal_meanest).astype(float), np.nan)
    ev["gm_miss"] = np.where(ev.grm_actual.notna() & ev.grm_meanest.notna(), (ev.grm_actual < ev.grm_meanest).astype(float), np.nan)
    ev["ebitda_beat"] = np.where(ev.ebi_actual.notna() & ev.ebi_meanest.notna(), (ev.ebi_actual > ev.ebi_meanest).astype(float), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ev["eps_surp_price"] = (ev.eps_actual - ev.eps_meanest) / ev.price_origin
        ev["eps_surp_disp"] = (ev.eps_actual - ev.eps_meanest) / np.maximum(ev.eps_stdev.fillna(0.0), 0.01)
        ev["rev_surp_pct"] = (ev.sal_actual - ev.sal_meanest) / ev.sal_meanest.abs()
        ev["gm_surp_pp"] = ev.grm_actual - ev.grm_meanest
        ev["ebitda_surp_pct"] = (ev.ebi_actual - ev.ebi_meanest) / ev.ebi_meanest.abs()
        # expectation features at the origin
        ev["eps_disp"] = ev.eps_stdev / np.maximum(ev.price_origin, 1e-9)
        ev["eps_rev_3m"] = (ev.eps_meanest - ev.eps_lag_meanest) / ev.price_origin
        ev["sal_rev_3m"] = (ev.sal_meanest - ev.sal_lag_meanest) / ev.sal_lag_meanest.abs()
        ev["eps_updown"] = (ev.eps_numup - ev.eps_numdown) / np.maximum(ev.eps_numest, 1)
        ev["log_numest"] = np.log1p(ev.eps_numest)
        ev["log_mcap"] = np.log(ev.mcap_origin)
        # guidance for this quarter vs current consensus (what management said vs what analysts now expect)
        ev["guide_sal_vs_cons"] = (ev.guide_sal_mid - ev.sal_meanest) / ev.sal_meanest.abs()
        ev["guide_eps_vs_cons"] = (ev.guide_eps_mid - ev.eps_meanest) / ev.price_origin
        # news at the announcement (reaction model only)
        ev["nextq_sal_guide_surp"] = (ev.nextq_sal_guide_mid - ev.nextq_sal_cons_at_guide) / ev.nextq_sal_cons_at_guide.abs()
        ev["nextq_eps_guide_surp"] = (ev.nextq_eps_guide_mid - ev.nextq_eps_cons_at_guide) / ev.price_origin
        ev["fy_sal_guide_surp"] = (ev.fy_sal_guide_mid - ev.fy_sal_cons_at_guide) / ev.fy_sal_cons_at_guide.abs()
        ev["fy_eps_guide_surp"] = (ev.fy_eps_guide_mid - ev.fy_eps_cons_at_guide) / ev.price_origin
        ev["fy_eps_guide_rev"] = (ev.fy_eps_guide_mid - ev.fy_eps_prev_guide_mid) / ev.price_origin
        ev["fy_sal_guide_rev"] = (ev.fy_sal_guide_mid - ev.fy_sal_prev_guide_mid) / ev.fy_sal_prev_guide_mid.abs()
    ev["fy_eps_guide_dir"] = np.select([ev.fy_eps_guide_rev > 0.0005, ev.fy_eps_guide_rev < -0.0005,
                                        ev.fy_eps_guide_rev.notna()], [1.0, -1.0, 0.0], np.nan)
    ev["year"] = ev.anndats.dt.year
    ev["quarter_label"] = ev.pends.dt.to_period("Q").astype(str)
    return ev


def build_panel(raw_dir: str | Path, out_path: str | Path | None = None) -> pd.DataFrame:
    ev = build_events(raw_dir)
    ev = add_guidance(ev, raw_dir)
    ev = add_returns(ev, raw_dir)
    ev = add_sector(ev, raw_dir)
    ev = add_derived(ev)
    ev = ev.sort_values(["anndats", "ticker"]).reset_index(drop=True)
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        ev.to_parquet(out_path, index=False)
    return ev
