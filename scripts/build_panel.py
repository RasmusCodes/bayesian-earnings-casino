"""Build the point-in-time event panel (data/processed/events.parquet) from data/raw/wrds/ and print checks."""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from bec.data.panel import build_panel  # noqa: E402


def main() -> None:
    t0 = time.time()
    ev = build_panel(ROOT / "data" / "raw" / "wrds", ROOT / "data" / "processed" / "events.parquet")
    print(f"built {len(ev):,} events in {time.time() - t0:.0f}s")
    sp = ev[ev.sp500 & ev.anndats.between("2004-01-01", "2025-12-31")]
    print(f"S&P 500 members at announcement, 2004-2025: {len(sp):,} events, {sp.ticker.nunique()} tickers")
    cov = {c: float(sp[c].notna().mean()) for c in ("eps_meanest", "sal_meanest", "grm_meanest", "ebi_meanest",
                                                     "guide_sal_mid", "guide_eps_mid", "car_0_1", "half_spread")}
    print("coverage:", {k: round(v, 3) for k, v in cov.items()})
    by_year = sp.groupby("year").agg(n=("ticker", "size"), eps_beat=("eps_beat", "mean"), rev_beat=("rev_beat", "mean"),
                                     gm_miss=("gm_miss", "mean"), car=("car_0_1", "mean"))
    print(by_year.round(3).to_string())
    print("split flags:", int(sp.split_flag.sum()), "| reaction next day share:", round(float(sp.day0_offset.mean()), 3))


if __name__ == "__main__":
    main()
