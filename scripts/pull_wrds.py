"""Pull the licensed research data from WRDS into data/raw/wrds/ (resumable; needs your own WRDS login).

    python scripts/pull_wrds.py            # everything not yet pulled
    python scripts/pull_wrds.py --only ibes_guidance comp_fundq
    python scripts/pull_wrds.py --force    # re-pull

Nothing pulled here is committed or published (see README, "Data and licences").
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bec.data import wrds  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if not wrds.available():
        sys.exit("No WRDS login found (see bec/data/wrds.py). Use the synthetic or CSV providers instead.")
    m = wrds.pull(ROOT / "data" / "raw" / "wrds", names=args.only, force=args.force,
                  log=lambda s: print(s, flush=True))
    print(f"done: {len(m)} tables, {sum(v['rows'] for v in m.values()):,} rows")


if __name__ == "__main__":
    main()
