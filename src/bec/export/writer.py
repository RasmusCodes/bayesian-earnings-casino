"""Standardised JSON / CSV outputs with provenance.

Every file this project exports carries the same envelope so other tools (the RTS quant terminal, the research OS
registry, notebooks) can read it without knowing the project:

    {
      "schema": "bec.<kind>", "schema_version": "1.0",
      "generated_at": "2026-11-28T09:12:03Z", "package_version": "0.1.0", "model_version": "bec-0.1.0",
      "git_commit": "47a3ac9...", "experiment_id": "EXP-A-eps_beat-B3", "config_sha256": "...",
      "data_provenance": [{"source": "I/B/E/S via WRDS", "licence": "licensed, derived statistics only", ...}],
      "result_kind": "out_of_sample" | "in_sample" | "synthetic" | "live",
      "payload": {...}
    }

CSV files get a sibling ``<name>.meta.json`` with the same envelope minus the payload. Schemas are documented in
``docs/API.md``.
"""
from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .. import MODEL_VERSION, __version__

SCHEMA_VERSION = "1.0"
ROOT = Path(__file__).resolve().parents[3]

PROVENANCE = {
    "ibes": {"source": "LSEG I/B/E/S via WRDS (statsum, act, det_guidance, surpsum)",
             "licence": "licensed; only derived statistics are published"},
    "crsp": {"source": "CRSP daily stock file v2 and S&P 500 index via WRDS",
             "licence": "licensed; only derived statistics are published"},
    "compustat": {"source": "S&P Compustat quarterly via WRDS", "licence": "licensed; only derived statistics are published"},
    "sec": {"source": "SEC EDGAR XBRL companyfacts (data.sec.gov)", "licence": "public domain (US government)"},
    "sec_8k": {"source": "SEC EDGAR 8-K item 2.02 filings: submissions index and full submission files",
               "licence": "public domain (US government)"},
    "synthetic": {"source": "simulated with known parameters (bec.data.synthetic)", "licence": "MIT"},
    "user_csv": {"source": "user-supplied CSV import", "licence": "user's own"},
}


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def _default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        v = float(o)
        return None if not np.isfinite(v) else v
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (_dt.date, _dt.datetime)):
        return o.isoformat()
    return str(o)


def _clean(o: Any):
    """Replace NaN/inf by None recursively (strict JSON)."""
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def envelope(kind: str, *, experiment_id: str | None = None, config: dict | None = None,
             provenance: Iterable[str] = (), result_kind: str = "out_of_sample", extra: dict | None = None) -> dict:
    cfg = json.dumps(config or {}, sort_keys=True, default=_default)
    return {
        "schema": f"bec.{kind}", "schema_version": SCHEMA_VERSION,
        "generated_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "package_version": __version__, "model_version": MODEL_VERSION, "git_commit": _git_commit(),
        "experiment_id": experiment_id, "config": config or {},
        "config_sha256": hashlib.sha256(cfg.encode()).hexdigest(),
        "data_provenance": [PROVENANCE[p] | {"key": p} for p in provenance],
        "result_kind": result_kind, **(extra or {}),
    }


def write_json(path: str | Path, kind: str, payload: Any, **meta) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = envelope(kind, **meta)
    doc["payload"] = payload
    text = json.dumps(_clean(json.loads(json.dumps(doc, default=_default))), indent=1, allow_nan=False)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def write_csv(path: str | Path, kind: str, rows: list[dict], **meta) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols: list[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if (isinstance(v, float) and not np.isfinite(v)) else v) for k, v in r.items()})
    doc = envelope(kind, **meta)
    doc["columns"] = cols
    doc["rows"] = len(rows)
    path.with_suffix(".meta.json").write_text(json.dumps(_clean(json.loads(json.dumps(doc, default=_default))), indent=1) + "\n",
                                              encoding="utf-8")
    return path
