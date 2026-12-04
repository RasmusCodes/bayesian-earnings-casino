"""Exploratory follow-up to section I (not pre-registered): why does dropping the ordering (G5) beat the ordered
logit (G4)?

Fits the unordered multinomial logistic regression (G5's specification, C = 10, the validation choice) on the 2019
training window (S&P 500 updates announced before 2019-01-01, training data only) and reports, per feature, the
log-odds of *raise vs maintain* and of *lower vs maintain* per standard deviation. Proportional odds (G4) forces the
two to mirror each other: a feature that makes raises likelier must make cuts less likely. Also writes the training
shares of each outcome by dispersion quintile.

    python scripts/guidance_exploratory.py      ->  results/guidance/proportional_odds_check.json
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bec.export.writer import write_json  # noqa: E402
from bec.research import beat_models as BM  # noqa: E402
from bec.research import guidance_models as GM  # noqa: E402


def main() -> None:
    from sklearn.linear_model import LogisticRegression
    ev = pd.read_parquet(ROOT / "data" / "processed" / "events.parquet")
    ev = ev[ev.anndats >= "2003-01-01"].copy()
    d = GM.revision_sample(ev)
    counts = GM.company_counts3(d, 3.0)                  # G3 half-life chosen on validation (3 years)
    X = GM.feature_matrix(ev, d, GM.predict_g3(d, 3.0, counts))
    tr = (d.anndats < "2019-01-01").to_numpy() & X.g3_direction.notna().to_numpy() & d.sp500.to_numpy()
    Z, _ = BM._standardize(X[tr], X[tr])
    y = d.y.to_numpy()[tr]
    clf = LogisticRegression(C=10.0, max_iter=2000).fit(Z.to_numpy(), y)
    B = clf.coef_                                        # rows follow clf.classes_ = (0 lower, 1 maintain, 2 raise)
    rows = [{"feature": f, "raise_vs_maintain": float(B[2, j] - B[1, j]), "lower_vs_maintain": float(B[0, j] - B[1, j])}
            for j, f in enumerate(X.columns)]
    q = pd.qcut(X.disp[tr], 5, labels=False).to_numpy()
    disp = [{"quintile": int(k) + 1, "n": int((q == k).sum()),
             **{c: float(np.mean(y[q == k] == i)) for i, c in enumerate(GM.CLASSES)}} for k in range(5)]
    out = {"train_window": "S&P 500 updates announced before 2019-01-01", "n": int(tr.sum()), "C": 10.0,
           "coefficients_per_sd": rows, "shares_by_dispersion_quintile": disp,
           "reading": "proportional odds implies raise_vs_maintain and lower_vs_maintain of opposite sign"}
    write_json(ROOT / "results" / "guidance" / "proportional_odds_check.json", "guidance_proportional_odds_check", out,
               experiment_id="EXP-I-exploratory-ordering", provenance=["ibes", "crsp"], result_kind="in_sample",
               extra={"status": "exploratory, not pre-registered (run after the section I results)"})
    print(pd.DataFrame(rows).set_index("feature").round(3).to_string())


if __name__ == "__main__":
    main()
