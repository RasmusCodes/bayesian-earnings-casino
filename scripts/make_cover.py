"""Cover image for the project page (docs/figures/cover.png): the headline finding in two panels, from the
aggregate results only. Left: calibration of the EPS-beat model on the test years. Right: expected vs realised
announcement returns by decile of the probabilistic forecast."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
S1, S2, MUTED = "#2a78d6", "#eb6834", "#898781"


def main() -> None:
    beat = json.loads((ROOT / "results/beat/eps_beat.json").read_text())["payload"]["periods"]["test"]
    dec = json.loads((ROOT / "results/decision/decision.json").read_text())["payload"]["deciles"]
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e1e0d9", "axes.edgecolor": "#c3c2b7", "font.family": "sans-serif"})
    fig, ax = plt.subplots(1, 2, figsize=(12, 6.3), dpi=100)
    for m, c, lab in (("B1", MUTED, "pooled base rate"), ("B4", S1, "Bayesian model (HMC)")):
        rt = beat[m]["reliability_table"]
        ax[0].plot([r["p_mean"] for r in rt], [r["obs_rate"] for r in rt], "o-", color=c, lw=2.5, ms=7, label=lab)
    ax[0].plot([0.35, 1], [0.35, 1], ls="--", color="#c3c2b7", lw=1.5)
    ax[0].set(xlim=(0.35, 1), ylim=(0.35, 1), xlabel="forecast probability of beating EPS consensus",
              ylabel="observed share that beat")
    ax[0].set_title("Beats are predictable (test 2019-2025)", loc="left", fontsize=14)
    ax[0].legend(frameon=False, loc="upper left")
    x = [d["decile"] + 1 for d in dec]
    ax[1].bar([v - 0.2 for v in x], [d["mean_expected"] * 100 for d in dec], width=0.4, color=S1, label="expected")
    ax[1].bar([v + 0.2 for v in x], [d["mean_realised"] * 100 for d in dec], width=0.4, color=S2, label="realised")
    ax[1].axhline(0, color="#c3c2b7", lw=1)
    ax[1].set(xlabel="decile of expected announcement return", ylabel="2-day return vs S&P 500 (%)", xticks=x)
    ax[1].set_title("...but the market has priced them", loc="left", fontsize=14)
    ax[1].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    out = ROOT / "docs" / "figures" / "cover.png"
    fig.savefig(out, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
