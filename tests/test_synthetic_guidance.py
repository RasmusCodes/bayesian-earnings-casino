"""The no-credentials mode for sections I and J: synthetic guidance revisions with planted answers."""
from __future__ import annotations

import numpy as np
import pytest

from bec import cli
from bec.data.synthetic import add_guidance, synthetic_panel
from bec.research import guidance_models as GM
from bec.research.demo import guidance_demo


def test_add_guidance_plants_revisions_the_research_code_reads():
    ev, _ = synthetic_panel(n_companies=60, n_quarters=40, seed=3)
    out, truth = add_guidance(ev, seed=3)
    d = GM.revision_sample(out)
    assert set(d.ticker) <= set(out.ticker[out.fy_eps_guide_mid.notna()])
    assert d.ticker.nunique() == truth["guiding_companies"] and len(d) == 40 * truth["guiding_companies"]
    P = d[["true_p_lower", "true_p_maintain", "true_p_raise"]].to_numpy()
    assert np.allclose(P.sum(axis=1), 1.0) and (P > 0).all()
    assert np.abs(d.guide_change[d.y != 1]).min() > GM.THRESHOLD and (d.guide_change[d.y == 1] == 0).all()
    assert out.loc[out.fy_eps_guide_mid.isna(), "true_p_raise"].isna().all()
    # the realised shares follow the planted probabilities
    for k, c in enumerate(GM.CLASSES):
        assert abs(np.mean(d.y == k) - P[:, k].mean()) < 0.03
    with pytest.raises(ValueError):
        add_guidance(ev, market="clueless")


def test_guidance_demo_recovers_the_planted_answers_in_a_market_that_prices_what_it_knows():
    r = guidance_demo(companies=150, seed=5, n_boot=300)
    ll = r["test_log_loss"]
    assert ll["truth"] < ll["G5 logistic"] < ll["G1 pooled"] < ll["G0 uniform"]
    truth, timid = r["pricing"]["truth"], r["pricing"]["truth, timid"]
    assert truth["b_e"]["lo"] < 0.0 < truth["b_e"]["hi"]                       # planted b_e = 0
    assert abs(truth["b_u"]["estimate"] - 2.0) < 0.3                           # planted b_u = 2
    assert abs(timid["slope"]["estimate"] - 2.0) < 0.3                         # weight 0.5 on the truth: slope 2
    assert timid["b_e"]["hi"] < 0.0                                            # b_e negative, nothing mispriced ...
    assert timid["gap"]["lo"] < 0.0 < timid["gap"]["hi"]                       # ... and the calibration check says so


def test_guidance_demo_naive_market_gives_b_e_equal_to_b_u():
    r = guidance_demo(companies=150, seed=6, market="naive", n_boot=300)
    truth = r["pricing"]["truth"]
    assert truth["b_e"]["lo"] < 2.0 < truth["b_e"]["hi"] and truth["b_e"]["lo"] > 0.0
    assert truth["gap"]["lo"] > 0.0


def test_cli_synthetic_demo_prints_every_part(capsys):
    cli.main(["synthetic-demo", "--companies", "80", "--seed", "2"])
    out = capsys.readouterr().out
    assert "known beat probabilities" in out and "guidance revisions (section I)" in out
    assert "how prices react (section E)" in out and "do the forecasts improve decisions? (section F)" in out
    assert "only its unpredictable part" in out
    assert "is the predictable part priced? (section J)" in out and "truth, timid" in out
