"""The command line and the API reproduce the terminal's template numbers from the repository alone: the shipped SEC
history (templates/data), the committed population priors (results/priors) and the templates' seed."""
import json

import pytest

from bec import cli
from bec.forecast.templates import ROOT, TEMPLATE_SEED, template_configs

STORED = json.loads((ROOT / "web" / "data" / "templates.json").read_text(encoding="utf-8"))["payload"]["companies"]


def _simulate(capsys, ticker: str, expectations: list[dict], *flags: str) -> list[float]:
    cli.main(["simulate", ticker, "--json", *flags, "--expect", *[f"{e['measure']}={e['value']!r}" for e in expectations]])
    out = capsys.readouterr().out.strip().splitlines()
    return [e["p_above"] for e in json.loads(out[-1])["expectations"]]


def test_cli_reproduces_every_probability_the_terminal_shows(capsys):
    assert set(STORED) == set(template_configs())
    for t, c in STORED.items():
        assert c["scenarios"]["seed"] == TEMPLATE_SEED and c["scenarios"]["n"] == 20000
        exps = c["scenarios"]["expectations"]
        got = _simulate(capsys, t, exps)
        for p, e in zip(got, exps):
            assert p == pytest.approx(e["p_above"], abs=1e-3), (t, e["measure"])
    # the population priors matter: FTAI's short history leans on them (0.35 against 0.49 without)
    ftai = STORED["FTAI"]["scenarios"]["expectations"]
    assert abs(_simulate(capsys, "FTAI", ftai[:1], "--default-priors")[0] - ftai[0]["p_above"]) > 0.05


def test_api_simulates_the_terminal_model():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from bec.api.app import app
    exp = STORED["FTAI"]["scenarios"]["expectations"][0]
    r = TestClient(app).post("/simulate", json={"ticker": "FTAI", "n": 20000,
                                                "expectations": [{"measure": exp["measure"], "value": exp["value"]}]})
    assert r.status_code == 200
    assert r.json()["expectations"][0]["p_above"] == pytest.approx(exp["p_above"], abs=0.01)
