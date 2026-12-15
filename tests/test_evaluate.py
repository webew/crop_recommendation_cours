import pandas as pd
import pytest

from crop_recommendation_tp import evaluate
from crop_recommendation_tp.evaluate import is_adequate, score_by_crop

REGLES = {"min_accuracy": 0.95, "min_crop_accuracy": 0.9}


def test_score_by_crop():
    y_true = pd.Series(["rice"] * 10 + ["maize"] * 10)
    y_pred = ["rice"] * 10 + ["rice"] * 3 + ["maize"] * 7  # 3 maïs pris pour du riz
    accuracy, by_crop = score_by_crop(y_true, y_pred)
    assert accuracy == pytest.approx(0.85)
    assert by_crop.index[0] == "maize"  # la culture la moins bien trouvée en tête
    assert by_crop.loc["maize", "exactitude"] == pytest.approx(0.7)
    assert by_crop.loc["maize", "parcelles"] == 10
    assert by_crop.loc["rice", "exactitude"] == 1.0


def test_adapte_si_tout_depasse_les_seuils():
    by_crop = pd.DataFrame({"exactitude": [0.96, 1.0]}, index=["rice", "maize"])
    assert is_adequate(0.98, by_crop, REGLES)


def test_inadapte_si_le_global_est_trop_bas():
    by_crop = pd.DataFrame({"exactitude": [0.92, 0.93]}, index=["rice", "maize"])
    assert not is_adequate(0.925, by_crop, REGLES)


def test_un_bon_score_global_peut_cacher_une_culture():
    # 98 % au global, mais le maïs n'est trouvé que 7 fois sur 10 : inadapté
    by_crop = pd.DataFrame({"exactitude": [0.7, 1.0]}, index=["maize", "apple"])
    assert not is_adequate(0.98, by_crop, REGLES)


def test_sans_champion_rien_a_evaluer(config, monkeypatch, capsys):
    config["evaluation"] = REGLES
    monkeypatch.setattr(evaluate, "load_config", lambda: config)
    evaluate.main()
    assert "Aucun champion" in capsys.readouterr().out
