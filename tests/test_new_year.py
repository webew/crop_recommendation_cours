import pandas as pd
import pytest

from crop_recommendation_tp.new_year import SCENARIOS, simulate_year

SCHEMA = {
    "columns": {
        "temperature": {"dtype": "float", "min": -50, "max": 60},
        "humidity": {"dtype": "float", "min": 0, "max": 100},
        "ph": {"dtype": "float", "min": 0, "max": 14},
        "rainfall": {"dtype": "float", "min": 0},
        "label": {"dtype": "str"},
    }
}


def parcelles() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "temperature": [20.0, 25.0, 30.0, 22.0, 24.0],
            "humidity": [80.0, 100.0, 60.0, 70.0, 65.0],
            "ph": [6.5, 7.0, 5.5, 6.0, 6.2],
            "rainfall": [200.0, 229.9, 230.0, 260.0, 100.0],
            "label": ["rice", "rice", "rice", "rice", "maize"],
        }
    )


def test_chaude_ajoute_deux_degres_seulement():
    df = parcelles()
    year = simulate_year(df, "chaude", "label", SCHEMA)
    assert (year["temperature"] == df["temperature"] + 2).all()
    pd.testing.assert_frame_equal(
        year.drop(columns="temperature"), df.drop(columns="temperature")
    )


def test_seche_retire_trente_pour_cent_de_pluie():
    df = parcelles()
    year = simulate_year(df, "seche", "label", SCHEMA)
    assert year["rainfall"].tolist() == pytest.approx((df["rainfall"] * 0.7).tolist())
    assert year["label"].tolist() == df["label"].tolist()


def test_cultures_change_le_riz_sous_230_mm_seulement():
    year = simulate_year(parcelles(), "cultures", "label", SCHEMA)
    assert year["label"].tolist() == ["maize", "maize", "rice", "rice", "maize"]
    pd.testing.assert_frame_equal(
        year.drop(columns="label"), parcelles().drop(columns="label")
    )


def test_normale_varie_peu_et_reste_dans_les_bornes():
    df = parcelles()
    year = simulate_year(df, "normale", "label", SCHEMA)
    # une autre année, donc un autre fichier, mais des mesures proches
    assert not year["temperature"].equals(df["temperature"])
    assert (year["temperature"] - df["temperature"]).abs().max() < 2
    # 100 % d'humidité, plus 1 % : ramené à 100
    assert year["humidity"].max() <= 100
    assert year["label"].tolist() == df["label"].tolist()


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_l_annee_1_n_est_pas_modifiee(scenario):
    df = parcelles()
    simulate_year(df, scenario, "label", SCHEMA)
    pd.testing.assert_frame_equal(df, parcelles())


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_meme_scenario_meme_annee(scenario):
    # Relancée, la commande repart de l'année 1 : elle donne la même année 2, sans cumuler
    first = simulate_year(parcelles(), scenario, "label", SCHEMA)
    pd.testing.assert_frame_equal(
        first, simulate_year(parcelles(), scenario, "label", SCHEMA)
    )
