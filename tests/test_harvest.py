import pandas as pd

from crop_recommendation_tp.harvest import apply_season


def parcelles() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "rainfall": [200.0, 229.9, 230.0, 260.0, 100.0],
            "label": ["rice", "rice", "rice", "rice", "maize"],
        }
    )


def test_apply_season_changes_dry_rice_only():
    season, n = apply_season(parcelles(), "label")
    assert n == 2
    assert season["label"].tolist() == ["maize", "maize", "rice", "rice", "maize"]


def test_apply_season_keeps_input_unchanged():
    df = parcelles()
    apply_season(df, "label")
    assert df["label"].tolist() == ["rice", "rice", "rice", "rice", "maize"]


def test_apply_season_twice_changes_nothing():
    season, _ = apply_season(parcelles(), "label")
    _, n = apply_season(season, "label")
    assert n == 0
