import hashlib

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient
from sklearn.dummy import DummyClassifier

from crop_recommendation_tp import reference
from crop_recommendation_tp.config import load_config
from crop_recommendation_tp.data import split_dataset
from crop_recommendation_tp.new_year import cultures
from crop_recommendation_tp.promote import (
    find_candidate_run_id,
    get_champion,
    promote_candidate,
)
from crop_recommendation_tp.promote import main as promote_main
from crop_recommendation_tp.tracking import setup_mlflow
from crop_recommendation_tp.train import build_model


def log_candidate(config, score):
    """Enregistre un run candidat avec un modèle minimal et retourne son run_id."""
    setup_mlflow(config)
    model = DummyClassifier().fit([[0], [1]], [0, 1])
    with mlflow.start_run() as run:
        mlflow.set_tag("stage", "candidate")
        if score is not None:
            mlflow.log_metric("cv_f1_macro_mean", score)
        mlflow.sklearn.log_model(model, name="model")
    return run.info.run_id


def test_find_candidate_without_experiment(config):
    assert find_candidate_run_id(MlflowClient(), config) is None


def test_find_candidate_returns_latest(config):
    log_candidate(config, 0.90)
    latest = log_candidate(config, 0.95)
    assert find_candidate_run_id(MlflowClient(), config) == latest


def test_get_champion_without_alias(config):
    setup_mlflow(config)
    assert get_champion(MlflowClient(), config) is None


def test_promote_candidate_sets_champion(config):
    run_id = log_candidate(config, 0.95)
    client = MlflowClient()
    version = promote_candidate(client, config, run_id)
    champion = get_champion(client, config)
    assert champion.version == version.version
    assert champion.run_id == run_id


@pytest.fixture
def run_promote(config, monkeypatch, capsys):
    """Exécute promote.main avec la configuration de test et retourne son affichage."""
    monkeypatch.setattr("crop_recommendation_tp.promote.load_config", lambda: config)

    def run():
        promote_main()
        return capsys.readouterr().out

    return run


def test_main_without_candidate(run_promote):
    assert "Aucun run candidat" in run_promote()


def test_main_promotes_first_candidate(config, run_promote):
    run_id = log_candidate(config, 0.90)
    assert "promue champion" in run_promote()
    assert get_champion(MlflowClient(), config).run_id == run_id


def test_main_keeps_better_champion(config, run_promote):
    champion_id = log_candidate(config, 0.95)
    run_promote()
    log_candidate(config, 0.90)
    assert "non promu" in run_promote()
    assert get_champion(MlflowClient(), config).run_id == champion_id


def test_main_promotes_better_candidate(config, run_promote):
    log_candidate(config, 0.90)
    run_promote()
    better_id = log_candidate(config, 0.95)
    assert "promue champion" in run_promote()
    assert get_champion(MlflowClient(), config).run_id == better_id


def test_main_detects_candidate_already_champion(config, run_promote):
    log_candidate(config, 0.90)
    run_promote()
    assert "déjà le champion" in run_promote()


def test_main_rejects_candidate_without_metric(config, run_promote):
    log_candidate(config, None)
    assert "n'a pas la métrique" in run_promote()
    assert get_champion(MlflowClient(), config) is None


def test_main_replaces_champion_without_metric(config, run_promote):
    old_id = log_candidate(config, None)
    promote_candidate(MlflowClient(), config, old_id)
    new_id = log_candidate(config, 0.90)
    assert "promue champion" in run_promote()
    assert get_champion(MlflowClient(), config).run_id == new_id


# --- Étape 17 : un candidat entraîné sur de nouvelles données ---


def parcelles(seed: int = 0, n: int = 60) -> pd.DataFrame:
    """Quatre cultures fabriquées, chacune reconnaissable à une mesure ; le riz à 180-300 mm de pluie."""
    rng = np.random.default_rng(seed)
    cultures = []
    for label in ["rice", "maize", "apple", "banana"]:
        df = pd.DataFrame(
            {
                "N": rng.integers(20, 40, n),
                "P": rng.integers(20, 40, n),
                "K": rng.integers(20, 40, n),
                "temperature": rng.uniform(20, 30, n),
                "humidity": rng.uniform(60, 80, n),
                "ph": rng.uniform(6, 7, n),
                "rainfall": rng.uniform(60, 110, n),
                "label": label,
            }
        )
        if label == "rice":
            df["rainfall"] = rng.uniform(180, 300, n)
        elif label == "apple":
            df["K"] = rng.integers(190, 205, n)
        elif label == "banana":
            df["N"] = rng.integers(90, 110, n)
        cultures.append(df)
    return pd.concat(cultures, ignore_index=True)


@pytest.fixture
def versions(config, monkeypatch, tmp_path):
    """Trois versions des données, rangées dans un cache DVC temporaire : les parcelles d'origine,
    l'année « cultures » (concept drift) et les mêmes parcelles complétées par de nouvelles."""
    monkeypatch.setattr(reference, "DVC_CACHE", tmp_path / "cache")
    projet = load_config()
    config["tuning"] = projet["tuning"]

    def store(df: pd.DataFrame) -> str:
        content = df.to_csv(index=False).encode()
        md5 = hashlib.md5(content).hexdigest()
        path = reference.DVC_CACHE / "files" / "md5" / md5[:2] / md5[2:]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return md5

    original = parcelles()
    season = cultures(original, projet["dataset"]["target"], rng=None)
    more = pd.concat([original, parcelles(seed=1, n=20)], ignore_index=True)
    return projet, store(original), store(season), store(more)


def log_trained(config, projet, md5, score, params):
    """Enregistre un vrai run candidat : modèle entraîné sur la version md5, config.yaml, data_md5."""
    run_config = {**projet, "model": {"params": params}}
    X_train, _, y_train, _ = split_dataset(reference.read_data_version(md5), run_config)
    model = build_model(run_config).fit(X_train, y_train)
    setup_mlflow(config)
    with mlflow.start_run() as run:
        mlflow.set_tags({"stage": "candidate", "data_md5": md5})
        mlflow.log_metric("cv_f1_macro_mean", score)
        mlflow.log_dict(run_config, "config.yaml")
        mlflow.sklearn.log_model(
            model, name="model", skops_trusted_types=["sklearn.tree._tree.Tree"]
        )
    return run.info.run_id


FORET = {"n_estimators": 20, "max_depth": None}


def test_new_data_promotes_candidate_despite_lower_cv_score(
    config, versions, run_promote
):
    projet, original, season, _ = versions
    log_trained(config, projet, original, 0.99, FORET)
    run_promote()
    # Score de validation croisée plus bas, mais calculé sur d'autres données : il n'est pas comparé
    new_id = log_trained(config, projet, season, 0.50, FORET)
    out = run_promote()
    assert "lignes que le champion n'a jamais vues" in out
    assert "promue champion" in out
    assert get_champion(MlflowClient(), config).run_id == new_id


def test_new_data_keeps_champion_against_weak_candidate(config, versions, run_promote):
    projet, original, _, more = versions
    champion_id = log_trained(config, projet, original, 0.50, FORET)
    run_promote()
    # Nouvelles parcelles, même réalité : le champion reste bon sur elles. Une seule souche
    # (profondeur 1) ne sépare que deux groupes sur quatre cultures : elle ne doit pas passer,
    # malgré un score annoncé plus haut.
    log_trained(config, projet, more, 0.99, {"n_estimators": 1, "max_depth": 1})
    assert "non promu" in run_promote()
    assert get_champion(MlflowClient(), config).run_id == champion_id


def test_new_data_missing_from_cache(config, versions, run_promote):
    projet, original, season, _ = versions
    champion_id = log_trained(config, projet, original, 0.99, FORET)
    run_promote()
    log_trained(config, projet, season, 0.99, FORET)
    for path in reference.DVC_CACHE.rglob(f"{original[2:]}"):
        path.unlink()
    assert "absentes du cache DVC" in run_promote()
    assert get_champion(MlflowClient(), config).run_id == champion_id
