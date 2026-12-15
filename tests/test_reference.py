import hashlib

import pandas as pd
import pytest

from crop_recommendation_tp import reference
from crop_recommendation_tp.reference import is_versioned, read_data_version


@pytest.fixture
def cache(monkeypatch, tmp_path):
    """Un cache DVC temporaire ; store y range un tableau sous son empreinte, comme dvc add."""
    monkeypatch.setattr(reference, "DVC_CACHE", tmp_path / "cache")

    def store(df: pd.DataFrame) -> str:
        content = df.to_csv(index=False).encode()
        md5 = hashlib.md5(content).hexdigest()
        path = reference.DVC_CACHE / "files" / "md5" / md5[:2] / md5[2:]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return md5

    return store


def test_read_data_version_retrouve_les_donnees(cache):
    df = pd.DataFrame({"temperature": [20.87974371, 25.0], "label": ["rice", "maize"]})
    pd.testing.assert_frame_equal(read_data_version(cache(df)), df)


def test_read_data_version_absente_du_cache(cache):
    with pytest.raises(FileNotFoundError, match="absentes du cache DVC"):
        read_data_version("5e743dd4cf49f84d23a904cd51c9b5b8")


def test_is_versioned():
    assert is_versioned("5e743dd4cf49f84d23a904cd51c9b5b8")
    # fichier modifié, pas enregistré
    assert not is_versioned("5e743dd4cf49f84d23a904cd51c9b5b8-modified")
    assert not is_versioned("")  # run sans empreinte
