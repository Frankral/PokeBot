"""L'API NumPy doit prendre les mêmes décisions que le modèle d'origine."""

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sb3_contrib import MaskablePPO

from api_render import main as render
from src.env import N_ACTIONS, OBS_SIZE
from src.export_model import export
from src.play import think as original_think
from tests.test_env import SpacesOnlyEnv


def test_same_sizes():
    assert (render.OBS_SIZE, render.N_ACTIONS) == (OBS_SIZE, N_ACTIONS)


def test_web_page_and_examples():
    client = TestClient(render.app)
    assert "Bot Pokémon IA" in client.get("/").text
    assert client.get("/health").json()["status"] == "ok"
    examples = client.get("/examples").json()
    assert examples
    for example in examples:
        assert len(example["observation"]) == OBS_SIZE
        assert any(example["action_mask"])


def test_numpy_matches_original(tmp_path, monkeypatch):
    model = MaskablePPO("MlpPolicy", SpacesOnlyEnv(), device="cpu", seed=0)
    path = tmp_path / "model.npz"
    export(model, str(path))
    monkeypatch.setenv("MODEL_NPZ", str(path))
    render.load_weights.cache_clear()

    obs = np.random.default_rng(0).uniform(-1, 4, OBS_SIZE).astype(np.float32)
    probs, value = render.think(obs)
    with pytest.MonkeyPatch.context() as patch:
        # même observation et mêmes actions autorisées pour le modèle d'origine
        patch.setattr("src.play.embed_battle", lambda battle: obs)
        patch.setattr("src.play.action_mask", lambda battle: np.ones(N_ACTIONS, bool))
        _, expected_probs, expected_value = original_think(model, None)

    assert probs == pytest.approx(expected_probs, abs=1e-5)
    assert value == pytest.approx(expected_value, abs=1e-5)

    response = TestClient(render.app).post(
        "/predict",
        json={"observation": obs.tolist(), "action_mask": [False] * 6 + [True] * 4},
    )
    assert response.status_code == 200
    assert response.json()["action_id"] >= 6
    assert response.json()["reflexion"]["choix"]
    render.load_weights.cache_clear()
