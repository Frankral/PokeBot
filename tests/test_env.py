"""Tests sans serveur Showdown ni modèle entraîné."""

from types import SimpleNamespace

import gymnasium as gym
import pytest
from fastapi.testclient import TestClient
from poke_env.battle import Battle, Move, Pokemon
from sb3_contrib import MaskablePPO

from src.api import app
from src.env import (
    BASE_OBS_SIZE,
    N_ACTIONS,
    OBS_HIGH,
    OBS_LOW,
    OBS_SIZE,
    action_mask,
    embed_battle,
    type_multiplier,
)
from src.features import EXTRA_SIZE, MOVE_FEATURES, extra_features
from src.play import describe, think


class SpacesOnlyEnv(gym.Env):
    """Juste les dimensions, pour créer un modèle sans serveur."""

    observation_space = gym.spaces.Box(OBS_LOW, OBS_HIGH, shape=(OBS_SIZE,))
    action_space = gym.spaces.Discrete(N_ACTIONS)


@pytest.fixture
def battle():
    return Battle("battle-gen9randombattle-1", "bot", logger=None, gen=9)


def test_observation_shape(battle):
    assert embed_battle(battle).shape == (OBS_SIZE,)


def test_action_mask_never_empty(battle):
    mask = action_mask(battle)
    assert mask.shape == (N_ACTIONS,)
    assert mask.any()


def test_type_multiplier():
    charizard = Pokemon(gen=9, species="charizard")
    assert type_multiplier(charizard, Move("rockslide", gen=9)) == 4.0
    assert type_multiplier(charizard, Move("earthquake", gen=9)) == 0.0


def test_play_describes_choice(battle):
    # Modèle non entraîné : on vérifie seulement le calcul et le texte affiché
    model = MaskablePPO("MlpPolicy", SpacesOnlyEnv(), device="cpu")
    action, probs, value = think(model, battle)
    assert 0 <= action < N_ACTIONS
    assert sum(probs) == pytest.approx(1.0)
    text = describe(action, probs, value, battle)
    assert "J'ai choisi" in text
    assert len(text) < 300


def make_mon(species, moves):
    mon = Pokemon(gen=9, species=species)
    mon.moves.update({m: Move(m, gen=9) for m in moves})
    return mon


def test_observation_in_a_real_situation():
    me = make_mon("garchomp", ["earthquake", "swordsdance", "stealthrock", "dragonclaw"])
    bench = make_mon("rotomwash", ["hydropump", "voltswitch"])
    opp = make_mon("heatran", ["magmastorm"])
    opp.set_hp_status("100/100")
    situation = SimpleNamespace(
        active_pokemon=me,
        opponent_active_pokemon=opp,
        available_moves=list(me.moves.values()),
        available_switches=[bench],
        team={"a": me, "b": bench},
        opponent_team={"c": opp},
        side_conditions={},
        opponent_side_conditions={},
        weather={},
        fields={},
        turn=3,
        trapped=False,
        force_switch=False,
    )
    obs = embed_battle(situation)
    assert obs.shape == (OBS_SIZE,)
    earthquake = obs[BASE_OBS_SIZE : BASE_OBS_SIZE + MOVE_FEATURES]
    claw = obs[BASE_OBS_SIZE + 3 * MOVE_FEATURES : BASE_OBS_SIZE + 4 * MOVE_FEATURES]
    assert earthquake[0] > claw[0] > 0  # Séisme est bien plus fort contre Heatran
    assert earthquake[1] == 1.0  # et le met KO
    assert len(extra_features(situation)) == EXTRA_SIZE


def test_health():
    response = TestClient(app).get("/")
    assert response.status_code == 200
    assert response.json()["observation_size"] == OBS_SIZE


def test_predict_rejects_bad_size():
    response = TestClient(app).post("/predict", json={"observation": [1.0, 0.5]})
    assert response.status_code == 422
