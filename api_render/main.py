"""API légère pour Render : NumPy seulement (ni PyTorch, ni poke-env).

Le fichier model.npz est créé par : python -m src.export_model
"""

import asyncio
import json
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from pydantic import BaseModel, ConfigDict

# Doivent rester identiques à src/env.py (vérifié par les tests)
OBS_SIZE = 258
N_ACTIONS = 10
HERE = Path(__file__).parent


def load_examples() -> list:
    """Situations réelles créées par src/make_examples.py (liste vide si absentes)."""
    try:
        return json.loads((HERE / "examples.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


EXAMPLES = load_examples()
BOT = {"username": None, "player": None, "error": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Connecte le bot à Showdown au démarrage, si BOT_USERNAME est défini."""
    task = None
    if os.environ.get("BOT_USERNAME"):
        # Import ici : l'API seule n'a besoin ni de poke-env ni du dossier src/
        from api_render import bot

        if bot.settings():
            BOT["username"] = bot.settings()[0]
            task = asyncio.create_task(bot.run(think, input_size(load_weights()), BOT))
    yield
    if task:
        task.cancel()


app = FastAPI(title="Pokémon RL Bot API", lifespan=lifespan)


@app.get("/style.css", include_in_schema=False)
def style():
    return FileResponse(HERE / "style.css")


@app.get("/jouer", include_in_schema=False)
def play_page():
    # Serveur Showdown personnel : le combat contre PokeBot y démarre tout seul
    return RedirectResponse("https://pokebot-1-6kbk.onrender.com")


@app.get("/bot/status")
def bot_status():
    player = BOT["player"]
    return {
        "configured": BOT["username"] is not None,
        "connected": bool(player and player.ps_client.logged_in.is_set()),
        "username": BOT["username"],
        "error": BOT["error"],
    }


@lru_cache(maxsize=1)
def load_weights():
    path = os.environ.get("MODEL_NPZ") or Path(__file__).with_name("model.npz")
    with np.load(path) as data:
        return dict(data)


def layer(weights, name, x):
    return weights[f"{name}.weight"] @ x + weights[f"{name}.bias"]


def input_size(weights) -> int:
    return weights["policy_0.weight"].shape[1]


def think(observation, mask=None):
    """Retourne (probabilités des 10 actions, estimation du critique)."""
    weights = load_weights()
    obs = np.asarray(observation, dtype=np.float32)
    size = input_size(weights)
    if obs.shape != (size,):
        raise ValueError(f"L'observation doit contenir {size} valeurs, reçu {obs.size}.")
    mask = np.ones(N_ACTIONS, bool) if mask is None else np.asarray(mask, bool)
    if mask.shape != (N_ACTIONS,) or not mask.any():
        raise ValueError(f"action_mask : {N_ACTIONS} valeurs dont au moins une vraie.")

    hidden = {}
    for branch in ("policy", "value"):
        x = np.tanh(layer(weights, f"{branch}_0", obs))
        hidden[branch] = np.tanh(layer(weights, f"{branch}_1", x))

    logits = np.where(mask, layer(weights, "action", hidden["policy"]), -np.inf)
    exp = np.exp(logits - logits.max())
    value = layer(weights, "critic", hidden["value"])
    return exp / exp.sum(), float(value[0])


def action_name(action: int) -> str:
    return f"switch {action + 1}" if action < 6 else f"attaque {action - 5}"


class BattleState(BaseModel):
    # Pré-remplit « Try it out » sur /docs avec une vraie situation
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{k: e[k] for k in ("observation", "action_mask")} for e in EXAMPLES[:1]]
        }
    )

    observation: list[float]
    action_mask: list[bool] | None = None


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(HERE / "index.html")


@app.get("/examples")
def examples():
    return EXAMPLES


@app.get("/health")
def health_check():
    try:
        size = input_size(load_weights())
    except OSError:
        size = OBS_SIZE
    return {"status": "ok", "observation_size": size, "n_actions": N_ACTIONS}


@app.post("/predict")
def predict_action(state: BattleState):
    try:
        probs, value = think(state.observation, state.action_mask)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except OSError as error:
        raise HTTPException(status_code=503, detail=f"Modèle indisponible : {error}") from error

    action = int(probs.argmax())
    ranked = [int(i) for i in np.argsort(probs)[::-1][:3] if probs[i] > 0.005]
    return {
        "action_id": action,
        "type": "switch" if action < 6 else "move",
        "index": action if action < 6 else action - 6,
        "reflexion": {
            "situation": round(value, 2),
            "choix": [
                {"id": i, "action": action_name(i), "probabilite": round(float(probs[i]), 3)}
                for i in ranked
            ],
        },
    }
