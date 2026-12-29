"""API FastAPI : uvicorn src.api:app --reload --port 8001"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.env import N_ACTIONS, OBS_SIZE
from src.model import predict

app = FastAPI(title="Pokémon RL Bot API")


class BattleState(BaseModel):
    observation: list[float]
    action_mask: list[bool] | None = None


@app.get("/")
def health_check():
    return {"status": "ok", "observation_size": OBS_SIZE, "n_actions": N_ACTIONS}


@app.post("/predict")
def predict_action(state: BattleState):
    try:
        action = predict(state.observation, state.action_mask)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=503, detail=f"Modèle indisponible : {error}") from error
    kind = "switch" if action < 6 else "move"
    return {"action_id": action, "type": kind, "index": action if action < 6 else action - 6}
