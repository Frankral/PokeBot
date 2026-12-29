"""Chargement du modèle (fichier local ou Hugging Face Hub) et prédiction."""

import os
from functools import lru_cache

import numpy as np
from sb3_contrib import MaskablePPO

from src.env import BASE_OBS_SIZE, N_ACTIONS, OBS_SIZE


@lru_cache(maxsize=1)
def load_model():
    path = os.environ.get("MODEL_PATH")
    if not path:
        repo_id = os.environ.get("HF_REPO_ID")
        if repo_id:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(repo_id=repo_id, filename=os.environ.get("HF_FILENAME", "ppo_v1.zip"))
        else:
            path = "checkpoints/ppo_v1.zip"
    return MaskablePPO.load(path, device="cpu")


def predict(observation, mask=None) -> int:
    obs = np.asarray(observation, dtype=np.float32)
    if obs.shape not in ((OBS_SIZE,), (BASE_OBS_SIZE,)):
        raise ValueError(
            f"L'observation doit contenir {OBS_SIZE} valeurs ({BASE_OBS_SIZE} pour un ancien modèle), "
            f"reçu {obs.size}."
        )
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != (N_ACTIONS,) or not mask.any():
            raise ValueError(f"action_mask : {N_ACTIONS} valeurs dont au moins une vraie.")
    model = load_model()
    size = model.observation_space.shape[0]
    if obs.size != size:
        raise ValueError(f"Le modèle chargé attend {size} valeurs, reçu {obs.size}.")
    action, _ = model.predict(obs, action_masks=mask, deterministic=True)
    return int(action)
