"""Environnement Gymnasium / poke-env : récompense et adversaires (observation : observation.py)."""

import glob
import os
import random

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from poke_env import AccountConfiguration
from poke_env.environment import SingleAgentWrapper, SinglesEnv
from poke_env.player import Player, RandomPlayer, SimpleHeuristicsPlayer
from sb3_contrib import MaskablePPO

from src.observation import (
    BASE_OBS_SIZE,
    BATTLE_FORMAT,
    N_ACTIONS,
    OBS_HIGH,
    OBS_LOW,
    OBS_SIZE,
    action_mask,
    embed_battle,
    type_multiplier,
)

__all__ = [
    "BASE_OBS_SIZE",
    "BATTLE_FORMAT",
    "N_ACTIONS",
    "OBS_HIGH",
    "OBS_LOW",
    "OBS_SIZE",
    "OPPONENTS",
    "action_mask",
    "embed_battle",
    "fit_obs",
    "make_env",
    "type_multiplier",
]


def fit_obs(obs, model):
    """Tronque l'observation à la taille attendue : les anciens modèles restent utilisables."""
    return obs[: model.observation_space.shape[0]]


class PokemonEnv(SinglesEnv):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.observation_spaces = {
            agent: spaces.Box(OBS_LOW, OBS_HIGH, shape=(OBS_SIZE,), dtype=np.float32)
            for agent in self.possible_agents
        }

    def embed_battle(self, battle):
        return embed_battle(battle)

    def calc_reward(self, battle) -> float:
        # Victoire +10 / défaite -10, KO +-2, PV +-1 par Pokémon complet
        return self.reward_computing_helper(
            battle, fainted_value=2.0, hp_value=1.0, victory_value=10.0
        )


class MaxDamagePlayer(Player):
    """Choisit toujours l'attaque aux dégâts estimés les plus élevés."""

    def choose_move(self, battle):
        if not battle.available_moves:
            return self.choose_random_move(battle)
        me, opp = battle.active_pokemon, battle.opponent_active_pokemon

        def score(move):
            stab = 1.5 if me and move.type in me.types else 1.0
            return move.base_power * stab * type_multiplier(opp, move)

        return self.create_order(max(battle.available_moves, key=score))


class CheckpointPlayer(Player):
    """Self-play : joue avec un ancien checkpoint tiré au hasard à chaque combat."""

    def __init__(self, checkpoint_dir="checkpoints", **kwargs):
        super().__init__(**kwargs)
        self.paths = glob.glob(os.path.join(checkpoint_dir, "*.zip"))
        if not self.paths:
            raise FileNotFoundError(
                f"Aucun checkpoint dans '{checkpoint_dir}' : entraîne d'abord contre random/maxdamage."
            )
        self._cache = {}
        self._battle_tag = None
        self._model = None

    def choose_move(self, battle):
        if battle.battle_tag != self._battle_tag:
            self._battle_tag = battle.battle_tag
            path = random.choice(self.paths)
            if path not in self._cache:
                self._cache[path] = MaskablePPO.load(path, device="cpu")
            self._model = self._cache[path]
        obs = fit_obs(embed_battle(battle), self._model)
        action, _ = self._model.predict(obs, action_masks=action_mask(battle))
        return SinglesEnv.action_to_order(np.int64(action), battle, strict=False)


OPPONENTS = {
    "random": RandomPlayer,
    "maxdamage": MaxDamagePlayer,
    "heuristic": SimpleHeuristicsPlayer,
    "self": CheckpointPlayer,
}


class BattleGymEnv(gym.Env):
    """Vue mono-agent compatible Stable-Baselines3, avec masque d'actions."""

    def __init__(self, env: SingleAgentWrapper):
        self.env = env
        self.observation_space = spaces.Box(OBS_LOW, OBS_HIGH, shape=(OBS_SIZE,), dtype=np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        obs, _ = self.env.reset(seed=seed, options=options)
        return obs["observation"], {}

    def step(self, action):
        obs, reward, terminated, truncated, _ = self.env.step(np.int64(action))
        info = {}
        if terminated or truncated:
            info["won"] = bool(self.env.env.battle1.won)
        return obs["observation"], float(reward), terminated, truncated, info

    def action_masks(self) -> np.ndarray:
        return action_mask(self.env.env.battle1)

    def close(self):
        # close() abandonne le combat en cours ; wait=False évite un blocage
        self.env.env.close(wait=False)


def make_env(opponent: str = "random") -> BattleGymEnv:
    """Crée un environnement. Nécessite Showdown sur localhost:8000."""
    env = PokemonEnv(battle_format=BATTLE_FORMAT, log_level=40, strict=False)
    player = OPPONENTS[opponent](
        account_configuration=AccountConfiguration.generate("Opp", rand=True),
        battle_format=BATTLE_FORMAT,
        log_level=40,
        start_listening=False,
    )
    return BattleGymEnv(SingleAgentWrapper(env, player))
