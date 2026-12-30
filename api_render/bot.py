"""Bot connecté à Showdown depuis l'API (sans PyTorch).

Variables d'environnement : BOT_USERNAME et SHOWDOWN_PASSWORD (serveur officiel),
ou BOT_SERVER=local pour un Showdown sur localhost:8000.
"""

import asyncio
import os

import numpy as np
from poke_env import (
    AccountConfiguration,
    LocalhostServerConfiguration,
    ShowdownServerConfiguration,
)

from src.chat import ChatPlayer
from src.observation import BATTLE_FORMAT, action_mask, embed_battle


class NumpyPlayer(ChatPlayer):
    def __init__(self, think, size: int, **kwargs):
        super().__init__(**kwargs)
        self.think, self.size = think, size

    def decide(self, battle):
        probs, value = self.think(embed_battle(battle)[: self.size], action_mask(battle))
        return int(np.argmax(probs)), probs.tolist(), value


def settings():
    """(pseudo, mot de passe, serveur), ou None si le bot n'est pas configuré."""
    name = os.environ.get("BOT_USERNAME")
    password = os.environ.get("SHOWDOWN_PASSWORD")
    if not name:
        return None
    if os.environ.get("BOT_SERVER") == "local":
        return name, None, LocalhostServerConfiguration
    return (name, password, ShowdownServerConfiguration) if password else None


def start(think, size: int):
    """Connecte le bot et accepte les défis en tâche de fond. Retourne (joueur, tâche)."""
    name, password, server = settings()
    player = NumpyPlayer(
        think,
        size,
        account_configuration=AccountConfiguration(name, password),
        server_configuration=server,
        battle_format=BATTLE_FORMAT,
    )
    task = asyncio.create_task(player.accept_challenges(None, 1_000_000))
    return player, task
