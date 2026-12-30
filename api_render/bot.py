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
    ServerConfiguration,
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
        port = os.environ.get("SHOWDOWN_PORT", "8000")
        url = f"ws://localhost:{port}/showdown/websocket"
        return name, None, ServerConfiguration(url, LocalhostServerConfiguration.authentication_url)
    return (name, password, ShowdownServerConfiguration) if password else None


def watch_errors(player, state: dict):
    """Garde la raison d'un refus de Showdown, pour l'afficher dans /bot/status."""
    original = player.ps_client._handle_message

    async def handle(message):
        parts = message.split("\n")[0].split("|")
        if len(parts) > 2 and parts[1] in ("nametaken", "popup"):
            state["error"] = " ".join(parts[2:])[:300]
            print("Showdown a répondu :", state["error"], flush=True)
        await original(message)

    player.ps_client._handle_message = handle


async def run(think, size: int, state: dict):
    """Connecte le bot, accepte les défis, et recommence si la connexion échoue."""
    name, password, server = settings()
    delay = 60
    while True:
        player = NumpyPlayer(
            think,
            size,
            account_configuration=AccountConfiguration(name, password),
            server_configuration=server,
            battle_format=BATTLE_FORMAT,
            # Serveur personnel : plusieurs joueurs à la fois, et le chronomètre
            # ferme les combats abandonnés
            max_concurrent_battles=5 if server.websocket_url.startswith("ws://localhost") else 1,
            start_timer_on_battle_start=server.websocket_url.startswith("ws://localhost"),
        )
        watch_errors(player, state)
        state["player"] = player
        challenges = asyncio.create_task(player.accept_challenges(None, 1_000_000))
        try:
            await asyncio.sleep(30)
            while player.ps_client.logged_in.is_set() and not challenges.done():
                state["error"], delay = None, 60
                await asyncio.sleep(30)
        finally:
            challenges.cancel()
            await player.ps_client.stop_listening()
        state["error"] = state.get("error") or "connexion non confirmée par Showdown"
        if "locked" in state["error"]:
            # Adresse bloquée par Showdown : insister ne servirait à rien et serait abusif
            print(f"Connexion refusée par Showdown, abandon : {state['error']}", flush=True)
            return
        print(f"Bot non connecté ({state['error']}), nouvel essai dans {delay} s", flush=True)
        await asyncio.sleep(delay)
        delay = min(delay * 2, 1800)  # attentes de plus en plus longues pour ne pas insister
