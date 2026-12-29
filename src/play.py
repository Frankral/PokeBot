"""Défie le bot depuis le client Showdown et lis sa « réflexion » dans le chat.

    python -m src.play --model checkpoints/ppo_v1.zip
    python -m src.play --model checkpoints/ppo_v1.zip --quiet   # sans affichage dans le chat
    python -m src.play --official --username MonBot             # serveur officiel
"""

import argparse
import asyncio
import os

import numpy as np
import torch
from poke_env import (
    AccountConfiguration,
    LocalhostServerConfiguration,
    ShowdownServerConfiguration,
)
from poke_env.environment import SinglesEnv
from poke_env.player import Player
from sb3_contrib import MaskablePPO

from src.env import BATTLE_FORMAT, action_mask, embed_battle, fit_obs


def action_label(action: int, battle) -> str:
    """Nom lisible d'une action, avec la même correspondance que SinglesEnv."""
    if action < 6:
        team = list(battle.team.values())
        return f"switch {team[action].species}" if action < len(team) else "?"
    moves = list(battle.active_pokemon.moves.values())[:4] if battle.active_pokemon else []
    available = battle.available_moves
    # Attaque imposée (recharge, lutte...) : elle remplace les 4 attaques habituelles
    if len(available) == 1 and available[0].id not in [m.id for m in moves]:
        moves = available
    index = action - 6
    return moves[index].id if index < len(moves) else "?"


def think(model, battle):
    """Retourne (action, probabilités des actions, estimation du critique)."""
    mask = action_mask(battle)
    obs, _ = model.policy.obs_to_tensor(fit_obs(embed_battle(battle), model))
    with torch.no_grad():
        probs = model.policy.get_distribution(obs, action_masks=mask).distribution.probs[0]
        value = model.policy.predict_values(obs).item()
    return int(probs.argmax()), probs.tolist(), value


def describe(action: int, probs, value: float, battle, top: int = 3) -> str:
    if value > 1:
        mood = "favorable"
    elif value < -1:
        mood = "défavorable"
    else:
        mood = "équilibrée"
    ranked = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    choices = " | ".join(
        f"{action_label(i, battle)} {probs[i]:.0%}" for i in ranked[:top] if probs[i] > 0.005
    )
    return f"Situation {value:+.1f} ({mood}). {choices}. J'ai choisi {action_label(action, battle)}."


class TrainedPlayer(Player):
    def __init__(self, model, show_thoughts: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.model = model
        self.show_thoughts = show_thoughts
        # Raisonnement en attente par combat : publié seulement une fois le tour joué,
        # pour que l'adversaire ne connaisse pas le choix à l'avance
        self.pending = {}

    async def send_pending(self, battle_tag: str):
        text = self.pending.pop(battle_tag, None)
        if text:
            await self.ps_client.send_message(text, battle_tag)

    async def choose_move(self, battle):
        # Une nouvelle décision est demandée : la précédente a donc été jouée
        await self.send_pending(battle.battle_tag)
        action, probs, value = think(self.model, battle)
        if self.show_thoughts:
            text = describe(action, probs, value, battle)
            self.pending[battle.battle_tag] = f"Tour {battle.turn} : {text}"
        return SinglesEnv.action_to_order(np.int64(action), battle, strict=False)

    async def _handle_battle_message(self, split_messages):
        # Dernier tour : envoyer avant que poke-env ne quitte la salle à la fin du combat
        if any(len(m) > 1 and m[1] in ("win", "tie") for m in split_messages):
            await self.send_pending(split_messages[0][0].lstrip(">"))
        await super()._handle_battle_message(split_messages)


async def play(args):
    model = MaskablePPO.load(args.model, device="cpu")
    if args.official:
        server, url = ShowdownServerConfiguration, "https://play.pokemonshowdown.com"
        password = os.environ.get("SHOWDOWN_PASSWORD")
    else:
        server, url = LocalhostServerConfiguration, "http://localhost:8000"
        password = None
    player = TrainedPlayer(
        model,
        show_thoughts=not args.quiet,
        account_configuration=AccountConfiguration(args.username, password),
        server_configuration=server,
        battle_format=BATTLE_FORMAT,
    )
    print(f"Ouvre {url} et défie « {args.username} » en [Gen 9] Random Battle.")
    print("Ctrl+C pour arrêter.")
    await player.accept_challenges(None, args.battles)
    print(f"Terminé : {player.n_won_battles} victoire(s) du bot sur {player.n_finished_battles}.")


def main():
    parser = argparse.ArgumentParser(description="Joue contre le bot")
    parser.add_argument("--model", default="checkpoints/ppo_v1.zip")
    parser.add_argument("--username", help="pseudo du bot (obligatoire avec --official)")
    parser.add_argument("--official", action="store_true", help="serveur officiel de Showdown")
    parser.add_argument("--battles", type=int, default=10, help="nombre de défis acceptés")
    parser.add_argument("--quiet", action="store_true", help="ne rien écrire dans le chat")
    args = parser.parse_args()
    if args.official and not (args.username and os.environ.get("SHOWDOWN_PASSWORD")):
        parser.error("--official demande --username et la variable SHOWDOWN_PASSWORD")
    args.username = args.username or "PokeBot"
    try:
        asyncio.run(play(args))
    except KeyboardInterrupt:
        print("Arrêt.")


if __name__ == "__main__":
    main()
