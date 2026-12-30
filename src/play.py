"""Défie le bot depuis le client Showdown et lis sa « réflexion » dans le chat.

    python -m src.play --model checkpoints/ppo_v1.zip
    python -m src.play --model checkpoints/ppo_v1.zip --quiet   # sans affichage dans le chat
    python -m src.play --official --username MonBot             # serveur officiel
"""

import argparse
import asyncio
import os

import torch
from poke_env import (
    AccountConfiguration,
    LocalhostServerConfiguration,
    ShowdownServerConfiguration,
)
from sb3_contrib import MaskablePPO

from src.chat import ChatPlayer, action_label, describe
from src.env import BATTLE_FORMAT, action_mask, embed_battle, fit_obs

__all__ = ["TrainedPlayer", "action_label", "describe", "think"]


def think(model, battle):
    """Retourne (action, probabilités des actions, estimation du critique)."""
    mask = action_mask(battle)
    obs, _ = model.policy.obs_to_tensor(fit_obs(embed_battle(battle), model))
    with torch.no_grad():
        probs = model.policy.get_distribution(obs, action_masks=mask).distribution.probs[0]
        value = model.policy.predict_values(obs).item()
    return int(probs.argmax()), probs.tolist(), value


class TrainedPlayer(ChatPlayer):
    def __init__(self, model, **kwargs):
        super().__init__(**kwargs)
        self.model = model

    def decide(self, battle):
        return think(self.model, battle)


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
