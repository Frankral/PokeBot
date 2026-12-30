"""Joueur qui commente ses choix dans le chat. Sans PyTorch : le calcul est fourni par decide()."""

import numpy as np
from poke_env.environment import SinglesEnv
from poke_env.player import Player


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


class ChatPlayer(Player):
    def __init__(self, show_thoughts: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.show_thoughts = show_thoughts
        # Raisonnement en attente par combat : publié seulement une fois le tour joué,
        # pour que l'adversaire ne connaisse pas le choix à l'avance
        self.pending = {}

    def decide(self, battle):
        """Retourne (action, probabilités des actions, estimation de la situation)."""
        raise NotImplementedError

    async def send_pending(self, battle_tag: str):
        text = self.pending.pop(battle_tag, None)
        if text:
            await self.ps_client.send_message(text, battle_tag)

    async def choose_move(self, battle):
        # Une nouvelle décision est demandée : la précédente a donc été jouée
        await self.send_pending(battle.battle_tag)
        action, probs, value = self.decide(battle)
        if self.show_thoughts:
            text = describe(action, probs, value, battle)
            self.pending[battle.battle_tag] = f"Tour {battle.turn} : {text}"
        return SinglesEnv.action_to_order(np.int64(action), battle, strict=False)

    async def _handle_battle_message(self, split_messages):
        # Dernier tour : envoyer avant que poke-env ne quitte la salle à la fin du combat
        if any(len(m) > 1 and m[1] in ("win", "tie") for m in split_messages):
            await self.send_pending(split_messages[0][0].lstrip(">"))
        await super()._handle_battle_message(split_messages)
