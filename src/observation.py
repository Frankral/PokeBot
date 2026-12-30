"""Ce que le bot voit et peut faire. Sans PyTorch, pour pouvoir servir aussi sur Render."""

import numpy as np
from poke_env.environment import SinglesEnv

from src.features import EXTRA_SIZE, extra_features

BATTLE_FORMAT = "gen9randombattle"
# 0-5 : switch vers le Pokémon n de l'équipe ; 6-9 : attaque n (sans téracristal).
N_ACTIONS = 10
BASE_OBS_SIZE = 37  # observation des premiers modèles, toujours en tête du vecteur
OBS_SIZE = BASE_OBS_SIZE + EXTRA_SIZE
OBS_LOW, OBS_HIGH = -1.0, 4.0


def type_multiplier(target, type_or_move) -> float:
    if target is None:
        return 1.0
    return float(target.damage_multiplier(type_or_move))


def embed_battle(battle) -> np.ndarray:
    """Transforme l'état du combat en vecteur de OBS_SIZE nombres."""
    me, opp = battle.active_pokemon, battle.opponent_active_pokemon
    obs = [
        me.current_hp_fraction if me else 0.0,
        opp.current_hp_fraction if opp else 0.0,
    ]

    # 4 attaques : puissance, efficacité de type, STAB (-1 = indisponible)
    moves = list(me.moves.values())[:4] if me else []
    available = {m.id for m in battle.available_moves}
    for i in range(4):
        move = moves[i] if i < len(moves) else None
        if move is None or move.id not in available:
            obs += [-1.0, 1.0, 0.0]
            continue
        obs += [
            move.base_power / 100.0,
            type_multiplier(opp, move),
            1.0 if move.type in me.types else 0.0,
        ]

    # Pokémon encore en vie dans chaque équipe
    obs.append((6 - sum(m.fainted for m in battle.team.values())) / 6.0)
    obs.append((6 - sum(m.fainted for m in battle.opponent_team.values())) / 6.0)

    # Banc (même ordre que les actions de switch) : PV, menace subie, menace infligée
    team = list(battle.team.values())
    switchable = {m.base_species for m in battle.available_switches}
    for i in range(6):
        mon = team[i] if i < len(team) else None
        if mon is None or mon.base_species not in switchable:
            obs += [0.0, 1.0, 1.0]
            continue
        threat = max((type_multiplier(mon, t) for t in opp.types if t), default=1.0) if opp else 1.0
        offense = max((type_multiplier(opp, t) for t in mon.types if t), default=1.0)
        obs += [mon.current_hp_fraction, threat, offense]

    obs.append(1.0 if me and me.status else 0.0)
    obs.append(1.0 if opp and opp.status else 0.0)
    obs.append(1.0 if me and opp and me.base_stats["spe"] > opp.base_stats["spe"] else 0.0)

    obs += extra_features(battle)
    return np.clip(np.array(obs, dtype=np.float32), OBS_LOW, OBS_HIGH)


def action_mask(battle) -> np.ndarray:
    """1 = action légale. Au moins une action est toujours autorisée."""
    mask = np.array(SinglesEnv.get_action_mask(battle)[:N_ACTIONS], dtype=bool)
    if not mask.any():
        mask[:] = True
    return mask
