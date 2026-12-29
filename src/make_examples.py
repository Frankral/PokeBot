"""Enregistre de vraies situations de combat pour la page web de l'API (Showdown requis).

    python -m src.make_examples --model checkpoints/rich_v4.zip
"""

import argparse
import json

from sb3_contrib import MaskablePPO

from src.env import N_ACTIONS, make_env, type_multiplier
from src.play import action_label, think


def describe_mon(mon) -> dict:
    return {
        "nom": mon.species,
        "types": [t.name.lower() for t in mon.types if t],
        "pv": round(mon.current_hp_fraction * 100),
        "statut": mon.status.name.lower() if mon.status else None,
    }


def snapshot(battle, obs, mask) -> dict:
    return {
        "tour": battle.turn,
        "bot": describe_mon(battle.active_pokemon),
        "adversaire": describe_mon(battle.opponent_active_pokemon),
        "actions": [action_label(i, battle) if mask[i] else None for i in range(N_ACTIONS)],
        "observation": [round(float(x), 4) for x in obs],
        "action_mask": [bool(x) for x in mask],
    }


def main():
    parser = argparse.ArgumentParser(description="Exemples pour la page web de l'API")
    parser.add_argument("--model", default="checkpoints/rich_v4.zip")
    parser.add_argument("--output", default="api_render/examples.json")
    parser.add_argument("--count", type=int, default=6)
    args = parser.parse_args()

    model = MaskablePPO.load(args.model, device="cpu")
    env = make_env("heuristic")
    examples = []
    disadvantages = 0
    # Une situation par combat, en alternant tours désavantageux et tours ordinaires
    for _ in range(args.count * 10):
        if len(examples) >= args.count:
            break
        obs, _ = env.reset()
        done, found = False, False
        want_disadvantage = disadvantages < args.count // 2
        while not done:
            mask = env.action_masks()
            battle = env.env.env.battle1
            me, opp = battle.active_pokemon, battle.opponent_active_pokemon
            if not found and battle.turn >= 3 and me and opp and mask[:6].any() and mask[6:].any():
                bad = max(type_multiplier(me, t) for t in opp.types if t) >= 2
                if bad == want_disadvantage:
                    examples.append(snapshot(battle, obs, mask))
                    disadvantages += bad
                    found = True
            action, _, _ = think(model, battle)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
    env.close()

    with open(args.output, "w", encoding="utf-8") as file:
        json.dump(examples, file, ensure_ascii=False, separators=(",", ":"))
    print(f"{len(examples)} situations enregistrées dans {args.output}")


if __name__ == "__main__":
    main()
