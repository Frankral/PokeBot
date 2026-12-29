"""Mesure le taux de victoire d'un modèle.

    python -m src.evaluate --model checkpoints/ppo_v1.zip --battles 100
"""

import argparse

from sb3_contrib import MaskablePPO

from src.env import OPPONENTS, fit_obs, make_env


def evaluate(model, opponent: str, battles: int) -> float:
    env = make_env(opponent)
    wins = 0
    try:
        for _ in range(battles):
            obs, _ = env.reset()
            done = False
            info = {}
            while not done:
                action, _ = model.predict(
                    fit_obs(obs, model), action_masks=env.action_masks(), deterministic=True
                )
                obs, _, terminated, truncated, info = env.step(action)
                done = terminated or truncated
            wins += info["won"]
    finally:
        env.close()
    return wins / battles


def main():
    parser = argparse.ArgumentParser(description="Évalue le bot")
    parser.add_argument("--model", default="checkpoints/ppo_v1.zip")
    parser.add_argument("--battles", type=int, default=100)
    parser.add_argument("--opponents", nargs="+", choices=list(OPPONENTS), default=["random", "maxdamage"])
    args = parser.parse_args()

    model = MaskablePPO.load(args.model, device="cpu")
    for name in args.opponents:
        rate = evaluate(model, name, args.battles)
        print(f"Contre {name:<10} : {rate:.0%} de victoires sur {args.battles} combats")


if __name__ == "__main__":
    main()
