"""Entraînement PPO (avec masque d'actions) + suivi MLflow local.

Exemples :
    python -m src.train --timesteps 100000
    python -m src.train --opponent maxdamage --resume checkpoints/ppo_v1.zip --name ppo_v2
"""

import argparse
import os
from collections import deque
from functools import partial

import mlflow
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from src.env import OBS_SIZE, OPPONENTS, make_env

CHECKPOINT_DIR = "checkpoints"


def build_env(opponent):
    return Monitor(make_env(opponent))


class MLflowCallback(BaseCallback):
    """Envoie la récompense moyenne et le taux de victoire à MLflow."""

    def __init__(self):
        super().__init__()
        self.wins = deque(maxlen=100)

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "won" in info:
                self.wins.append(info["won"])
        return True

    def _on_rollout_end(self) -> None:
        metrics = {}
        episodes = self.model.ep_info_buffer
        if episodes:
            metrics["ep_rew_mean"] = sum(e["r"] for e in episodes) / len(episodes)
            metrics["ep_len_mean"] = sum(e["l"] for e in episodes) / len(episodes)
        if self.wins:
            metrics["win_rate_100"] = sum(self.wins) / len(self.wins)
            print(f"[{self.num_timesteps}] victoires (100 derniers) : {metrics['win_rate_100']:.0%}")
        if metrics:
            mlflow.log_metrics(metrics, step=self.num_timesteps)


def main():
    parser = argparse.ArgumentParser(description="Entraîne le bot Pokémon")
    parser.add_argument("--timesteps", type=int, default=50_000)
    parser.add_argument("--opponent", choices=list(OPPONENTS), default="random")
    parser.add_argument("--name", default="ppo_v1", help="nom du modèle sauvegardé")
    parser.add_argument("--resume", help="checkpoint .zip à continuer")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--n-envs", type=int, default=1, help="combats en parallèle")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument(
        "--ent-coef",
        type=float,
        help="bonus d'exploration, ex. 0.01 (par défaut : 0, ou la valeur du modèle repris)",
    )
    args = parser.parse_args()

    if args.resume:
        size = MaskablePPO.load(args.resume, device="cpu").observation_space.shape[0]
        if size != OBS_SIZE:
            parser.error(
                f"{args.resume} utilise {size} observations au lieu de {OBS_SIZE} : "
                "il ne peut pas être repris, entraîne un nouveau modèle sans --resume."
            )

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("pokemon-rl-bot")

    factories = [partial(build_env, args.opponent) for _ in range(args.n_envs)]
    env = SubprocVecEnv(factories) if args.n_envs > 1 else DummyVecEnv(factories)

    if args.resume:
        overrides = {"learning_rate": args.learning_rate, "batch_size": args.batch_size}
        if args.ent_coef is not None:
            overrides["ent_coef"] = args.ent_coef
        model = MaskablePPO.load(args.resume, env=env, device=args.device, custom_objects=overrides)
    else:
        model = MaskablePPO(
            "MlpPolicy",
            env,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            n_steps=max(2048 // args.n_envs, 64),
            gamma=0.999,
            ent_coef=args.ent_coef or 0.0,
            # Réseau élargi (64 par défaut) pour l'observation détaillée
            policy_kwargs={"net_arch": [128, 128]},
            device=args.device,
            verbose=1,
        )

    checkpoints = CheckpointCallback(
        save_freq=max(25_000 // args.n_envs, 1),
        save_path=CHECKPOINT_DIR,
        name_prefix=args.name,
    )
    model_path = os.path.join(CHECKPOINT_DIR, args.name)

    with mlflow.start_run(run_name=args.name):
        mlflow.log_params(vars(args))
        try:
            model.learn(
                total_timesteps=args.timesteps,
                callback=[checkpoints, MLflowCallback()],
                reset_num_timesteps=not args.resume,
            )
        except KeyboardInterrupt:
            print("Interrompu : sauvegarde du modèle en cours...")
        finally:
            model.save(model_path)
            mlflow.log_artifact(f"{model_path}.zip")
            print(f"Modèle sauvegardé : {model_path}.zip")
    env.close()


if __name__ == "__main__":
    main()
