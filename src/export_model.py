"""Exporte les poids d'un modèle vers un petit fichier NumPy pour l'API Render.

    python -m src.export_model --model checkpoints/ppo_v1.zip
"""

import argparse

import numpy as np
from sb3_contrib import MaskablePPO


def export(model, output: str) -> None:
    policy = model.policy
    layers = {
        "policy_0": policy.mlp_extractor.policy_net[0],
        "policy_1": policy.mlp_extractor.policy_net[2],
        "value_0": policy.mlp_extractor.value_net[0],
        "value_1": policy.mlp_extractor.value_net[2],
        "action": policy.action_net,
        "critic": policy.value_net,
    }
    weights = {}
    for name, module in layers.items():
        weights[f"{name}.weight"] = module.weight.detach().cpu().numpy()
        weights[f"{name}.bias"] = module.bias.detach().cpu().numpy()
    np.savez_compressed(output, **weights)


def main():
    parser = argparse.ArgumentParser(description="Exporte le modèle pour Render")
    parser.add_argument("--model", default="checkpoints/ppo_v1.zip")
    parser.add_argument("--output", default="api_render/model.npz")
    args = parser.parse_args()

    export(MaskablePPO.load(args.model, device="cpu"), args.output)
    print(f"Modèle exporté : {args.output}")


if __name__ == "__main__":
    main()
