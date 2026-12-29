"""Publie un modèle sur Hugging Face Hub (variables HF_TOKEN et HF_REPO_ID)."""

import argparse
import os

from huggingface_hub import HfApi


def main():
    parser = argparse.ArgumentParser(description="Publie le modèle sur Hugging Face")
    parser.add_argument("--model", default="checkpoints/ppo_v1.zip")
    parser.add_argument("--name", default="ppo_v1.zip", help="nom du fichier sur le Hub")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    repo_id = os.environ.get("HF_REPO_ID")
    if not token or not repo_id:
        raise SystemExit("Définis les variables d'environnement HF_TOKEN et HF_REPO_ID.")

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    api.upload_file(
        path_or_fileobj=args.model, path_in_repo=args.name, repo_id=repo_id, repo_type="model"
    )
    print(f"Modèle publié sur https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
