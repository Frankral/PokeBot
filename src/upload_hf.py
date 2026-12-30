"""Publie les modèles sur Hugging Face Hub (variables HF_TOKEN et HF_REPO_ID).

    python -m src.upload_hf --all --dry-run     # affiche ce qui serait envoyé
    python -m src.upload_hf --all               # toutes les versions + la page d'explication
    python -m src.upload_hf --model checkpoints/rich_v4.zip --name rich_v4.zip
"""

import argparse
import os
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

CARD = Path("huggingface/README.md")


def versions() -> list:
    """Les modèles finaux : ni les sauvegardes intermédiaires (_steps), ni les essais."""
    return sorted(
        p
        for p in Path("checkpoints").glob("*.zip")
        if not p.stem.endswith("_steps") and not p.stem.startswith("essai")
    )


def all_files(repo_id: str) -> dict:
    """{chemin sur le Hub : contenu ou fichier local}"""
    card = CARD.read_text(encoding="utf-8").replace("IDENTIFIANT_DU_DEPOT", repo_id)
    files = {"README.md": card.encode("utf-8")}
    files.update({p.name: str(p) for p in versions()})
    files.update({f"images/{p.name}": str(p) for p in sorted(Path("images").glob("*.png"))})
    return files


def main():
    parser = argparse.ArgumentParser(description="Publie sur Hugging Face")
    parser.add_argument("--all", action="store_true", help="toutes les versions et la page")
    parser.add_argument("--dry-run", action="store_true", help="avec --all : ne rien envoyer")
    parser.add_argument("--model", default="checkpoints/rich_v4.zip")
    parser.add_argument("--name", help="nom du fichier sur le Hub (par défaut : celui du modèle)")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN")
    repo_id = os.environ.get("HF_REPO_ID")
    if args.all and args.dry_run:
        print("\n".join(all_files(repo_id or "pseudo/depot")))
        return
    if not token or not repo_id:
        raise SystemExit("Définis les variables d'environnement HF_TOKEN et HF_REPO_ID.")

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", exist_ok=True)
    if args.all:
        operations = [
            CommitOperationAdd(path_in_repo=name, path_or_fileobj=content)
            for name, content in all_files(repo_id).items()
        ]
        api.create_commit(repo_id, operations, commit_message="Toutes les versions du bot")
    else:
        api.upload_file(
            path_or_fileobj=args.model,
            path_in_repo=args.name or Path(args.model).name,
            repo_id=repo_id,
        )
    print(f"Publié sur https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
