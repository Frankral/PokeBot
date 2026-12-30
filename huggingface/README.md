---
language: fr
library_name: stable-baselines3
pipeline_tag: reinforcement-learning
tags:
  - reinforcement-learning
  - stable-baselines3
  - pokemon-showdown
---

# Bot Pokémon IA (MaskablePPO)

Un projet étudiant : un bot qui apprend à jouer aux combats Pokémon sur
[Pokémon Showdown](https://pokemonshowdown.com), au format `gen9randombattle` (équipes aléatoires).

- **Code** : https://github.com/Frankral/PokeBot
- **Démonstration en ligne** : https://pokebot-4b7p.onrender.com
- **Combattre le bot** : https://pokebot-1-6kbk.onrender.com

## Comment il apprend

À chaque tour, le bot observe le combat, choisit une action (une des 4 attaques ou un changement
de Pokémon) et reçoit des points : victoire +10, défaite -10, K.O. ±2, points de vie ±1.
L'algorithme **PPO** ajuste peu à peu un réseau de neurones pour rendre plus probables les actions
qui rapportent. Un **masque** interdit les coups impossibles.

L'apprentissage se fait par paliers, face à des adversaires de plus en plus forts :

- **Aléatoire** : joue n'importe quoi.
- **Dégâts maximum** : choisit toujours l'attaque la plus puissante contre la cible.
- **Heuristique** : suit des règles écrites à la main, et sait changer de Pokémon.
- **Self-play** : affronte ses anciennes versions.

## Les versions

Il y a deux familles. `ppo_*` voit **37 valeurs** (PV, attaques, types). `rich_*` en voit **258** :
dégâts estimés, précision, priorité, boosts, statuts, vitesse, banc, pièges, météo, terrain.
Le numéro indique l'étape : chaque version reprend la précédente.

| Fichier | Adversaire d'entraînement | Décisions (total) | vs dégâts max | vs heuristique |
|---|---|---|---|---|
| `ppo_v1.zip` | aléatoire | 100 000 | non mesuré | non mesuré |
| `ppo_v2.zip` | dégâts maximum | 400 000 | 59 % | 45 % |
| `ppo_v3.zip` | self-play, essai interrompu | 405 000 | non mesuré | non mesuré |
| `rich_v1.zip` | aléatoire (repart de zéro) | 100 000 | non mesuré | non mesuré |
| `rich_v2.zip` | dégâts maximum | 500 000 | 68 % | 54 % |
| `rich_v3.zip` | heuristique | 900 000 | 68,5 % | 59,5 % |
| **`rich_v4.zip`** (retenu) | heuristique | 1 300 000 | **74 %** | **61,5 %** |
| `rich_v4_ent.zip` | heuristique, avec bonus d'exploration | 1 450 000 | non mesuré | non mesuré |

`ppo_v2` est mesuré sur 500 combats par adversaire, les versions `rich_v2` à `rich_v4` sur deux
séries de 500. Les scores « non mesuré » n'ont pas fait l'objet d'une évaluation.

- **`ppo_v1`** : premier modèle, il apprend surtout à attaquer.
- **`ppo_v2`** : meilleur modèle avec l'observation simple.
- **`ppo_v3`** : presque identique à `ppo_v2` (très peu d'entraînement en plus).
- **`rich_v1`** : mêmes bases que `ppo_v1`, avec l'observation enrichie.
- **`rich_v2`** : montre l'apport de l'observation (+9 points face à `ppo_v2`, avec aussi plus
  d'entraînement et un réseau plus grand).
- **`rich_v3`** : progresse contre l'heuristique, avec un taux d'apprentissage plus faible.
- **`rich_v4`** : la version utilisée dans la démonstration.
- **`rich_v4_ent`** : essai pour encourager le bot à changer plus souvent de Pokémon.

## Courbes d'entraînement (`rich_v1` à `rich_v4`)

![Taux de victoire](images/mlflow_win_rate_100.png)

![Récompense moyenne](images/mlflow_ep_rew_mean.png)

## Utiliser un modèle

```python
from huggingface_hub import hf_hub_download
from sb3_contrib import MaskablePPO

path = hf_hub_download("IDENTIFIANT_DU_DEPOT", "rich_v4.zip")
model = MaskablePPO.load(path, device="cpu")
```

L'observation se calcule avec le code du dépôt GitHub (`src/observation.py`).

## Limites

- Jamais mesuré contre des joueurs humains.
- Pas de téracristallisation ni de mémoire des tours précédents.
- Les talents et les objets sont peu pris en compte.
- Il reste parfois en combat malgré un désavantage de type.
