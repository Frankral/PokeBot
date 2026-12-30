---
title: Bot Pokemon IA
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
ai-source-code: src/
---

# Bot Pokémon IA

Un bot qui apprend à jouer aux combats Pokémon par **apprentissage par renforcement**, sur
[Pokémon Showdown](https://pokemonshowdown.com), au format `gen9randombattle`.

Il utilise PPO avec masque d'actions (`MaskablePPO`) : à chaque tour, il observe le combat
(258 valeurs) et choisit une attaque ou un changement de Pokémon parmi les actions légales.

## Membres du groupe

| Matricule | Nom et prénom(s)                 |
| --------- | -------------------------------- |
| 2818      | RAHARIMALALA Jeanne Elalie Rosia |
| 2838      | RAKOTONAIVO Faniloniaina Andy    |
| 2890      | RALAIVAO Ambinintsoa Francky     |

<p align="center">
  <a href="https://pokebot-1-6kbk.onrender.com"><img src="https://img.shields.io/badge/%E2%96%B6%20Combattre%20le%20bot-e3463b?style=for-the-badge" alt="Combattre le bot" height="44"></a>
  &nbsp;
  <a href="https://pokebot-4b7p.onrender.com"><img src="https://img.shields.io/badge/Tester%20l'API-0071e3?style=for-the-badge" alt="Tester l'API" height="44"></a>
  <a href="https://huggingface.co/Frankral/pokeBot"><img src="https://img.shields.io/badge/Hugging%20Face-ffd21e?style=for-the-badge" alt="Hugging Face" height="44"></a>
</p>

**Envie de tester le bot ?** Cliquez sur « Combattre le bot » ; en cas de problème,
[contactez-nous](https://github.com/Frankral/PokeBot/issues).

## Pipeline du projet

![Pipeline : combats Showdown, entraînement PPO suivi par MLflow, modèle, API FastAPI, CI/CD GitHub, déploiement Render, évaluation](images/pipeline.png)

## Le modèle et son code

| Ce qu'on cherche                                   | Emplacement                                                                                                          |
| -------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| **Le modèle entraîné** (retenu : `rich_v4`)        | [`checkpoints/rich_v4.zip`](checkpoints/rich_v4.zip)                                                                 |
| Sa copie allégée pour l'API                        | [`api_render/model.npz`](api_render/model.npz)                                                                       |
| **Le code**, dans [`src/`](src/) :                 |                                                                                                                      |
| Création du réseau et entraînement (`MaskablePPO`) | [`src/train.py`](src/train.py)                                                                                       |
| Ce que le bot observe                              | [`src/observation.py`](src/observation.py) (`embed_battle`), [`src/features.py`](src/features.py) (`extra_features`) |
| Récompense et adversaires                          | [`src/env.py`](src/env.py) (`calc_reward`, `OPPONENTS`)                                                              |
| Choix d'une action en combat                       | [`src/play.py`](src/play.py) (`think`)                                                                               |
| Évaluation                                         | [`src/evaluate.py`](src/evaluate.py)                                                                                 |

## Essayer le bot

- **[Combattre le bot](https://pokebot-1-6kbk.onrender.com)** : notre serveur Showdown. Choisissez
  un pseudo (_Choose name_) et le combat contre `PokeBot` démarre tout seul. Le premier chargement
  peut prendre une à deux minutes. Détails dans [`render-showdown/`](render-showdown/).
- **[Tester l'API](https://pokebot-4b7p.onrender.com)** : des situations d'exemple à soumettre au
  modèle, et la documentation sur [`/docs`](https://pokebot-4b7p.onrender.com/docs).

## Fonctionnalités

- **Entraînement progressif** contre un joueur aléatoire, un joueur « dégâts maximum », un joueur
  heuristique, puis contre ses anciennes versions, avec suivi des courbes dans MLflow.
- **Évaluation** du taux de victoire sur des séries de combats.
- **Jeu contre un humain** : on défie le bot, qui écrit dans le chat, après chaque tour, les
  actions qu'il envisageait et son estimation de la situation.
- **API web** légère (FastAPI et NumPy) avec une page de démonstration à partir de situations
  tirées de vrais combats.

## Résultats

Taux de victoire du modèle le plus abouti, moyenne de deux séries de 500 combats :

| Adversaire                                    | Victoires |
| --------------------------------------------- | --------- |
| Joueur « dégâts maximum »                     | 74 %      |
| Joueur heuristique (`SimpleHeuristicsPlayer`) | 61,5 %    |

Il n'a pas été mesuré contre des joueurs humains.

## Méthode d'entraînement

Le bot apprend en jouant. À chaque tour, il observe le combat, choisit une action et reçoit des
points : victoire +10, défaite -10, K.O. ±2, points de vie ±1. L'algorithme **PPO** ajuste peu à
peu un petit réseau de neurones (deux couches de 128) pour rendre plus probables les actions qui
rapportent des points. Le masque d'actions interdit les coups impossibles.

L'apprentissage se fait par **paliers**, face à des adversaires de plus en plus forts. Chaque
étape reprend ce qui a été appris à la précédente.

## Les modèles

`rich` désigne la version du bot à **observation enrichie** (258 valeurs : dégâts estimés, types,
boosts, banc, météo...). Le numéro est l'étape d'entraînement, pas une méthode différente.

| Modèle    | Étape                             | Adversaire     | Décisions (total) | vs dégâts max | vs heuristique |
| --------- | --------------------------------- | -------------- | ----------------- | ------------- | -------------- |
| `rich_v1` | 1. Les bases                      | aléatoire      | 100 000           | non mesuré    | non mesuré     |
| `rich_v2` | 2. Résister aux attaques          | dégâts maximum | 500 000           | 68 %          | 54 %           |
| `rich_v3` | 3. Jouer plus finement            | heuristique    | 900 000           | 68,5 %        | 59,5 %         |
| `rich_v4` | 4. Consolider (**modèle retenu**) | heuristique    | 1 300 000         | 74 %          | 61,5 %         |

Les scores sont des moyennes de deux séries de 500 combats. Les étapes 3 et 4 utilisent un taux
d'apprentissage plus faible (0,0001 au lieu de 0,0003), pour des ajustements plus prudents.

- **Joueur aléatoire** : choisit n'importe quelle action.
- **Dégâts maximum** : choisit toujours l'attaque la plus puissante contre la cible.
- **Heuristique** : suit des règles écrites à la main, et sait notamment changer de Pokémon.

Une première version, nommée `ppo_v1` à `ppo_v3`, n'observait que 37 valeurs. Sa meilleure
mesure (`ppo_v2`) était de 59 % contre dégâts maximum et 45 % contre l'heuristique.

### Courbes d'entraînement (MLflow)

Les quatre étapes, les unes à la suite des autres.

![Taux de victoire sur les 100 derniers combats](images/mlflow_win_rate_100.png)

![Récompense moyenne par combat](images/mlflow_ep_rew_mean.png)

La chute entre deux courbes vient du passage à un adversaire plus fort.

## Technologies

Python, PyTorch, Stable-Baselines3 et sb3-contrib, poke-env, Gymnasium, MLflow, FastAPI, Gradio,
GitHub Actions.

## Organisation

| Chemin                            | Contenu                                               |
| --------------------------------- | ----------------------------------------------------- |
| `src/env.py`, `src/features.py`   | environnement, observation, récompense et adversaires |
| `src/train.py`, `src/evaluate.py` | entraînement et évaluation                            |
| `src/play.py`                     | le bot en combat (serveur local ou officiel)          |
| `api_render/`                     | API et page de démonstration                          |
| `showdown/`                       | plugin de chat pour un serveur Showdown local         |
| `tests/`                          | tests automatiques                                    |

## Essayer l'API

```bash
pip install -r api_render/requirements.txt
uvicorn api_render.main:app --port 8011
```

Puis ouvrir http://localhost:8011 (page de démonstration) ou http://localhost:8011/docs.

## Limites

- Pas de téracristallisation.
- Pas de mémoire des tours précédents.
- Les talents et les objets sont peu pris en compte.
- Il reste parfois en combat malgré un désavantage de type.
