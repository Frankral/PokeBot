# Showdown + bot sur Render

Un seul service contient un serveur Pokémon Showdown et le bot `PokeBot`.
Comme le bot joue sur ce serveur, le blocage des hébergeurs par le serveur officiel ne s'applique pas.

## Créer le service

Sur Render : **New → Web Service**, ce dépôt, puis :

| Réglage | Valeur |
|---|---|
| Language / Runtime | `Docker` |
| Root Directory | (vide) |
| Dockerfile Path | `render-showdown/Dockerfile` |
| Instance Type | `Free` |

Aucune variable d'environnement ni mot de passe n'est nécessaire.

## Jouer

1. Ouvrir l'adresse `https://NOM.onrender.com` : elle redirige vers le client Showdown relié à ce serveur.
2. Choisir un pseudo libre (*Choose name*), différent de ceux des comptes officiels.
3. *Find a user* → `PokeBot` → *Challenge*, format **[Gen 9] Random Battle**.

## Limites

- Le service s'endort après 15 minutes sans trafic : le premier chargement prend une à deux minutes.
- Comptes, classement et replays ne sont pas conservés entre deux redémarrages.
- Le serveur est public et les pseudos n'ont pas de mot de passe : partager l'adresse avec prudence.
- Un seul serveur, pour quelques joueurs à la fois : la mémoire gratuite (512 Mo) est limitée.
