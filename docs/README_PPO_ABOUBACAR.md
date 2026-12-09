# PPO sur Atari Breakout — Aboubacar Bah

## Objectif

Implémentation d'un agent de reinforcement learning utilisant
**Proximal Policy Optimization (PPO)** pour apprendre à jouer
à Atari Breakout.

Ce travail constitue une contribution individuelle au projet
WorldModelsForRL.

## Architecture

L'agent utilise une architecture **Actor-Critic** :

- Un CNN partagé extrait les caractéristiques des observations.
- L'Actor produit une distribution de probabilités sur les actions.
- Le Critic prédit la valeur d'un état.

Les observations sont des images 84 × 84 en niveaux de gris,
avec un empilement de quatre images successives.

## Méthode d'apprentissage

L'algorithme PPO utilise notamment :

- Generalized Advantage Estimation (GAE) ;
- une fonction objectif de politique avec clipping ;
- une perte de valeur pour entraîner le Critic ;
- un bonus d'entropie ;
- une optimisation Adam avec learning rate décroissant.

## Hyperparamètres

| Paramètre | Valeur |
|---|---:|
| Environnements parallèles | 4 |
| Pas par environnement et par rollout | 128 |
| Taille du batch | 512 |
| Taille des minibatches | 128 |
| Époques PPO | 4 |
| Learning rate initial | 0.00025 |
| Gamma | 0.99 |
| Lambda GAE | 0.95 |
| PPO clip coefficient | 0.1 |
| Coefficient d'entropie | 0.01 |
| Coefficient de valeur | 0.5 |
| Maximum gradient norm | 0.5 |
| Total des pas réalisés | 5 000 192 |

## Résultats de l'entraînement

**5 000 192 pas d'environnement réalisés.**

À la fin de l'expérience, le score moyen glissant sur
les 100 dernières parties d'entraînement atteint
environ **126,51 points**.

Il s'agit d'une mesure collectée pendant l'entraînement,
et non d'une évaluation indépendante de la politique.

Les courbes d'entraînement et les vidéos de démonstration
ont été conservées séparément du dépôt Git.

## Collecte du dataset RGB Breakout

Un dataset de **1 000 000 de transitions** a été collecté
à partir de trois checkpoints de l'agent PPO :

| Checkpoint | Transitions |
|---|---:|
| Initial (0 step) | 200 000 |
| Intermédiaire (2 000 384 steps) | 300 000 |
| Final (5 000 192 steps) | 500 000 |

Les observations sont enregistrées en **RGB 84 × 84 × 3**
dans des fichiers `.npz` compressés, avec les actions,
les récompenses et les informations de fin d'épisode.

Les images sont conservées dans l'ordre chronologique.
Les exemples d'entraînement avec quatre frames en entrée
et une frame cible seront construits au chargement du dataset.

### Scripts de collecte

- `dataset/collect_dataset_v3_rgb.py` : collecte des transitions RGB.
- `dataset/verify_dataset_v3_rgb.py` : vérification des segments enregistrés.
- `dataset/run_rgb_million.py` : orchestration de la collecte d'un million
  de transitions.

Le dataset est stocké sur Google Drive et n'est pas inclus
dans le dépôt Git.

## Organisation du code

- `ppo/agent_ppo.py` : architecture CNN Actor-Critic.
- `ppo/train_ppo_v2.py` : algorithme et entraînement PPO.
- `ppo/eval_ppo.py` : évaluation et enregistrement des vidéos.
- `ppo/lancer_entrainement.py` : lancement de l'expérience.
- `env.py` : construction de l'environnement Atari.
- `atari_wrappers.py` : prétraitement des observations.

## Limites et prochaines étapes

- Réaliser une évaluation indépendante sur plusieurs épisodes.
- Comparer les performances de différents checkpoints.
- Étudier la reproductibilité sur plusieurs graines.
- Comparer PPO avec d'autres algorithmes de RL.

## Références

- Schulman et al., *Proximal Policy Optimization Algorithms*, 2017.
- CleanRL, implémentation PPO Atari :
  https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari.py
