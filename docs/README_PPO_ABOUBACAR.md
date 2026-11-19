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

### Courbe d'apprentissage

![Évolution des scores](../results/plots/scores_5M.png)

### Policy loss

![Policy loss](../results/plots/policy_loss_5M.png)

### Value loss

![Value loss](../results/plots/value_loss_5M.png)

### Divergence KL approximative

![KL approximative](../results/plots/approx_kl_5M.png)

Les pertes mesurent le comportement de l'optimisation
et ne doivent pas être assimilées directement au score.

## Vidéos : évolution de l'agent

| Étape | Pas d'entraînement | Démonstration |
|---|---:|---|
| Initialisation | 0 | [Voir la vidéo](../results/videos/01_debut_0_steps.mp4) |
| Intermédiaire | 2 000 384 | [Voir la vidéo](../results/videos/02_intermediaire_2M_steps.mp4) |
| Finale | 5 000 192 | [Voir la vidéo](../results/videos/03_final_5M_steps.mp4) |

Ces vidéos illustrent qualitativement le comportement de
l'agent. Une comparaison statistique exige plusieurs
épisodes d'évaluation suivant le même protocole.

## Organisation du code

- `agent_ppo.py` : architecture CNN Actor-Critic.
- `train_ppo_v2.py` : algorithme et entraînement PPO.
- `eval_ppo.py` : évaluation et enregistrement des vidéos.
- `lancer_entrainement.py` : lancement de l'expérience.
- `env.py` : construction de l'environnement Atari.
- `atari_wrappers.py` : prétraitement des observations.
- `results/plots/` : graphiques de l'expérience.
- `results/videos/` : démonstrations vidéo.

## Limites et prochaines étapes

- Réaliser une évaluation indépendante sur plusieurs épisodes.
- Comparer les performances de différents checkpoints.
- Étudier la reproductibilité sur plusieurs graines.
- Comparer PPO avec d'autres algorithmes de RL.

## Références

- Schulman et al., *Proximal Policy Optimization Algorithms*, 2017.
- CleanRL, implémentation PPO Atari :
  https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari.py
