# Conditional Flow Matching sur MNIST

Prototype préliminaire du World Model Breakout : valider la génération conditionnelle avant de conditionner la dynamique sur quatre images RGB et une action. Cette expérience ne constitue pas encore le modèle Breakout.

## Méthode

Les images MNIST (60 000 images d'entraînement, 28 × 28) sont normalisées dans [-1, 1]. Pour un bruit gaussien `x0`, une image `x1` et un temps uniforme `t` dans [0, 1], on construit `xt = (1-t)*x0 + t*x1`. Le réseau prédit la vitesse `x1-x0`, avec une perte MSE. Le U-Net utilise un embedding sinusoïdal du temps, un embedding de classe, des blocs résiduels FiLM et de l'attention spatiale à 7 × 7. La génération intègre le champ de vitesse par Euler explicite (100 pas) à partir de bruit, sans accès aux images MNIST pendant l'inférence.

## Expérience

| Paramètre | Valeur |
|---|---|
| Époques | 30 |
| Batch size | 128 |
| Optimiseur | AdamW |
| Learning rate | 2e-4 |
| Weight decay | 1e-4 |
| Gradient clipping | 1.0 |
| Loss moyenne époque 1 | 0.335599 |
| Loss moyenne époque 30 | 0.150691 |

### Génération conditionnelle
![40 images](results/generated_samples.png)

### Trajectoires de génération
![Trajectoires](results/generation_trajectory.png)

### Diversité (classe 3)
![Diversité](results/generation_diversity.png)

### Perte d'entraînement
![Loss](results/training_loss.png)

Les figures proviennent du notebook expérimental original. Les chiffres sont généralement reconnaissables et variés, mais certains restent ambigus (notamment une génération conditionnée sur 3 ressemblant à un 8). La validation est qualitative : aucune mesure de précision de classe, de généralisation ou de mémorisation n'a été calculée. La baisse de la loss d'entraînement ne suffit pas à démontrer la généralisation.

## Exécution

Depuis la racine du dépôt, avec Python et PyTorch/torchvision compatibles, matplotlib, numpy et tqdm installés (CUDA recommandé) :

```bash
python flow_matching/mnist/train.py --output /chemin/checkpoints
python flow_matching/mnist/generate.py --weights /chemin/checkpoints/conditional_unet_mnist.pt --checkpoint /chemin/checkpoints/checkpoint_latest.pt --output /chemin/resultats
```

Pour reprendre un entraînement interrompu, ajouter `--resume` à la commande train. Ne charger que des checkpoints de confiance. Les poids restent hors Git. Les scripts sont extraits du notebook, avec chemins configurables; les figures historiques ne sont pas recalculées. Les générations étant stochastiques, les nouvelles figures peuvent différer. Le notebook original reste conservé séparément.

## Références

- Lipman et al., Flow Matching for Generative Modeling, ICLR 2023: https://arxiv.org/abs/2210.02747
- Alonso et al., Diffusion for World Modeling: Visual Details Matter in Atari, NeurIPS 2024: https://arxiv.org/abs/2405.12399
