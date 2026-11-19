
import numpy as np
import torch
import torch.nn as nn
from torch.distributions.categorical import Categorical


def init_layer(layer, std=np.sqrt(2)):
    # Initialisation des poids du réseau
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0)
    return layer


class PPOAgent(nn.Module):
    def __init__(self, num_actions=4):
        super().__init__()

        # 1. CNN partagé : analyser les images
        self.cnn = nn.Sequential(
            init_layer(nn.Conv2d(4, 32, 8, stride=4)),
            nn.ReLU(),
            init_layer(nn.Conv2d(32, 64, 4, stride=2)),
            nn.ReLU(),
            init_layer(nn.Conv2d(64, 64, 3, stride=1)),
            nn.ReLU(),
            nn.Flatten(),
            init_layer(nn.Linear(64 * 7 * 7, 512)),
            nn.ReLU(),
        )

        # 2. Actor : scores des 4 actions
        self.actor = init_layer(
            nn.Linear(512, num_actions),
            std=0.01
        )

        # 3. Critic : estimation de la valeur
        self.critic = init_layer(
            nn.Linear(512, 1),
            std=1.0
        )

    def features(self, obs):
        # Normaliser les pixels de [0, 255] vers [0, 1]
        return self.cnn(obs.float() / 255.0)

    def get_value(self, obs):
        features = self.features(obs)
        return self.critic(features).squeeze(-1)

    def get_action_and_value(self, obs, action=None):
        features = self.features(obs)

        # L'Actor produit les logits
        logits = self.actor(features)

        # Construire la politique probabiliste
        distribution = Categorical(logits=logits)

        # Choisir une action si aucune n'est fournie
        if action is None:
            action = distribution.sample()

        logprob = distribution.log_prob(action)
        entropy = distribution.entropy()

        # Le Critic estime la valeur
        value = self.critic(features).squeeze(-1)

        return action, logprob, entropy, value
