import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as distributions

class Agent(nn.Module):
    def __init__(self, num_actions):
        super(Agent, self).__init__()
        self.conv1 = nn.Conv2d(4, 32, kernel_size=5, stride=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=5, stride=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=5, stride=1)
        self.maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.maxpool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(7 * 7 * 64, 512)

        self.actor = nn.Linear(512, num_actions)
        self.critic = nn.Linear(512, 1)


    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.maxpool1(x)
        x = F.relu(self.conv2(x))
        x = self.maxpool2(x)
        x = F.relu(self.conv3(x))
        x = self.maxpool3(x)
        x = x.flatten(1)
        x = F.relu(self.fc1(x))
        return x

    def normalize_input(self, x):
        x = x / 255.0
        return x

    def get_value(self, x):
        x = self.normalize_input(x)
        x = self.forward(x)
        return self.critic(x).squeeze(-1)
    
    def get_action_and_value(self, x, deterministic=False, *, action=None):
        x = self.normalize_input(x)
        features = self.forward(x)
        value = self.critic(features).squeeze(-1)
        logits = self.actor(features)
        probs = distributions.Categorical(logits=logits)
        if action is None:
            action = logits.argmax(dim=-1) if deterministic else probs.sample()
        return action, value, probs.log_prob(action), probs.entropy()
