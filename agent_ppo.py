from env import make_env
from agent import Agent
from evaluate import evaluate_agent
import gymnasium as gym

import random
from pathlib import Path
from tempfile import mkdtemp

import numpy as np

import torch
import torch.optim as optim
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

NUM_ENVS = 28
NUM_ITERATIONS = 4000
NUM_CHECKPOINTS = 20  # Répartis sur l'entraînement, dernier inclus. 0 pour désactiver.
NUM_STEPS = 128
BATCH_SIZE = NUM_ENVS * NUM_STEPS # number of samples to collect before updating the policy
UPDATE_EPOCHS = 4
NUM_MINIBATCHES = 4
LEARNING_RATE = 0.0003
GAMMA = 0.99
TAU = 0.95
CLIP_EPSILON = 0.2
ENTROPY_COEFFICIENT = 0.01
VALUE_LOSS_COEFFICIENT = 0.5
GRADIENT_CLIP_NORM = 0.5
SEED = 69420
DETERMINISTIC = True
LOG_EVERY = 50
EVAL_MAX_STEPS = 20000
EVAL_SEED = 123

# On cree 28 environements 
envs = gym.vector.SyncVectorEnv(
        [make_env("ALE/Breakout-v5", i, True, "test") for i in range(NUM_ENVS)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )


random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = DETERMINISTIC


# ALGO Logic: Storage setup
obs = torch.zeros((NUM_STEPS, NUM_ENVS) + envs.single_observation_space.shape).to(device)
actions = torch.zeros((NUM_STEPS, NUM_ENVS) + envs.single_action_space.shape, dtype=torch.long).to(device)
logprobs = torch.zeros((NUM_STEPS, NUM_ENVS)).to(device)
rewards = torch.zeros((NUM_STEPS, NUM_ENVS)).to(device)
dones = torch.zeros((NUM_STEPS, NUM_ENVS)).to(device)
values = torch.zeros((NUM_STEPS, NUM_ENVS)).to(device)


next_obs, _ = envs.reset(seed=SEED)
next_obs = torch.Tensor(next_obs).to(device)
next_done = torch.zeros(NUM_ENVS).to(device)

agent = Agent(num_actions=envs.single_action_space.n).to(device)

optimizer = optim.Adam(agent.parameters(), lr=LEARNING_RATE, eps=1e-5)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=100000, gamma=0.99)

checkpoint_count = min(NUM_CHECKPOINTS, NUM_ITERATIONS)
checkpoint_iterations = {
    i * NUM_ITERATIONS // checkpoint_count for i in range(1, checkpoint_count + 1)
}
if checkpoint_iterations:
    checkpoint_root = Path("checkpoints")
    checkpoint_root.mkdir(exist_ok=True)
    checkpoint_dir = Path(mkdtemp(prefix="breakout_run_", dir=checkpoint_root))

for iter in range(NUM_ITERATIONS):

    for step in range(NUM_STEPS):
        obs[step] = next_obs
        dones[step] = next_done

        with torch.no_grad():
            action, value, log_prob, _ = agent.get_action_and_value(next_obs)
            values[step] = value # already flatten
        actions[step] = action
        logprobs[step] = log_prob

        next_obs, reward, done, truncated, info = envs.step(action.cpu().numpy()) # (28, 4, 84, 84), (28,), (28,), (28,), dict
        
        
        next_done = np.logical_or(done, truncated)
        next_done = torch.tensor(next_done, dtype=torch.float32).to(device)
        next_obs = torch.tensor(next_obs).to(device)
        rewards[step] = torch.tensor(reward).to(device).view(-1)

    # we have done a rollout now time to use these observations

    with torch.no_grad():
        next_value = agent.get_value(next_obs).detach()
        advantages = torch.zeros_like(rewards).to(device)
        lastgaelam = 0
        for t in reversed(range(NUM_STEPS)):
            if t == NUM_STEPS - 1: # if we are at the last step then set the nextvalues to the next value
                nextnonterminal = 1.0 - next_done
                nextvalues = next_value
            else:
                nextnonterminal = 1.0 - dones[t + 1]
                nextvalues = values[t + 1]
            delta = rewards[t] + GAMMA * nextvalues * nextnonterminal - values[t]
            advantages[t] = lastgaelam = delta + GAMMA * TAU * nextnonterminal * lastgaelam
        returns = advantages + values

    # Flatten the rollout so each minibatch can mix steps and environments.
    b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
    b_actions = actions.reshape(-1)
    b_logprobs = logprobs.reshape(-1)
    b_advantages = advantages.reshape(-1)
    b_returns = returns.reshape(-1)
    b_values = values.reshape(-1)

    for epoch in range(UPDATE_EPOCHS):
        indices = torch.randperm(BATCH_SIZE, device=device)
        for mb in indices.tensor_split(min(NUM_MINIBATCHES, BATCH_SIZE)):
            _, new_value, new_logprob, entropy = agent.get_action_and_value(b_obs[mb], action=b_actions[mb])
            ratio = (new_logprob - b_logprobs[mb]).exp()
            adv = b_advantages[mb]
            if adv.numel() > 1:
                adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

            policy_loss = -torch.minimum(ratio * adv, ratio.clamp(1 - CLIP_EPSILON, 1 + CLIP_EPSILON) * adv).mean()

            clipped_value = b_values[mb] + (new_value - b_values[mb]).clamp(
                -CLIP_EPSILON, CLIP_EPSILON
            )
            v_loss_unclipped = (new_value - b_returns[mb]).square()
            v_loss_clipped = (clipped_value - b_returns[mb]).square()

            value_loss = 0.5 * torch.maximum(v_loss_unclipped, v_loss_clipped).mean()

            loss = (policy_loss + VALUE_LOSS_COEFFICIENT * value_loss
                    - ENTROPY_COEFFICIENT * entropy.mean())

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), GRADIENT_CLIP_NORM)
            optimizer.step()

    scheduler.step()

    iteration = iter + 1
    if iteration in checkpoint_iterations:
        checkpoint_path = checkpoint_dir / f"ppo_iter_{iteration:04d}.pt"
        torch.save(
            {
                "completed_iterations": iteration,
                "env_steps": iteration * BATCH_SIZE,
                "agent": agent.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            checkpoint_path,
        )
        print(f"Checkpoint saved: {checkpoint_path}", flush=True)

    if iteration % LOG_EVERY == 0 or iteration == NUM_ITERATIONS:
        score, frames, reason = evaluate_agent(agent, EVAL_SEED, EVAL_MAX_STEPS)
        print(
            f"Iteration {iteration}/{NUM_ITERATIONS} | steps={iteration * BATCH_SIZE:,} | "
            f"eval_score={score:g} | eval_frames_alive={frames} | eval_end={reason}",
            flush=True,
        )

#close the envs
envs.close()
