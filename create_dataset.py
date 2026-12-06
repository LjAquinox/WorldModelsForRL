# Code fait par IA pour éviter de faire des erreurs dans l'enregistrement
# des données, ça peut être problématique à identifier sinon.

from pathlib import Path

import torch

from agent import Agent
from env import make_env

CHECKPOINT_DIR = Path("checkpoints/breakout_run_dkg84xe_")
DATASET_DIR = Path("datasets/84x84") / CHECKPOINT_DIR.name
TOTAL_STEPS = 100_000
SEED = 123


def rgb_frame(info):
    return torch.from_numpy(info["rgb_observation"]).permute(2, 0, 1)


@torch.inference_mode()
def collect(checkpoint, budget, seed, device):
    env = make_env("ALE/Breakout-v5", 0, False, "dataset", collect_dataset=True)()
    try:
        agent = Agent(env.action_space.n).to(device).eval()
        agent.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["agent"])

        collected = episode = 0
        while collected < budget:
            obs, info = env.reset(seed=seed if episode == 0 else None)
            frames, actions, rewards, ends, truncs = [], [], [], [], []

            for _ in range(budget - collected):
                x = torch.as_tensor(obs, device=device).unsqueeze(0)
                action = agent.get_action_and_value(x)[0].item()
                frames.append(rgb_frame(info))
                obs, reward, end, trunc, info = env.step(action)
                actions.append(action)
                rewards.append(reward)
                ends.append(end)
                truncs.append(trunc)
                collected += 1
                if end or trunc:
                    break

            # obs[t] is the frame before act[t]. Keep the last next frame separately.
            torch.save(
                {
                    "obs": torch.stack(frames),
                    "act": torch.tensor(actions, dtype=torch.long),
                    "rew": torch.tensor(rewards, dtype=torch.float32),
                    "end": torch.tensor(ends, dtype=torch.uint8),
                    "trunc": torch.tensor(truncs, dtype=torch.uint8),
                    "info": {"final_observation": rgb_frame(info).div(255).mul(2).sub(1)},
                },
                DATASET_DIR / f"{checkpoint.stem}_ep_{episode:04d}.pt",
            )
            episode += 1
    finally:
        env.close()


def main():
    checkpoints = sorted(CHECKPOINT_DIR.glob("ppo_iter_*.pt"))
    if not checkpoints:
        raise FileNotFoundError(f"No PPO checkpoints in {CHECKPOINT_DIR}")
    if TOTAL_STEPS < len(checkpoints):
        raise ValueError("TOTAL_STEPS must allow at least one step per checkpoint")

    DATASET_DIR.mkdir(parents=True)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    steps_per_checkpoint, extra = divmod(TOTAL_STEPS, len(checkpoints))

    for i, checkpoint in enumerate(checkpoints):
        budget = steps_per_checkpoint + (i < extra)
        collect(checkpoint, budget, SEED + i, device)
        print(f"{checkpoint.stem}: collected {budget:,} transitions", flush=True)


if __name__ == "__main__":
    main()
