
import argparse
import os
from pathlib import Path

import ale_py
import gymnasium as gym
import numpy as np
import torch
from torch.distributions import Categorical

# Chemins du projet
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ppo"))

from agent_ppo import PPOAgent
from env import make_env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args()

    gym.register_envs(ale_py)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    checkpoint_path = Path(args.checkpoint).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True
    )
    global_step = int(checkpoint["global_step"])

    # RecordVideo utilise un chemin relatif dans env.py
    os.chdir(output_dir)
    run_name = f"evaluation_step_{global_step}"

    env = make_env(
        "ALE/Breakout-v5", 0, True, run_name
    )()

    agent = PPOAgent(env.action_space.n).to(device)
    agent.load_state_dict(checkpoint["agent"])
    agent.eval()

    torch.manual_seed(args.seed)
    obs, _ = env.reset(seed=args.seed)

    rewards_sum = 0.0
    scores_reels = []

    try:
        with torch.no_grad():
            for _ in range(args.max_steps):
                x = torch.as_tensor(
                    np.asarray(obs), device=device
                ).unsqueeze(0)

                if args.deterministic:
                    logits = agent.actor(agent.features(x))
                    action = int(logits.argmax(dim=-1).item())
                else:
                    action, _, _, _ = agent.get_action_and_value(x)
                    action = int(action.item())

                obs, reward, terminated, truncated, info = (
                    env.step(action)
                )
                rewards_sum += float(reward)

                if "episode" in info:
                    scores_reels.append(
                        float(info["episode"]["r"])
                    )

                if terminated or truncated:
                    obs, _ = env.reset()
    finally:
        env.close()

    video_dir = output_dir / "videos" / run_name
    videos = sorted(video_dir.glob("*.mp4"))

    print("Checkpoint :", checkpoint_path.name)
    print("Étape :", global_step)
    print("Récompense clippée :", rewards_sum)
    print("Parties complètes :", len(scores_reels))

    if scores_reels:
        print("Score moyen réel :", np.mean(scores_reels))

    print("Vidéos générées :", len(videos))
    for video in videos:
        print(video)

    if not videos:
        raise RuntimeError("Aucune vidéo MP4 générée")

    print("Évaluation terminée !")


if __name__ == "__main__":
    main()
