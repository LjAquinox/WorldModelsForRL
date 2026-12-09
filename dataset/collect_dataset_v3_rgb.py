"""Collecte RGB Breakout par segments temporels, pour un world model.

OBJECTIF
========
Pour chaque transition t : 4 observations passées (reconstruites en fenêtres
lors du chargement), action a_t, récompense r_t et image RGB suivante I_{t+1}.
Le collecteur conserve des trajectoires dans l'ordre chronologique :
  rgb_frames : (N+1, 84,84,3) uint8, observations RGB I_0 ... I_N
  actions    : (N,) int16, action exécutée de I_t vers I_{t+1}
  raw_rewards: (N,) float32, récompense sans clipping
  rewards    : (N,) float32, sign(raw_rewards) (repère PPO)
  terminated / truncated / real_game_over: (N,) bool

Une séquence est coupée à chaque terminaison PPO (y compris perte de vie),
ou à --segment-size ; les segments ne mélangent jamais deux épisodes PPO.
Pour le Flow Matching, une fenêtre valide de quatre images RGB et son action
peut être reconstruite en indexant rgb_frames[t-3:t+1], actions[t],
avec cible rgb_frames[t+1], quand t>=3. Les premiers pas de chaque segment
ne sont pas utilisés par ce schéma sans historique supplémentaire.

RÉFÉRENCES :
- Alonso et al., DIAMOND (NeurIPS 2024): https://arxiv.org/abs/2405.12399
- Lipman et al., Flow Matching (ICLR 2023): https://arxiv.org/abs/2210.02747
- Gymnasium step API: https://gymnasium.farama.org/api/env/
- CleanRL PPO Atari: https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari.py

Exemple :
python collect_dataset_v3_rgb.py \\
 --checkpoint /content/drive/MyDrive/Breakout_PPO_V2/checkpoints/ppo_step_0.pt \\
 --output /content/drive/MyDrive/Breakout_Dataset_RGB/test_0 \\
 --transitions 100 --segment-size 100 --device cpu

N'utilise pas d'optimiseur : charge les poids PPO pour échantillonner les actions.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import ale_py
import gymnasium as gym
import numpy as np
import torch

# Chemins du projet
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ppo"))

from agent_ppo import PPOAgent
from env import make_env

RGB_SHAPE = (84, 84, 3)
GRAY_STACK_SHAPE = (4, 84, 84)


def as_rgb(info: dict) -> np.ndarray:
    """L'image RGB enregistrée doit être celle de l'état *avant/après* l'action."""
    if "rgb_observation" not in info:
        raise KeyError("rgb_observation absent : vérifier env.py avec collect_dataset=True")
    arr = np.asarray(info["rgb_observation"])
    if arr.shape != RGB_SHAPE or arr.dtype != np.uint8:
        raise ValueError(f"RGB invalide : {arr.shape}, {arr.dtype}")
    return arr.copy()


def check_policy_obs(obs) -> np.ndarray:
    """La politique PPO doit toujours recevoir sa pile de quatre images grises."""
    arr = np.asarray(obs)
    if arr.shape != GRAY_STACK_SHAPE or arr.dtype != np.uint8:
        raise ValueError(f"Observation PPO invalide : {arr.shape}, {arr.dtype}")
    return arr


def save_segment(output: Path, segment_index: int, episode_id: int,
                 policy_step: int, frames: list, actions: list,
                 raw_rewards: list, terminated: list, truncated: list,
                 real_over: list):
    """Écriture atomique d'un segment. N actions impliquent N+1 images RGB."""
    n = len(actions)
    assert n > 0 and len(frames) == n + 1
    assert len(raw_rewards) == len(terminated) == len(truncated) == len(real_over) == n
    data = dict(
        rgb_frames=np.stack(frames, axis=0),
        actions=np.asarray(actions, dtype=np.int16),
        raw_rewards=np.asarray(raw_rewards, dtype=np.float32),
        rewards=np.sign(np.asarray(raw_rewards, dtype=np.float32)),
        terminated=np.asarray(terminated, dtype=np.bool_),
        truncated=np.asarray(truncated, dtype=np.bool_),
        real_game_over=np.asarray(real_over, dtype=np.bool_),
        episode_id=np.asarray(episode_id, dtype=np.int64),
        policy_step=np.asarray(policy_step, dtype=np.int64),
    )
    filename = f"segment_{segment_index:06d}.npz"
    destination = output / filename
    tmp = output / ("." + filename + ".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **data)
    os.replace(tmp, destination)
    print(f"[Dataset RGB] {filename}: {n} transitions, épisode {episode_id}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Collecte RGB Breakout, séquences pour world model")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True, help="Utiliser un dossier neuf par collecte")
    parser.add_argument("--transitions", type=int, default=100)
    parser.add_argument("--segment-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    args = parser.parse_args()
    if args.transitions <= 0 or args.segment_size <= 0:
        parser.error("--transitions et --segment-size doivent être > 0")

    ckpt_path = Path(args.checkpoint).expanduser().resolve()
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)
    out = Path(args.output).expanduser().resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Dossier déjà rempli : {out}")
    out.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    gym.register_envs(ale_py)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU CUDA non disponible")
    device = torch.device("cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu")
    print("Appareil :", device, flush=True)

    # IMPORTANT : ce make_env est celui de Jocelin, avec RGBObservationInfo
    # placé après ResizeObservation et AVANT GrayscaleObservation.
    # collect_dataset=True garde la récompense brute, non clippée.
    env = make_env("ALE/Breakout-v5", 0, False, "dataset_rgb", collect_dataset=True)()
    try:
        agent = PPOAgent(num_actions=env.action_space.n).to(device)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        weights = state["agent"] if isinstance(state, dict) and "agent" in state else state
        agent.load_state_dict(weights, strict=True)
        agent.eval()
        policy_step = int(state.get("global_step", -1)) if isinstance(state, dict) else -1
        print("Checkpoint :", ckpt_path.name, "pas :", policy_step, flush=True)

        metadata = {
            "format_version": 3,
            "target": "rgb_frames[t+1] ; condition rgb_frames[t-3:t+1] + actions[t]",
            "env": "ALE/Breakout-v5",
            "rgb_shape": list(RGB_SHAPE),
            "ppo_observation_shape": list(GRAY_STACK_SHAPE),
            "rgb_dtype": "uint8",
            "frameskip_ale": 1,
            "max_and_skip": 4,
            "reward": "raw ALE reward summed across frame skip; rewards = sign(raw_rewards)",
            "done": "terminated peut indiquer une perte de vie (EpisodicLifeEnv)",
            "episode_boundary": "each segment contains only one PPO episode; segments may split long episodes",
            "checkpoint": str(ckpt_path),
            "policy_step": policy_step,
            "seed": args.seed,
            "requested_transitions": args.transitions,
            "references": [
                "https://arxiv.org/abs/2405.12399",
                "https://arxiv.org/abs/2210.02747",
                "https://gymnasium.farama.org/api/env/",
                "https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_atari.py",
            ],
        }
        (out / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

        obs, info = env.reset(seed=args.seed)
        check_policy_obs(obs)
        frames = [as_rgb(info)]
        actions, raw_rewards, terminated_list, truncated_list, real_over_list = [], [], [], [], []
        episode_id = 0
        segment_id = 0

        for k in range(args.transitions):
            x = torch.as_tensor(np.asarray(obs), device=device).unsqueeze(0)
            with torch.inference_mode():
                action, _, _, _ = agent.get_action_and_value(x)
            action = int(action.item())
            next_obs, reward, terminated, truncated, info = env.step(action)
            check_policy_obs(next_obs)
            frames.append(as_rgb(info))
            actions.append(action)
            raw_rewards.append(float(reward))
            terminated_list.append(bool(terminated))
            truncated_list.append(bool(truncated))
            real_over_list.append(bool(env.unwrapped.ale.game_over()))
            done = bool(terminated or truncated)
            full = len(actions) >= args.segment_size
            last = (k + 1 == args.transitions)
            if full or done or last:
                save_segment(out, segment_id, episode_id, policy_step,
                             frames, actions, raw_rewards, terminated_list,
                             truncated_list, real_over_list)
                segment_id += 1
                if done and not last:
                    obs, info = env.reset()
                    check_policy_obs(obs)
                    frames = [as_rgb(info)]
                    episode_id += 1
                else:
                    obs = next_obs
                    frames = [as_rgb(info)]
                actions, raw_rewards, terminated_list, truncated_list, real_over_list = [], [], [], [], []
            else:
                obs = next_obs
            if (k + 1) % 1000 == 0:
                print(f"Avancement : {k+1}/{args.transitions}", flush=True)
        print(f"Collecte RGB terminée : {args.transitions} transitions, {segment_id} segments", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
