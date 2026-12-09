"""PPO pour Breakout (Gymnasium, 4 environnements, checkpoints Drive).

Basé sur les principes de CleanRL ppo_atari.py, adapté à l'env.py du projet.
"""
import argparse
import json
import os
import random
import time
from collections import deque
from pathlib import Path

import ale_py
import gymnasium as gym
import numpy as np
import torch
import torch.optim as optim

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
    parser.add_argument("--total-steps", type=int, default=2_000_000)
    parser.add_argument("--save-every", type=int, default=100_000)
    parser.add_argument("--output", type=str, default="ppo_results_v2")
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()
    if args.total_steps <= 0 or args.save_every <= 0 or args.log_every <= 0:
        raise ValueError("total-steps, save-every et log-every doivent être positifs")

    # PPO Atari, conformément aux choix principaux de CleanRL.
    seed = 42
    num_envs, num_steps = 4, 128
    batch_size, minibatch_size, update_epochs = 512, 128, 4
    initial_lr, gamma, gae_lambda = 2.5e-4, 0.99, 0.95
    clip_coef, ent_coef, vf_coef, max_grad_norm = 0.1, 0.01, 0.5, 0.5

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    gym.register_envs(ale_py)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Appareil :", device, flush=True)

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    envs = gym.vector.SyncVectorEnv(
        [make_env("ALE/Breakout-v5", i, False, "ppo_v2") for i in range(num_envs)],
        autoreset_mode=gym.vector.AutoresetMode.SAME_STEP,
    )
    assert isinstance(envs.single_action_space, gym.spaces.Discrete)
    shape = envs.single_observation_space.shape
    assert shape == (4, 84, 84), f"Forme inattendue : {shape}"

    agent = PPOAgent(envs.single_action_space.n).to(device)
    optimizer = optim.Adam(agent.parameters(), lr=initial_lr, eps=1e-5)
    global_step = 0
    if args.resume:
        # Charger uniquement des checkpoints créés par nous-mêmes.
        ckpt = torch.load(args.resume, map_location=device, weights_only=True)
        agent.load_state_dict(ckpt["agent"])
        optimizer.load_state_dict(ckpt["optimizer"])
        global_step = int(ckpt["global_step"])
        print(f"Reprise au pas {global_step}", flush=True)

    if global_step >= args.total_steps:
        print("Objectif déjà atteint. Aucun apprentissage supplémentaire.")
        envs.close()
        return

    def save_checkpoint(step):
        filename = f"ppo_step_{step}.pt"
        target = out / filename
        temporary = out / f".{filename}.tmp"
        torch.save({
            "agent": agent.state_dict(),
            "optimizer": optimizer.state_dict(),
            "global_step": step,
            "version": 2,
        }, temporary)
        os.replace(temporary, target)
        print(f"Checkpoint OK : {target}", flush=True)

    save_checkpoint(global_step)
    next_save = ((global_step // args.save_every) + 1) * args.save_every
    obs_buf = torch.zeros((num_steps, num_envs, *shape), dtype=torch.uint8, device=device)
    actions_buf = torch.zeros((num_steps, num_envs), dtype=torch.long, device=device)
    logp_buf = torch.zeros((num_steps, num_envs), device=device)
    rewards_buf = torch.zeros((num_steps, num_envs), device=device)
    dones_buf = torch.zeros((num_steps, num_envs), device=device)
    values_buf = torch.zeros((num_steps, num_envs), device=device)

    next_obs_np, _ = envs.reset(seed=seed)
    next_obs = torch.as_tensor(next_obs_np, device=device)
    next_done = torch.zeros(num_envs, device=device)
    scores_recents = deque(maxlen=100)
    n_games = 0
    start_time = time.time()
    iteration = 0
    metrics_file = out / "metrics.jsonl"
    scores_file = out / "scores.csv"
    if not scores_file.exists():
        scores_file.write_text("step,env_id,score,episode_length\n", encoding="utf-8")

    try:
        while global_step < args.total_steps:
            iteration += 1
            # Faire décroître le taux d'apprentissage jusqu'à la fin du run.
            learning_rate = initial_lr * max(0.0, 1.0 - global_step / args.total_steps)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate

            scores_rows = []
            for t in range(num_steps):
                obs_buf[t] = next_obs
                dones_buf[t] = next_done
                with torch.no_grad():
                    action, logp, _, value = agent.get_action_and_value(next_obs)
                actions_buf[t], logp_buf[t], values_buf[t] = action, logp, value

                obs_np, rew, terminated, truncated, infos = envs.step(action.cpu().numpy())
                rew = np.asarray(rew, dtype=np.float32).copy()

                # SAME_STEP : après un done, obs_np est déjà une observation de reset.
                # En cas de limite de temps (truncated sans terminated), bootstrap
                # avec la VRAIE dernière observation dans infos['final_obs'].
                if "final_obs" in infos:
                    for i in range(num_envs):
                        if truncated[i] and not terminated[i]:
                            final_obs = infos["final_obs"][i]
                            if final_obs is not None:
                                with torch.no_grad():
                                    end_obs = torch.as_tensor(np.asarray(final_obs), device=device).unsqueeze(0)
                                    rew[i] += gamma * agent.get_value(end_obs).item()

                # Gymnasium SyncVectorEnv peut retourner final_info sous forme
                # de dictionnaire de tableaux (et masques) ou de liste.
                # On ne compte que les vrais episodes completes observes par
                # RecordEpisodeStatistics, place AVANT EpisodicLifeEnv.
                def log_episodes(packed):
                    nonlocal n_games
                    if isinstance(packed, dict):
                        ep = packed.get("episode")
                        if not isinstance(ep, dict):
                            return
                        mask = np.asarray(
                            packed.get("_episode", np.zeros(num_envs, dtype=bool)),
                            dtype=bool,
                        )
                        for i in np.flatnonzero(mask):
                            score = float(np.asarray(ep["r"])[i])
                            length = int(np.asarray(ep["l"])[i])
                            n_games += 1
                            scores_recents.append(score)
                            scores_rows.append(
                                f"{global_step + num_envs},{i},{score},{length}\n"
                            )
                    elif isinstance(packed, (list, tuple, np.ndarray)):
                        for i, item in enumerate(packed):
                            if isinstance(item, dict) and "episode" in item:
                                ep = item["episode"]
                                score = float(np.asarray(ep["r"]).item())
                                length = int(np.asarray(ep["l"]).item())
                                n_games += 1
                                scores_recents.append(score)
                                scores_rows.append(
                                    f"{global_step + num_envs},{i},{score},{length}\n"
                                )

                if "final_info" in infos:
                    log_episodes(infos["final_info"])
                elif "episode" in infos:
                    log_episodes(infos)

                rewards_buf[t] = torch.as_tensor(rew, device=device)
                next_done = torch.as_tensor(np.logical_or(terminated, truncated), device=device, dtype=torch.float32)
                next_obs = torch.as_tensor(obs_np, device=device)
                global_step += num_envs

            with torch.no_grad():
                next_value = agent.get_value(next_obs)
                advantages = torch.zeros_like(rewards_buf)
                last_gae = torch.zeros(num_envs, device=device)
                for t in reversed(range(num_steps)):
                    if t == num_steps - 1:
                        nonterminal = 1.0 - next_done
                        next_val = next_value
                    else:
                        nonterminal = 1.0 - dones_buf[t + 1]
                        next_val = values_buf[t + 1]
                    delta = rewards_buf[t] + gamma * next_val * nonterminal - values_buf[t]
                    last_gae = delta + gamma * gae_lambda * nonterminal * last_gae
                    advantages[t] = last_gae
                returns = advantages + values_buf

            b_obs = obs_buf.reshape((-1, *shape))
            b_actions = actions_buf.reshape(-1)
            b_logp = logp_buf.reshape(-1)
            b_adv = advantages.reshape(-1)
            b_returns = returns.reshape(-1)
            b_values = values_buf.reshape(-1)
            indices = np.arange(batch_size)
            clipfracs, kls = [], []

            for _ in range(update_epochs):
                np.random.shuffle(indices)
                for start in range(0, batch_size, minibatch_size):
                    mb = indices[start:start + minibatch_size]
                    _, new_logp, entropy, new_value = agent.get_action_and_value(
                        b_obs[mb], b_actions[mb]
                    )
                    logratio = new_logp - b_logp[mb]
                    ratio = logratio.exp()
                    with torch.no_grad():
                        kls.append(((ratio - 1) - logratio).mean().item())
                        clipfracs.append(((ratio - 1).abs() > clip_coef).float().mean().item())

                    adv = b_adv[mb]
                    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
                    policy_loss = torch.max(
                        -adv * ratio,
                        -adv * torch.clamp(ratio, 1 - clip_coef, 1 + clip_coef),
                    ).mean()
                    new_value = new_value.reshape(-1)
                    v_unclipped = (new_value - b_returns[mb]).square()
                    v_clipped = b_values[mb] + (new_value - b_values[mb]).clamp(-clip_coef, clip_coef)
                    v_loss_clipped = (v_clipped - b_returns[mb]).square()
                    value_loss = 0.5 * torch.max(v_unclipped, v_loss_clipped).mean()
                    entropy_mean = entropy.mean()
                    loss = policy_loss + vf_coef * value_loss - ent_coef * entropy_mean
                    if not torch.isfinite(loss).item():
                        raise RuntimeError(f"Loss non finie au pas {global_step}")
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
                    optimizer.step()

            elapsed = max(time.time() - start_time, 1e-6)
            score_moyen = float(np.mean(scores_recents)) if scores_recents else None
            metrics = {
                "step": global_step,
                "policy_loss": round(policy_loss.item(), 6),
                "value_loss": round(value_loss.item(), 6),
                "entropy": round(entropy_mean.item(), 6),
                "approx_kl": round(float(np.mean(kls)), 6),
                "clipfrac": round(float(np.mean(clipfracs)), 6),
                "learning_rate": learning_rate,
                "rollout_reward_clipped": round(rewards_buf.sum().item(), 3),
                "real_games": n_games,
                "score_mean_last_100_games": score_moyen,
                "sps": round((iteration * batch_size) / elapsed),
            }
            if scores_rows:
                with scores_file.open("a", encoding="utf-8") as f:
                    f.writelines(scores_rows)
            with metrics_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(metrics) + "\n")

            if iteration == 1 or iteration % args.log_every == 0:
                score_txt = "n/a" if score_moyen is None else f"{score_moyen:.2f}"
                print(
                    f"Pas {global_step:,}/{args.total_steps:,} | "
                    f"Score100 {score_txt} ({n_games} parties) | "
                    f"KL {metrics['approx_kl']:.4f} | "
                    f"P_loss {metrics['policy_loss']:.4f} | "
                    f"V_loss {metrics['value_loss']:.4f} | "
                    f"SPS {metrics['sps']}", flush=True,
                )
            if global_step >= next_save:
                save_checkpoint(global_step)
                next_save = ((global_step // args.save_every) + 1) * args.save_every

        # Éviter de sauvegarder deux fois le même checkpoint final.
        final_path = out / f"ppo_step_{global_step}.pt"
        if not final_path.exists():
            save_checkpoint(global_step)
        print("Entraînement terminé.", flush=True)
    finally:
        envs.close()


if __name__ == "__main__":
    main()
