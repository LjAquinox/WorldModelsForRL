import torch

from env import make_env


@torch.inference_mode()
def evaluate_agent(agent, seed, max_steps):

    device = next(agent.parameters()).device
    was_training = agent.training
    env = make_env("ALE/Breakout-v5", 0, False, "eval")()
    
    try:
        agent.eval()
        obs, _ = env.reset(seed=seed)

        scores = env.get_wrapper_attr("return_queue")
        lengths = env.get_wrapper_attr("length_queue")

        for step in range(1, max_steps + 1):
            x = torch.as_tensor(obs, device=device).unsqueeze(0)
            action, _, _, _ = agent.get_action_and_value(x, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action.item())

            if scores: #merci l'IA 
                return float(scores[0]), int(lengths[0]), "time_limit" if truncated else "game_over"
            if step < max_steps and (terminated or truncated):
                obs, _ = env.reset()
                if scores: 
                    return float(scores[0]), int(lengths[0]), "game_ended_during_reset"

        score = env.get_wrapper_attr("episode_returns")
        frames = env.get_wrapper_attr("episode_lengths")
        return float(score), int(frames), "step_cap"
    finally:
        env.close()
        agent.train(was_training)
