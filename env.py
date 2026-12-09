import gymnasium as gym
import ale_py

from atari_wrappers import (
    ClipRewardEnv,
    EpisodicLifeEnv,
    FireResetEnv,
    MaxAndSkipEnv,
    NoopResetEnv,
)


# Inspiré de CleanRL :
# https://github.com/vwxyzjn/cleanrl
#
# RGBObservationInfo permet de conserver les images couleur
# pour le dataset du World Model, sans modifier les observations
# en niveaux de gris utilisées par notre agent PPO.


class RGBObservationInfo(gym.Wrapper):

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info["rgb_observation"] = obs.copy()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["rgb_observation"] = obs.copy()
        return obs, reward, terminated, truncated, info


def make_env(env_id, idx, capture_video, run_name, *, collect_dataset=False):

    def wrapper():

        if capture_video and idx == 0:
            env = gym.make(
                env_id,
                render_mode="rgb_array",
                frameskip=1
            )
            env = gym.wrappers.RecordVideo(
                env, f"videos/{run_name}"
            )
        else:
            env = gym.make(env_id, frameskip=1)

        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = NoopResetEnv(env, noop_max=30)
        env = MaxAndSkipEnv(env, skip=4)
        env = EpisodicLifeEnv(env)

        if "FIRE" in env.unwrapped.get_action_meanings():
            env = FireResetEnv(env)

        # Pendant la collecte RGB, conserver la récompense brute.
        if not collect_dataset:
            env = ClipRewardEnv(env)

        env = gym.wrappers.ResizeObservation(env, (84, 84))

        # L'image RGB est récupérée avant sa conversion en gris.
        if collect_dataset:
            env = RGBObservationInfo(env)

        env = gym.wrappers.GrayscaleObservation(env)
        env = gym.wrappers.FrameStackObservation(
            env, stack_size=4
        )

        return env

    return wrapper
