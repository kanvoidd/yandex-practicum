"""Train PPO with a reward for retaining the cup during transport."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from physical_ai.curriculum import CurriculumEnv
from physical_ai.env import DISCOUNT
from physical_ai.rl import load_rl, sha256
from scripts.cup_plate import RUN, TUNE_SEED, evaluate, require_admission, select_expert


BANK = "assets/reset_states/ur5e_cup_plate_source_df07fc965843"
SEED = 2
STAGES = [(150, 42, 55000), (167, 16, 100000), (156, 22, 75000),
          (140, 25, 75000), (118, 36, 65000), (88, 42, 65000),
          (64, 44, 65000), (33, 45, 65000), (1, 48, 65000), (0, 0, 75000)]


class TransportReward(gym.Wrapper):
    def features(self):
        env = self.unwrapped
        cup = env.data.body("cup0").xpos
        grasp = env.data.site("grasp").xpos
        goal = env.goals[0]
        jaw = float(np.min(env.data.qpos[env.jaw_q]))
        horizontal = np.linalg.norm(cup[:2] - goal[:2])
        offset = np.linalg.norm(grasp - (cup + [0, 0, 0.015]))
        holding = (np.clip((jaw - 0.01) / 0.015, 0, 1)
                   * np.clip((0.038 - jaw) / 0.009, 0, 1)
                   * np.exp(-np.square(offset / 0.05)))
        approach = 1 - np.tanh(7 * offset)
        clearance = np.clip((horizontal - 0.03) / 0.13, 0, 1) * 0.12
        desired_z = goal[2] + clearance
        height = np.exp(-np.square((cup[2] - desired_z) / 0.12))
        progress = 1 - np.tanh(6 * horizontal)
        alignment = np.exp(-np.square(horizontal / 0.05)
                           - np.square((cup[2] - goal[2]) / 0.035))
        potential = (2 * approach + holding * (3 + 3 * height + 9 * progress)
                     + alignment * (6 + 5 * np.clip((jaw - 0.025) / 0.018, 0, 1)))
        return potential, holding, horizontal, float(cup[2]), jaw

    def step(self, action):
        previous, holding, horizontal, height, _ = self.features()
        obs, reward, done, truncated, info = super().step(action)
        current, _, _, _, jaw = self.features()
        early_release = holding > 0.5 and horizontal > 0.045 and height > 0.47 and jaw > 0.034
        reward += 4 * (DISCOUNT * current - previous)
        if early_release:
            reward -= 25
            done = True
            info = dict(info, failure="premature_release")
        return obs, reward, done, truncated, info


def train(start, out, phase, window, steps, first):
    def make():
        return Monitor(TransportReward(CurriculumEnv(
            "ur5e", "cup_plate", state_bank=BANK, phase=phase, phase_window=window,
            normal_fraction=0.10 if 0 < phase <= 33 else 0, max_steps=350,
        )), info_keywords=("is_success",))

    env = SubprocVecEnv([make] * 6, start_method="spawn")
    try:
        torch.set_num_threads(1)
        model, _ = load_rl(start, "ur5e", "cup_plate", env=env, seed=SEED,
                           learning_rate=0.0002, n_steps=512, batch_size=256,
                           tensorboard_log=str(out))
        if first:
            with torch.no_grad():
                layer = model.policy.action_net[0]
                layer.weight.mul_(0.15)
                layer.bias.mul_(0.15)
                model.policy.log_std.copy_(torch.tensor([0.16, 0.16, 0.16, 0.23]).log())
        env.seed(SEED)
        model.set_logger(configure(str(out), ["csv", "tensorboard"]))
        model.learn(total_timesteps=steps)
        checkpoint = out / "last.zip"
        model.save(checkpoint)
        meta = dict(
            schema=1, algorithm="PPO", robot="ur5e", task="cup_plate", seed=SEED,
            timesteps=model.num_timesteps, sha256=sha256(checkpoint), start=start.as_posix(),
            start_sha256=sha256(start), phase=phase, window=window, requested_steps=steps,
            bank=BANK, gamma=DISCOUNT, reward="transport",
        )
        checkpoint.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return checkpoint
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int, choices=[phase for phase, _, _ in STAGES], default=0)
    stage_limit = parser.parse_args().through
    model = RUN / "ppo_recovery/phase_174/last.zip"
    root = RUN / "ppo_guided"
    for index, (phase, window, steps) in enumerate(STAGES):
        out = root / f"phase_{phase:03d}"
        checkpoint = out / "last.zip"
        if checkpoint.is_file():
            load_rl(checkpoint, "ur5e", "cup_plate")
            model = checkpoint
        else:
            print(f"Training PPO from phase {phase} with window {window}", flush=True)
            model = train(model, out, phase, window, steps, index == 0)
        if phase == stage_limit:
            break
    if stage_limit == 0:
        result = evaluate("tune_ppo_guided_base", "rl", model, TUNE_SEED)
        require_admission("ppo_guided", result)
        select_expert("ppo_guided", model)


if __name__ == "__main__":
    main()
