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
APPROACH_STAGES = [(70, 38, 95000), (62, 32, 95000), (53, 30, 95000),
                   (40, 28, 95000), (20, 30, 100000), (1, 74, 300000)]


class TransportReward(gym.Wrapper):
    def __init__(self, env, approach=False, milestones=False):
        super().__init__(env)
        self.approach = approach
        self.use_milestones = milestones
        if milestones:
            model = self.unwrapped.model
            self.cup_id = model.body("cup0").id
            self.fingers = {model.body(name).id for name in ("left_finger", "right_finger")}

    def reset(self, **kwargs):
        result = super().reset(**kwargs)
        if self.approach:
            _, _, horizontal, height, _, offset = self.features()
            self.approach_distance = offset
            self.lifted = height > 0.48 or horizontal < 0.045
        if self.use_milestones:
            self.achieved = self.pickup_milestones()
        return result

    def pickup_milestones(self):
        env = self.unwrapped
        cup = env.data.body("cup0").xpos
        if np.linalg.norm(cup[:2] - env.goals[0, :2]) <= 0.20:
            return np.zeros(3, dtype=bool)
        offset = env.data.site("grasp").xpos - cup
        opened = np.min(env.data.qpos[env.jaw_q]) > 0.033
        ready = opened and np.linalg.norm(offset[:2]) < 0.02 and 0 <= offset[2] < 0.035
        contacts = set()
        for contact in env.data.contact:
            if contact.efc_address >= 0:
                bodies = {int(env.model.geom_bodyid[index]) for index in contact.geom}
                if self.cup_id in bodies:
                    contacts.update(bodies & self.fingers)
        held = contacts == self.fingers
        return np.asarray((ready, held, held and cup[2] > 0.49))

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
        return potential, holding, horizontal, float(cup[2]), jaw, offset

    def step(self, action):
        previous, holding, horizontal, height, _, previous_offset = self.features()
        obs, reward, done, truncated, info = super().step(action)
        current, _, _, current_height, jaw, offset = self.features()
        early_release = holding > 0.5 and horizontal > 0.045 and height > 0.47 and jaw > 0.034
        reward += 4 * (DISCOUNT * current - previous)
        abandoned = False
        if self.approach:
            if not self.lifted:
                progress = np.clip(previous_offset - offset, -0.025, 0.025)
                empty_closure = np.clip((0.035 - jaw) / 0.02, 0, 1)
                outside_grasp = np.clip((offset - 0.025) / 0.06, 0, 1)
                reward += 16 * progress - 0.12 * outside_grasp * (1 + empty_closure)
            self.lifted |= current_height > 0.48
            self.approach_distance = min(self.approach_distance, offset)
            abandoned = not self.lifted and offset > self.approach_distance + 0.09
        if self.use_milestones:
            reached = self.pickup_milestones()
            reward += 12 * np.count_nonzero(reached & ~self.achieved)
            self.achieved |= reached
        if early_release or abandoned:
            reward -= 60 if abandoned else 25
            done = True
            info = dict(info, failure="premature_release" if early_release else "abandoned_approach")
        return obs, reward, done, truncated, info


def train(start, out, phase, window, steps, first, approach=False):
    milestones = approach and phase < 70
    ordinary_starts = 0.35 if approach and phase == 1 else 0.10 if 0 < phase <= 33 else 0

    def make():
        return Monitor(TransportReward(CurriculumEnv(
            "ur5e", "cup_plate", state_bank=BANK, phase=phase, phase_window=window,
            normal_fraction=ordinary_starts, max_steps=350,
        ), approach=approach, milestones=milestones), info_keywords=("is_success",))

    env = SubprocVecEnv([make] * 6, start_method="spawn")
    try:
        torch.set_num_threads(1)
        model, _ = load_rl(start, "ur5e", "cup_plate", env=env, seed=SEED,
                           learning_rate=0.0002, n_steps=512, batch_size=256,
                           tensorboard_log=str(out))
        if first and not approach:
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
            bank=BANK, gamma=DISCOUNT, reward="transport_and_approach" if approach else "transport",
            milestones=milestones, normal_fraction=ordinary_starts,
        )
        checkpoint.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return checkpoint
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int)
    parser.add_argument("--approach", action="store_true")
    options = parser.parse_args()
    stages = APPROACH_STAGES if options.approach else STAGES
    final_phase = stages[-1][0]
    stage_limit = final_phase if options.through is None else options.through
    if stage_limit not in {phase for phase, _, _ in stages}:
        parser.error("--through must name a phase in the selected recipe")
    name = "ppo_approach" if options.approach else "ppo_guided"
    starting_stage = "ppo_guided/phase_064" if options.approach else "ppo_recovery/phase_174"
    model = RUN / starting_stage / "last.zip"
    root = RUN / name
    for index, (phase, window, steps) in enumerate(stages):
        out = root / f"phase_{phase:03d}"
        checkpoint = out / "last.zip"
        if checkpoint.is_file():
            load_rl(checkpoint, "ur5e", "cup_plate")
            model = checkpoint
        else:
            print(f"Training PPO from phase {phase} with window {window}", flush=True)
            model = train(model, out, phase, window, steps, index == 0, options.approach)
        if phase == stage_limit:
            break
    if stage_limit == final_phase:
        result = evaluate(f"tune_{name}_base", "rl", model, TUNE_SEED)
        require_admission(name, result)
        select_expert(name, model)


if __name__ == "__main__":
    main()
