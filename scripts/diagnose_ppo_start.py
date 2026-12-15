"""Compare early gripper closure across reset types for saved PPO policies."""

import csv
from pathlib import Path

import numpy as np
import torch

from physical_ai.curriculum import CurriculumEnv
from physical_ai.env import ManipulationEnv
from physical_ai.rl import load_rl


def main():
    torch.set_num_threads(1)
    run = Path("runs/cup_plate/ppo_guided")
    bank = "assets/reset_states/ur5e_cup_plate_source_df07fc965843"
    cases = (("phase_033", "curriculum"), ("phase_033", "ordinary"), ("phase_000", "ordinary"))
    output = Path("reports/ppo/start_diagnostic.csv")
    fields = ("checkpoint", "sha256", "reset", "seed", "phase", "initial_xy_m",
              "initial_gripper_m", "first_close_step", "distance_at_close_m")
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for stage, reset in cases:
            policy, metadata = load_rl(run / stage / "last.zip", "ur5e", "cup_plate")
            env = (CurriculumEnv("ur5e", "cup_plate", state_bank=bank, phase=33,
                                 phase_window=45, normal_fraction=0)
                   if reset == "curriculum" else ManipulationEnv("ur5e", "cup_plate"))
            with env:
                for seed in range(6100, 6120):
                    observation, info = env.reset(seed=seed)
                    phase = info.get("curriculum_phase", "")
                    initial = env.data.site("grasp").xpos - env.data.body("cup0").xpos
                    opening = float(min(env.data.qpos[env.jaw_q]))
                    close_step, distance = "", ""
                    for step in range(1, 41):
                        action, _ = policy.predict(observation, deterministic=True)
                        observation, _, done, truncated, _ = env.step(action)
                        if min(env.data.qpos[env.jaw_q]) < 0.030:
                            close_step = step
                            distance = np.linalg.norm(
                                env.data.site("grasp").xpos - env.data.body("cup0").xpos
                            )
                            break
                        if done or truncated:
                            break
                    writer.writerow((stage, metadata["sha256"], reset, seed, phase,
                                     np.linalg.norm(initial[:2]), opening, close_step, distance))


if __name__ == "__main__":
    main()
