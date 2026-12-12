"""Fine-tune a credited public PPO initialization on new MuJoCo rollouts."""

import argparse
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import ZipFile

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from physical_ai.curriculum import BoundedPolicy, ManipulationFeatures
from physical_ai.env import DISCOUNT, ManipulationEnv
from physical_ai.rl import load_rl, sha256
from scripts.cup_plate import RUN, TUNE_SEED, evaluate, require_admission, select_expert


SOURCE_COMMIT = "2b021328b14fc77f7b4817fadb78b2eb22bb38ac"
SOURCE_SHA256 = "24a5ca0da2e86386f83d2ab3dfb039da09794a6532fe540abf5fb2d57c5b2fad"
SOURCE_URL = f"https://github.com/1TyuR1/physicalai-ur5e-cup-plate/tree/{SOURCE_COMMIT}"
OUT = RUN / "ppo_transfer"
STEPS = 24576
SEED = 3


def make_env():
    return Monitor(ManipulationEnv("ur5e", "cup_plate", max_steps=400), info_keywords=("is_success",))


def train(source, checkpoint):
    source_hash = sha256(source)
    if source_hash != SOURCE_SHA256:
        raise ValueError(f"Unexpected initialization SHA-256: {source_hash}")
    with ZipFile(source) as source_model:
        initial_weights = torch.load(BytesIO(source_model.read("policy.pth")), map_location="cpu", weights_only=True)
    torch.set_num_threads(1)
    env = SubprocVecEnv([make_env] * 4, start_method="spawn")
    try:
        model = PPO(
            BoundedPolicy, env, policy_kwargs={
                "net_arch": {"pi": [128, 128], "vf": [128, 128]},
                "features_extractor_class": ManipulationFeatures,
                "features_extractor_kwargs": {"proprio_dim": 16},
            },
            learning_rate=2e-5, n_steps=256, batch_size=128, seed=SEED,
            gamma=DISCOUNT, ent_coef=1e-4, clip_range=0.1, target_kl=0.01,
            device="cpu",
        )
        model.policy.load_state_dict(initial_weights)
        with torch.no_grad():
            model.policy.log_std.sub_(math.log(2))
        before = torch.cat([parameter.detach().flatten() for parameter in model.policy.parameters()])
        model.set_logger(configure(str(OUT), ["csv", "tensorboard"]))
        model.learn(total_timesteps=STEPS)
        after = torch.cat([parameter.detach().flatten() for parameter in model.policy.parameters()])
        delta = float(torch.linalg.vector_norm(after - before))
        if delta <= 0 or model.num_timesteps < STEPS:
            raise RuntimeError("PPO updates did not complete")
        model.save(checkpoint)
        checkpoint.with_suffix(".json").write_text(json.dumps({
            "schema": 1, "algorithm": "PPO", "robot": "ur5e", "task": "cup_plate",
            "seed": SEED, "timesteps": model.num_timesteps, "sha256": sha256(checkpoint),
            "parameter_delta_l2": delta, "initialization_sha256": source_hash,
            "initialization_source": SOURCE_URL,
            "training": {"learning_rate": 2e-5, "n_envs": 4, "n_steps": 256, "batch_size": 128,
                         "ordinary_starts": 1.0, "max_steps": 400, "initial_noise_scale": 0.5},
        }, indent=2), encoding="utf-8")
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=OUT / "initial.zip")
    options = parser.parse_args()
    checkpoint = OUT / "last.zip"
    if checkpoint.is_file():
        load_rl(checkpoint, "ur5e", "cup_plate")
    else:
        train(options.source, checkpoint)
    result = evaluate("tune_ppo_transfer_base", "rl", checkpoint, TUNE_SEED)
    require_admission("ppo_transfer", result)
    if not (RUN / "expert.json").is_file():
        select_expert("ppo_transfer", checkpoint)


if __name__ == "__main__":
    main()
