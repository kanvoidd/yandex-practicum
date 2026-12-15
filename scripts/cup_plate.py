"""Run the UR5e cup_plate experiments and build the review bundle."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import shlex
import shutil
import subprocess
import sys
import time
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
RUN = Path("runs/cup_plate")
PUBLISHED_BUNDLE = Path("submission/ur5e-cup-plate-review.zip")
DATA = Path("data/ur5e/cup_plate")
RECIPE = Path("configs/ppo_calibrated.json")
SCENES = Path("configs/cup_plate_experiments.json")
TARGET = "ur5e/cup_plate"
PAIR = ("--robot", "ur5e", "--task", "cup_plate")
EPOCHS = 30
BC_RUNS = ("baseline", "proprio", "proprio_25", "robust")
TUNE_SEED = 50000
FINAL_SEED = 60000
EVAL_EPISODES = 50


def read(path):
    return Path(path).read_text(encoding="utf-8")


def load(path):
    return json.loads(read(path))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def command(label, module, *args, cwd=ROOT):
    log = RUN / "logs" / f"{label}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-u", "-m", module, *map(str, args)]
    with log.open("a", encoding="utf-8") as stream:
        line = shlex.join(["python", "-m", module, *map(str, args)])
        print(f"{label}: {line}", flush=True)
        print(line, file=stream, flush=True)
        started = time.monotonic()
        result = subprocess.run(argv, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT)
        print(f"exit={result.returncode}; seconds={time.monotonic() - started:.1f}", file=stream)
    if result.returncode:
        raise RuntimeError(f"{label} failed; see {log}")


def prepare():
    parameters = {}
    for group, factors in load(SCENES).items():
        for factor, value in factors.items():
            parameters[group, factor] = RUN / "parameters" / f"{group}_{factor}.json"
            save(parameters[group, factor], value)
    save(RUN / "parameters/my_training_scenes.json", list(load(SCENES)["train"].values()))
    save(RUN / "train_25.json", sorted(random.Random(42).sample(range(100), 25)))
    recipe = load(RECIPE)
    stage_id = recipe["outputs"][TARGET]
    stage = next(node for node in recipe["stages"] if node["id"] == stage_id)
    old_lr = stage["train"]["learning_rate"]
    stage["train"]["learning_rate"] = old_lr / 2
    save(RUN / "ppo_variant.json", recipe)
    save(RUN / "ppo_comparison.json", dict(stage=stage_id, official_lr=old_lr, variant_lr=old_lr / 2))
    return parameters, stage_id


def evaluate(label, kind, checkpoint, seed, parameters=None, episodes=EVAL_EPISODES, videos=None):
    path = RUN / "eval" / f"{label}.json"
    expected_seeds = list(range(seed, seed + episodes))
    expected_parameters = load(parameters) if parameters else {}
    if path.is_file():
        try:
            existing = load(path)
        except json.JSONDecodeError:
            existing = {}
        if (existing.get("kind") == kind and existing.get("checkpoint_sha256") == digest(checkpoint)
                and existing.get("robot") == PAIR[1] and existing.get("task") == PAIR[3]
                and existing.get("max_steps") == 1000
                and existing.get("parameters") == expected_parameters and existing.get("n") == episodes
                and [row["seed"] for row in existing.get("episodes", [])] == expected_seeds
                and (not videos or all((videos / f"ur5e_cup_plate_{i}.mp4").is_file()
                                       for i in expected_seeds))):
            return existing
    flags = []
    if parameters:
        flags.extend(("--parameters", parameters))
    if videos:
        flags.extend(("--video-dir", videos))
    command(label, "physical_ai.evaluate", *PAIR, "--kind", kind, "--checkpoint", checkpoint,
            "--episodes", episodes, "--seed", seed, "--out", path, *flags)
    result = load(path)
    if result["n"] != episodes or [row["seed"] for row in result["episodes"]] != expected_seeds:
        raise ValueError(f"Incomplete or unpaired evaluation: {path}")
    return result


def require_admission(label, result):
    if result["successes"] < 40:
        raise RuntimeError(f"{label}: {result['successes']}/{result['n']}; need 40/50")


def reuse_stages(base, destination_root, original, parent):
    while parent:
        destination = destination_root / parent
        if not destination.exists():
            shutil.copytree(base / parent, destination)
        parent = original[parent].get("resume_from") or original[parent].get("transfer_from")


def select_expert(name, model):
    save(RUN / "expert.json", dict(name=name, checkpoint=model.as_posix(), sha256=digest(model)))


def train_ppo(final_stage):
    base, variant = RUN / "ppo", RUN / "ppo_variant"
    command("ppo", "physical_ai.train_curriculum", "--recipe", RECIPE, "--target", TARGET, "--out", base)
    original = {node["id"]: node for node in load(RECIPE)["stages"]}
    parent = original[final_stage].get("resume_from") or original[final_stage].get("transfer_from")
    reuse_stages(base, variant, original, parent)
    command("ppo_variant", "physical_ai.train_curriculum", "--recipe", RUN / "ppo_variant.json",
            "--target", TARGET, "--out", variant)
    candidates = {
        name: directory / load(directory / "outputs.json")[TARGET]["checkpoint"]
        for name, directory in (("ppo", base), ("ppo_variant", variant))
    }
    results = {name: evaluate(f"tune_{name}_base", "rl", model, TUNE_SEED)
               for name, model in candidates.items()}
    selected = max(results, key=lambda name: results[name]["successes"])
    if results[selected]["successes"] >= 40:
        select_expert(selected, candidates[selected])
    else:
        recover_ppo()


def recover_ppo():
    name = "ppo_recovery"
    directory = RUN / name
    original = {node["id"]: node for node in load(RECIPE)["stages"]}
    parent = "stage_002"
    nodes = [original[node] for node in ("stage_000", "stage_001", parent)]
    reuse_stages(RUN / "ppo", directory, original, parent)
    for phase in (174, 166, 158, 150, 140, 130, 120, 110, 100, 92, 84, 76, 64, 50, 35, 20, 10, 1, 0):
        key = f"phase_{phase:03d}"
        train = dict(
            original["stage_002"]["train"],
            curriculum_bank="assets/reset_states/ur5e_cup_plate_source_df07fc965843",
            curriculum_phase=phase,
            curriculum_window=12,
            total_steps=45000 if phase == 0 else 24000,
            n_envs=6,
            seed=1,
            learning_rate=0.00015,
            normal_fraction=0.15 if phase <= 10 else 0.0,
            max_steps=600,
        )
        nodes.append(dict(id=key, robot=PAIR[1], task=PAIR[3], resume_from=parent, train=train))
        parent = key
    recipe = RUN / f"{name}.json"
    save(recipe, dict(schema=1, stages=nodes, outputs={TARGET: parent}))
    command(name, "physical_ai.train_curriculum", "--recipe", recipe, "--target", TARGET, "--out", directory)
    model = directory / load(directory / "outputs.json")[TARGET]["checkpoint"]
    evaluation = evaluate(f"tune_{name}_base", "rl", model, TUNE_SEED)
    require_admission(name, evaluation)
    select_expert(name, model)


def collect(name, model, episodes, seed, attempts, *flags):
    directory = DATA / name
    manifest = directory / "manifest.json"
    if not manifest.exists():
        command(f"data_{name}", "physical_ai.data", *PAIR, "--checkpoint", model, "--out",
                directory, "--episodes", episodes, "--seed", seed, "--max-attempts", attempts, *flags)
    summary = load(manifest)
    records = [json.loads(line) for line in read(directory / "meta/provenance.jsonl").splitlines()]
    info = load(directory / "meta/info.json")
    expert_hash = digest(model)
    if (summary["accepted"] != episodes or len(records) != episodes
            or info["total_frames"] != sum(row["length"] for row in records)
            or any(row["source"] != "ppo" or row["expert_sha256"] != expert_hash
                   or not row["success"] or not seed <= row["seed"] < seed + attempts for row in records)):
        raise ValueError(f"Invalid or incomplete provenance: {directory}")
    return records


def train_bc(parameters):
    selection = load(RUN / "expert.json")
    expert = Path(selection["checkpoint"])
    if digest(expert) != selection["sha256"]:
        raise ValueError("Selected expert checkpoint has changed")
    command("snapshot_base", "physical_ai.scene_tools", *PAIR, "--snapshot", RUN / "scenes/base.png")
    for (group, factor), path in parameters.items():
        command(f"snapshot_{group}_{factor}", "physical_ai.scene_tools", *PAIR, "--parameters",
                path, "--snapshot", RUN / "scenes" / f"{group}_{factor}.png")
        if group == "train":
            label = f"admission_{factor}"
            require_admission(label, evaluate(label, "rl", expert, TUNE_SEED, path))
    with ThreadPoolExecutor(max_workers=2) as pool:
        train_data = pool.submit(collect, "train", expert, 100, 1000, 500)
        val_data = pool.submit(collect, "val", expert, 20, 10000, 100)
        augmented_data = pool.submit(
            collect, "augmented_train", expert, 100, 20000, 500,
            "--scene-bank", RUN / "parameters/my_training_scenes.json",
        )
        train_data.result()
        val_data.result()
        augmented = augmented_data.result()
    if {json.dumps(row["parameters"], sort_keys=True) for row in augmented} != {
        json.dumps(value, sort_keys=True) for value in load(SCENES)["train"].values()
    }:
        raise ValueError("Missing training scene in augmented demonstrations")
    def fit_bc(name):
        out = RUN / "bc" / name
        train = DATA / ("augmented_train" if name == "robust" else "train")
        flags = [] if name == "baseline" else ["--use-proprio"]
        if name == "proprio_25":
            flags.extend(("--train-episodes", RUN / "train_25.json"))
        history = out / "history.json"
        if not history.exists() or len(load(history)) != EPOCHS:
            command(f"bc_{name}", "physical_ai.bc", "--train-dir", train, "--val-dir",
                    DATA / "val", "--out", out, "--epochs", EPOCHS, "--seed", 0, *flags)
        return name, out / "best.ts"

    with ThreadPoolExecutor(max_workers=2) as pool:
        models = dict(rl=expert)
        models.update(pool.map(fit_bc, BC_RUNS))
    evaluate_policies(parameters, models)


def evaluate_policies(parameters, models):
    def evaluate_group(group, seed):
        for name, model in models.items():
            kind = "rl" if name == "rl" else "bc"
            base = evaluate(f"{group}_{name}_base", kind, model, seed)
            if group == "final":
                record_episode(f"{group}_{name}_base", kind, model, base)
            if name in ("proprio", "robust"):
                for factor in load(SCENES)[group]:
                    label = f"{group}_{name}_{factor}"
                    path = parameters[group, factor]
                    result = evaluate(label, kind, model, seed, path)
                    if group == "final":
                        record_episode(label, kind, model, result, path)

    with ThreadPoolExecutor(max_workers=2) as pool:
        tuning = pool.submit(evaluate_group, "tune", TUNE_SEED)
        final = pool.submit(evaluate_group, "final", FINAL_SEED)
        tuning.result()
        final.result()


def record_episode(label, kind, model, result, parameters=None):
    row = next((row for row in result["episodes"] if not row["success"]), result["episodes"][0])
    evaluate(f"video_{label}", kind, model, row["seed"], parameters, episodes=1, videos=RUN / "videos" / label)


def results():
    lines = [
        "## Измерения", "",
        f"PPO: {load(RUN / 'ppo_comparison.json')}.", "",
        f"Выбранный эксперт: {load(RUN / 'expert.json')}.", "",
        f"Python {platform.python_version()}, {platform.platform()}, CPU: {platform.processor()}.", "",
        "Точные версии библиотек: `runs/cup_plate/environment.txt`.", "",
    ]
    with (RUN / "eval_summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("split", "run", "seed", "successes", "episodes", "success_rate",
                         "wilson_95_low", "wilson_95_high"))
        for group in ("tune", "final", "admission"):
            lines.extend((f"### {group}", "", "| Прогон | Seed | Успехи | SR | 95% ДИ Уилсона | Разница с базой |",
                          "| --- | ---: | ---: | ---: | ---: | ---: |"))
            for path in sorted((RUN / "eval").glob(f"{group}_*.json")):
                row = load(path)
                seed = row["episodes"][0]["seed"]
                low, high = row["wilson_95"]
                writer.writerow((group, path.stem, seed, row["successes"], row["n"],
                                 row["success_rate"], low, high))
                base = path.with_stem(path.stem.rsplit("_", 1)[0] + "_base")
                delta = row["successes"] - load(base)["successes"] if base != path and base.is_file() else None
                difference = f"{delta:+d}" if delta is not None else ""
                lines.append(f"| [{path.stem}]({path.as_posix()}) | {seed} | "
                             f"{row['successes']}/{row['n']} | {row['success_rate']:.1%} | "
                             f"{low:.1%} … {high:.1%} | {difference} |")
            lines.append("")
    lines.extend(("### Данные LeRobot v3", "", "| Набор | Эпизоды | Кадры | Сбор |",
                  "| --- | ---: | ---: | ---: |"))
    for path in (DATA / "train", DATA / "val", DATA / "augmented_train"):
        manifest = load(path / "manifest.json")
        info = load(path / "meta/info.json")
        attempts = len(manifest["attempts"])
        accepted = manifest["accepted"]
        lines.append(f"| [{path.name}]({path.as_posix()}/manifest.json) | {accepted} | "
                     f"{info['total_frames']} | {accepted}/{attempts} ({accepted/attempts:.1%}) |")
    lines.extend(("", "Примеры provenance из каждого набора.", ""))
    for name in ("train", "val", "augmented_train"):
        path = DATA / name / "meta/provenance.jsonl"
        row = json.loads(read(path).splitlines()[0])
        lines.append(f"- [{name}]({path.as_posix()}) содержит эпизод с seed {row['seed']}, "
                     f"{row['length']} кадрами и параметрами `{json.dumps(row['parameters'])}`.")
    lines.extend(("", "### Ошибка BC на выбранной эпохе", "",
                  "| Модель | Эпоха | Train MSE | Val MSE | SHA-256 TorchScript |",
                  "| --- | ---: | ---: | ---: | --- |"))
    for name in ("baseline", "proprio", "proprio_25", "robust"):
        path = RUN / "bc" / name
        epoch = load(path / "best.json")["epoch"]
        row = load(path / "history.json")[epoch - 1]
        lines.append(f"| [{name}]({(path / 'history.json').as_posix()}) | {epoch} | "
                     f"{row['train_mse']:.6f} | {row['val_mse']:.6f} | `{digest(path / 'best.ts')}` |")
    lines.extend(("", "### Разницы в итоговой оценке", ""))
    comparisons = [
        ("Вклад проприоцепции", "proprio_base", "baseline_base"),
        ("Вклад объема обучающих данных", "proprio_base", "proprio_25_base"),
        ("Аугментация в базовой сцене", "robust_base", "proprio_base"),
        *((f"Аугментация в сцене {factor}", f"robust_{factor}", f"proprio_{factor}")
          for factor in load(SCENES)["final"]),
    ]
    for title, left, right in comparisons:
        a, b = (load(RUN / "eval" / f"final_{name}.json")["successes"] for name in (left, right))
        suffix = " Разница неразличима по правилу протокола." if abs(a - b) <= 2 else ""
        lines.append(f"- {title}. Разница составила {a - b:+d} успешных эпизодов из 50.{suffix}")
    (RUN / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    import importlib.metadata

    versions = sorted(f"{dist.metadata['Name']}=={dist.version}" for dist in importlib.metadata.distributions())
    (RUN / "environment.txt").write_text("\n".join(versions) + "\n", encoding="utf-8")


def pack():
    results()
    from tempfile import mkdtemp

    destination = Path(mkdtemp(prefix="submission-", dir=RUN)).resolve()
    tracked = subprocess.check_output(["git", "ls-files", "-z"]).decode().rstrip("\0").split("\0")
    for name in tracked:
        path = Path(name)
        if path != PUBLISHED_BUNDLE and path.is_file():
            target = destination / path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    for path in (DATA, *(RUN / name for name in (
        "parameters", "eval", "logs", "scenes", "videos", "ppo",
    ))):
        shutil.copytree(path, destination / path)
    shutil.copytree(
        RUN / "bc", destination / RUN / "bc",
        ignore=shutil.ignore_patterns("last.pt", "last.ts", "last.json"),
    )
    official_variant = RUN / "ppo_variant"
    variant_final = load(official_variant / "outputs.json")[TARGET]["source_stage"]
    shared = [path.name for path in official_variant.glob("stage_*") if path.name != variant_final]
    shutil.copytree(official_variant, destination / official_variant, ignore=shutil.ignore_patterns(*shared))
    recovery = RUN / "ppo_recovery"
    if (recovery / "outputs.json").is_file():
        shutil.copytree(
            recovery, destination / recovery,
            ignore=shutil.ignore_patterns("stage_000", "stage_001", "stage_002"),
        )
        shutil.copy2(recovery.with_suffix(".json"), destination / recovery.with_suffix(".json"))
    for name in ("ppo_guided", "ppo_approach", "ppo_transfer"):
        guided_directory = RUN / name
        if guided_directory.is_dir():
            shutil.copytree(guided_directory, destination / guided_directory)
    inspection = RUN / "inspection"
    if inspection.is_dir():
        shutil.copytree(inspection, destination / inspection)
    for name in ("expert.json", "ppo_comparison.json", "ppo_variant.json", "train_25.json",
                 "results.md", "eval_summary.csv", "environment.txt"):
        shutil.copy2(RUN / name, destination / RUN / name)
    manifest = load("submission.example.json")
    models = manifest["models"][0]
    expert = Path(load(RUN / "expert.json")["checkpoint"])
    for key, source in [("rl", expert), *((f"bc_{name}", RUN / "bc" / name / "best.ts")
                                         for name in ("baseline", "proprio", "robust"))]:
        target = Path(models[key])
        (destination / target).parent.mkdir(parents=True, exist_ok=True)
        for suffix in (source.suffix, ".json"):
            shutil.copy2(source.with_suffix(suffix), destination / target.with_suffix(suffix))
        command(f"submission_{key}", "physical_ai.evaluate", *PAIR, "--kind",
                "rl" if key == "rl" else "bc", "--checkpoint", target, "--episodes", 1,
                "--seed", 80000, "--out", RUN / "submission_checks" / f"{key}.json", cwd=destination)
        shutil.copy2(RUN / "logs" / f"submission_{key}.log", destination / RUN / "logs")
    save(destination / "submission.json", manifest)
    with (destination / "REPORT.md").open("w", encoding="utf-8") as stream:
        stream.write(read("REPORT.md") + "\n" + read(RUN / "results.md"))
    hashes = [f"{digest(path)}  {path.relative_to(destination).as_posix()}"
              for path in sorted(destination.rglob("*")) if path.is_file()]
    (destination / "SHA256SUMS").write_text("\n".join(hashes) + "\n", encoding="utf-8")
    archive = shutil.make_archive(str(RUN / "ur5e-cup-plate-review"), "zip", destination)
    with ZipFile(archive) as bundle:
        required = {"REPORT.md", "submission.json", "SHA256SUMS"}
        for key in ("rl", "bc_baseline", "bc_proprio", "bc_robust"):
            required.update((models[key], Path(models[key]).with_suffix(".json").as_posix()))
        if bundle.testzip() is not None or not required.issubset(bundle.namelist()):
            raise ValueError(f"Invalid submission ZIP: {archive}")
    print(f"{archive}  SHA-256 {digest(Path(archive))}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "ppo", "recovery", "bc", "evaluate", "package", "all"))
    stage = parser.parse_args().stage
    os.chdir(ROOT)
    os.environ.setdefault("MUJOCO_GL", "glfw" if os.name == "nt" else "osmesa")
    for name, value in {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "LP_NUM_THREADS": "2"}.items():
        os.environ.setdefault(name, value)
    parameters, final_stage = prepare()
    if stage in ("ppo", "all"):
        train_ppo(final_stage)
    if stage == "recovery":
        recover_ppo()
    if stage in ("bc", "all"):
        train_bc(parameters)
    if stage == "evaluate":
        selection = load(RUN / "expert.json")
        models = dict(rl=Path(selection["checkpoint"]))
        if digest(models["rl"]) != selection["sha256"]:
            raise ValueError("Selected expert checkpoint has changed")
        for name in BC_RUNS:
            path = RUN / "bc" / name
            if len(load(path / "history.json")) != EPOCHS:
                raise ValueError(f"Incomplete BC training: {path}")
            models[name] = path / "best.ts"
        evaluate_policies(parameters, models)
    if stage in ("package", "all"):
        pack()


if __name__ == "__main__":
    main()
