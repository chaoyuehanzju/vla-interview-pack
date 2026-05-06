#!/usr/bin/env python3
"""Doctor for official algorithms deployed into robot simulators."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / "sim_policy_stack"
CONDA_ENV = "vla"
GIT = "/home/ubuntu2204/anaconda3/bin/git"


COMMANDS = {
    "maniskill_random_video": (
        "conda run --no-capture-output -n vla python "
        "third_party/ManiSkill/mani_skill/examples/demo_random_action.py "
        "-e PushCube-v1 -o state -b cpu -rb cpu --render-mode rgb_array "
        "--record-dir outputs/maniskill/random_action_pushcube -s 0 --quiet"
    ),
    "maniskill_ppo_train_smoke": (
        "cd third_party/ManiSkill/examples/baselines/ppo && "
        "conda run --no-capture-output -n vla python ppo.py --env_id=PushCube-v1 "
        "--num_envs=16 --num_eval_envs=1 --total_timesteps=5120 --eval_freq=1 "
        "--num-steps=16 --num_eval_steps=50 --update_epochs=2 --num_minibatches=4 "
        "--exp_name=vla_smoke"
    ),
    "maniskill_ppo_eval": (
        "cd third_party/ManiSkill/examples/baselines/ppo && "
        "GIT_PYTHON_GIT_EXECUTABLE=/home/ubuntu2204/anaconda3/bin/git "
        "conda run --no-capture-output -n vla python ppo.py --env_id=PushCube-v1 "
        "--evaluate --checkpoint=/home/ubuntu2204/projects/vla/outputs/maniskill/ppo_vla_smoke/final_ckpt.pt "
        "--num_eval_envs=1 --num_eval_steps=80 --exp_name=vla_smoke_eval"
    ),
    "maniskill_motionplanning_pickcube_success": (
        "GIT_PYTHON_GIT_EXECUTABLE=/home/ubuntu2204/anaconda3/bin/git "
        "conda run --no-capture-output -n vla python "
        "third_party/ManiSkill/mani_skill/examples/motionplanning/panda/run.py "
        "-e PickCube-v1 -n 3 --only-count-success --save-video "
        "--record-dir outputs/maniskill/motionplanning_pickcube_long "
        "--traj-name pickcube_success --sim-backend cpu --render-mode rgb_array"
    ),
    "maniskill_motionplanning_pushcube_success": (
        "GIT_PYTHON_GIT_EXECUTABLE=/home/ubuntu2204/anaconda3/bin/git "
        "conda run --no-capture-output -n vla python "
        "third_party/ManiSkill/mani_skill/examples/motionplanning/panda/run.py "
        "-e PushCube-v1 -n 3 --only-count-success --save-video "
        "--record-dir outputs/maniskill/motionplanning_pushcube_long "
        "--traj-name pushcube_success --sim-backend cpu --render-mode rgb_array"
    ),
    "maniskill_ppo_train_2m_official": (
        "cd third_party/ManiSkill/examples/baselines/ppo && "
        "GIT_PYTHON_GIT_EXECUTABLE=/home/ubuntu2204/anaconda3/bin/git "
        "conda run --no-capture-output -n vla python ppo.py "
        "--env_id=PushCube-v1 --num_envs=2048 --update_epochs=8 "
        "--num_minibatches=32 --total_timesteps=2000000 --eval_freq=10 "
        "--num-steps=20 --num_eval_envs=1 --num_eval_steps=1000 "
        "--exp_name=ppo_pushcube_2m_official"
    ),
    "maniskill_ppo_eval_2m_official": (
        "cd third_party/ManiSkill/examples/baselines/ppo && "
        "GIT_PYTHON_GIT_EXECUTABLE=/home/ubuntu2204/anaconda3/bin/git "
        "conda run --no-capture-output -n vla python ppo.py "
        "--env_id=PushCube-v1 --evaluate "
        "--checkpoint=runs/ppo_pushcube_2m_official/final_ckpt.pt "
        "--num_eval_envs=1 --num_eval_steps=1000 "
        "--exp_name=ppo_pushcube_2m_official_eval"
    ),
    "robosuite_random_video": (
        "PYTHONPATH=third_party/robosuite MUJOCO_GL=egl "
        "conda run --no-capture-output -n vla python scripts/robosuite_official_rollout.py"
    ),
    "robomimic_bc_config": (
        "PYTHONPATH=third_party/robomimic conda run --no-capture-output -n vla "
        "python -c \"from robomimic.config import config_factory; "
        "import robomimic.utils.obs_utils as ObsUtils; "
        "cfg=config_factory('bc'); ObsUtils.initialize_obs_utils_with_config(cfg); "
        "print('robomimic official algo', cfg.algo_name)\""
    ),
    "robomimic_lift_dataset_info": (
        "PYTHONPATH=third_party/robomimic conda run --no-capture-output -n vla python "
        "third_party/robomimic/robomimic/scripts/get_dataset_info.py "
        "--dataset datasets/robomimic/lift/ph/low_dim_v15.hdf5 --verbose"
    ),
    "robomimic_lift_bc_train_100e": (
        "PYTHONPATH=third_party/robomimic:third_party/robosuite MUJOCO_GL=egl "
        "conda run --no-capture-output -n vla python "
        "third_party/robomimic/robomimic/scripts/train.py "
        "--config configs/robomimic_lift_ph_lowdim_bc_100e.json"
    ),
    "libero_benchmark": (
        "PYTHONPATH=third_party/LIBERO conda run --no-capture-output -n vla "
        "python -c \"from libero.libero import benchmark; "
        "b=benchmark.get_benchmark('libero_spatial')(); "
        "print('libero_spatial tasks', b.n_tasks)\""
    ),
    "isaaclab_list_envs_after_runtime_install": (
        "cd third_party/IsaacLab && ./isaaclab.sh -p scripts/environments/list_envs.py"
    ),
    "isaaclab_rsl_rl_train_smoke_after_runtime_install": (
        "cd third_party/IsaacLab && ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py "
        "--task Isaac-Reach-Franka-v0 --num_envs 32 --max_iterations 20 --headless"
    ),
    "isaaclab_rsl_rl_play_after_runtime_install": (
        "cd third_party/IsaacLab && ./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py "
        "--task Isaac-Reach-Franka-v0 --num_envs 1 --checkpoint <checkpoint.pt>"
    ),
    "isaaclab_robomimic_train_after_runtime_install": (
        "cd third_party/IsaacLab && ./isaaclab.sh -p scripts/imitation_learning/robomimic/train.py "
        "--task <isaaclab_task> --dataset <dataset.hdf5>"
    ),
    "isaaclab_sim2sim_after_runtime_install": (
        "cd third_party/IsaacLab && ./isaaclab.sh -p scripts/sim2sim_transfer/rsl_rl_transfer.py "
        "--config scripts/sim2sim_transfer/config/newton_to_physx_go2.yaml"
    ),
}


def run(cmd: str, timeout: int = 30) -> dict[str, Any]:
    try:
        proc = subprocess.run(
            ["bash", "-lc", cmd],
            cwd=ROOT,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
        output = clean_output(proc.stdout)
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "output": output[-4000:],
        }
    except subprocess.TimeoutExpired as exc:
        output = clean_output(exc.stdout if isinstance(exc.stdout, str) else "")
        return {"ok": False, "returncode": 124, "output": output[-4000:], "timeout": True}


def clean_output(text: str) -> str:
    lines = []
    for line in text.splitlines():
        if "libtinfo.so.6: no version information available" in line:
            continue
        lines.append(line)
    return "\n".join(lines).strip()


def evidence(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    return lines[-1][:140]


def git_status(path: str, expected_remote: str) -> dict[str, Any]:
    repo = ROOT / path
    if not (repo / ".git").exists():
        return {"ok": False, "path": path, "status": "missing"}
    remote = run(f"{GIT} -C {repo} remote -v", timeout=10)
    head = run(f"{GIT} -C {repo} rev-parse --short HEAD", timeout=10)
    return {
        "ok": remote["ok"] and expected_remote in remote["output"],
        "path": path,
        "head": head["output"],
        "expected_remote": expected_remote,
    }


def path_status(path: str) -> dict[str, Any]:
    p = ROOT / path
    return {
        "path": path,
        "ok": p.exists(),
        "bytes": p.stat().st_size if p.exists() and p.is_file() else None,
    }


def glob_status(pattern: str) -> dict[str, Any]:
    matches = sorted(ROOT.glob(pattern))
    first = matches[0] if matches else None
    return {
        "path": pattern,
        "ok": first is not None,
        "matches": len(matches),
        "first_match": first.relative_to(ROOT).as_posix() if first else None,
        "bytes": first.stat().st_size if first and first.is_file() else None,
    }


def import_status(module: str) -> dict[str, Any]:
    cmd = (
        f"conda run --no-capture-output -n {CONDA_ENV} python -c "
        f"\"import importlib, importlib.util; m={module!r}; "
        "spec=importlib.util.find_spec(m); "
        "print(m, 'missing' if spec is None else 'ok'); "
        "importlib.import_module(m) if spec is not None else None\""
    )
    result = run(cmd, timeout=20)
    result["ok"] = f"{module} ok" in result.get("output", "")
    return result


def build_report() -> dict[str, Any]:
    report: dict[str, Any] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "repos": {
            "ManiSkill": git_status("third_party/ManiSkill", "https://github.com/haosulab/ManiSkill.git"),
            "robosuite": git_status("third_party/robosuite", "https://github.com/ARISE-Initiative/robosuite.git"),
            "robomimic": git_status("third_party/robomimic", "https://github.com/ARISE-Initiative/robomimic.git"),
            "LIBERO": git_status("third_party/LIBERO", "https://github.com/Lifelong-Robot-Learning/LIBERO.git"),
            "IsaacLab": git_status("third_party/IsaacLab", "https://github.com/isaac-sim/IsaacLab.git"),
        },
        "imports": {
            "mani_skill": import_status("mani_skill"),
            "sapien": import_status("sapien"),
            "robosuite": import_status("robosuite"),
            "robomimic": import_status("robomimic"),
            "libero": import_status("libero"),
            "isaacsim": import_status("isaacsim"),
        },
        "assets": {
            "maniskill_random_video": path_status("outputs/maniskill/random_action_pushcube/0.mp4"),
            "maniskill_ppo_smoke_ckpt": path_status("outputs/maniskill/ppo_vla_smoke/final_ckpt.pt"),
            "maniskill_ppo_smoke_eval_video": path_status("outputs/maniskill/ppo_vla_smoke/test_videos/0.mp4"),
            "maniskill_motionplanning_pickcube_long_video": path_status(
                "outputs/maniskill/motionplanning_pickcube_long/pickcube_success_slow_concat.mp4"
            ),
            "maniskill_motionplanning_pushcube_long_video": path_status(
                "outputs/maniskill/motionplanning_pushcube_long/pushcube_success_slow_concat.mp4"
            ),
            "maniskill_ppo_2m_ckpt": path_status("outputs/maniskill/ppo_pushcube_2m_official/final_ckpt.pt"),
            "maniskill_ppo_2m_long_video": path_status(
                "outputs/maniskill/ppo_pushcube_2m_official/ppo_pushcube_2m_success_slow_concat.mp4"
            ),
            "robomimic_lift_ph_lowdim_dataset": path_status("datasets/robomimic/lift/ph/low_dim_v15.hdf5"),
            "robomimic_lift_bc_epoch100_ckpt": glob_status(
                "outputs/robomimic/trained_models/robomimic_lift_ph_lowdim_bc_100e/*/models/model_epoch_100.pth"
            ),
            "robomimic_lift_bc_epoch100_long_video": path_status(
                "outputs/robomimic/robomimic_lift_bc_epoch100_success_slow.mp4"
            ),
            "robosuite_random_video": path_status("outputs/robosuite/random_lift_panda.mp4"),
            "smolvla_libero_video": path_status(
                "outputs/full_rollouts/smolvla_libero_spatial_task0_cuda/videos/libero_spatial_0/eval_episode_0.mp4"
            ),
        },
        "official_commands": COMMANDS,
        "notes": {
            "maniskill": "Random and 5120-step PPO smoke videos are chain checks. Presentation assets now use official motion-planning successes and a 2M-step official PPO PushCube policy.",
            "robosuite": "Random Lift/Panda video is an environment check; learned robosuite policy evidence is provided by robomimic BC on the official Lift PH dataset.",
            "robomimic": "Official Lift PH low_dim dataset is cached locally; BC 100-epoch training produced a success-1.0 rollout video and checkpoint.",
            "libero": "SmolVLA full rollout already uses LIBERO/robosuite/MuJoCo closed loop.",
            "isaaclab": "Source is cloned; Isaac Sim runtime is intentionally not installed in vla because Isaac Lab requires a matched heavy Isaac Sim stack.",
        },
    }
    report["commands_check"] = {
        "robomimic_bc_config": run(COMMANDS["robomimic_bc_config"], timeout=30),
        "libero_benchmark": run(COMMANDS["libero_benchmark"], timeout=40),
    }
    return report


def write_markdown(report: dict[str, Any]) -> None:
    lines = [
        "# Sim Policy Stack Doctor",
        "",
        f"> Generated: {report['generated_at']}",
        "",
        "## Repository Provenance",
        "",
        "| Repo | Status | Path | Head |",
        "|------|--------|------|------|",
    ]
    for name, item in report["repos"].items():
        lines.append(f"| {name} | {'READY' if item.get('ok') else 'BLOCKED'} | `{item.get('path')}` | `{item.get('head', '')}` |")

    lines.extend(["", "## Runtime Imports", "", "| Module | Status | Evidence |", "|--------|--------|----------|"])
    for name, item in report["imports"].items():
        lines.append(f"| `{name}` | {'READY' if item.get('ok') else 'MISSING'} | `{evidence(item.get('output', ''))}` |")

    lines.extend(["", "## Generated Evidence", "", "| Artifact | Status | Path |", "|----------|--------|------|"])
    for name, item in report["assets"].items():
        lines.append(f"| {name} | {'READY' if item.get('ok') else 'TODO'} | `{item['path']}` |")

    lines.extend(["", "## Official Commands", ""])
    for name, cmd in report["official_commands"].items():
        lines.extend([f"### {name}", "", "```bash", cmd, "```", ""])

    lines.extend(["## Notes", ""])
    for name, note in report["notes"].items():
        lines.append(f"- {name}: {note}")
    lines.append("")

    (OUTPUT_DIR / "sim_policy_stack_status.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-only", action="store_true")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report = build_report()
    (OUTPUT_DIR / "sim_policy_stack_status.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if not args.json_only:
        write_markdown(report)
        print(f"[sim-policy-stack] wrote {OUTPUT_DIR.relative_to(ROOT)}/sim_policy_stack_status.md")


if __name__ == "__main__":
    main()
