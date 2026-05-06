#!/usr/bin/env python3
"""Audit official/open-source provenance for the VLA reproduction workspace."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / "official_sources"
ROS_SETUP = "/opt/ros/humble/setup.bash"
GIT = shutil.which("git") or "/home/ubuntu2204/anaconda3/bin/git"

GIT_REPOS = [
    ("LeRobot", "third_party/lerobot", "https://github.com/huggingface/lerobot.git"),
    ("ACT", "third_party/act", "https://github.com/tonyzhaozh/act.git"),
    (
        "Diffusion Policy",
        "third_party/diffusion_policy",
        "https://github.com/real-stanford/diffusion_policy.git",
    ),
    ("OpenVLA", "third_party/openvla", "https://github.com/openvla/openvla.git"),
    ("OpenPI", "third_party/openpi", "https://github.com/Physical-Intelligence/openpi.git"),
    ("LIBERO", "third_party/LIBERO", "https://github.com/Lifelong-Robot-Learning/LIBERO.git"),
    ("ManiSkill", "third_party/ManiSkill", "https://github.com/haosulab/ManiSkill.git"),
    ("robomimic", "third_party/robomimic", "https://github.com/ARISE-Initiative/robomimic.git"),
    ("robosuite", "third_party/robosuite", "https://github.com/ARISE-Initiative/robosuite.git"),
    ("IsaacLab", "third_party/IsaacLab", "https://github.com/isaac-sim/IsaacLab.git"),
    ("MuJoCo", "third_party/mujoco", "https://github.com/google-deepmind/mujoco.git"),
    (
        "MuJoCo Menagerie UR5e",
        "third_party/mujoco_menagerie",
        "https://github.com/google-deepmind/mujoco_menagerie.git",
    ),
    ("OMPL", "third_party/ompl", "https://github.com/ompl/ompl.git"),
    ("PythonRobotics", "third_party/PythonRobotics", "https://github.com/AtsushiSakai/PythonRobotics.git"),
]

ROS_PACKAGES = [
    ("ur_description", "ros-humble-ur-description", "Official Universal Robots ROS2 descriptions"),
    ("ur_moveit_config", "ros-humble-ur-moveit-config", "Official Universal Robots MoveIt2 config"),
    ("ur_robot_driver", "ros-humble-ur-robot-driver", "Official Universal Robots ROS2 driver"),
    ("moveit_ros_move_group", "ros-humble-moveit-ros-move-group", "MoveIt2 planning action server"),
    ("gazebo_ros", "ros-humble-gazebo-ros-pkgs", "Gazebo Classic ROS2 integration"),
    ("nav2_bringup", "ros-humble-nav2-bringup", "Nav2 packaged TurtleBot3/Gazebo assets"),
]

OFFICIAL_ASSETS = [
    (
        "MuJoCo Menagerie UR5e XML",
        "third_party/mujoco_menagerie/universal_robots_ur5e/ur5e.xml",
        "google-deepmind/mujoco_menagerie sparse checkout",
    ),
    (
        "MuJoCo Menagerie UR5e scene",
        "third_party/mujoco_menagerie/universal_robots_ur5e/scene.xml",
        "google-deepmind/mujoco_menagerie sparse checkout",
    ),
    (
        "Nav2 TurtleBot3 Waffle model",
        "/opt/ros/humble/share/nav2_bringup/worlds/waffle.model",
        "ROS2 nav2_bringup package",
    ),
    (
        "UR ROS2 xacro",
        "/opt/ros/humble/share/ur_description/urdf/ur.urdf.xacro",
        "ros-humble-ur-description",
    ),
    (
        "UR MoveIt SRDF xacro",
        "/opt/ros/humble/share/ur_moveit_config/srdf/ur.srdf.xacro",
        "ros-humble-ur-moveit-config",
    ),
]

CHECKPOINTS = [
    (
        "ACT ALOHA transfer cube",
        "checkpoints/hf/lerobot__act_aloha_sim_transfer_cube_human_migrated",
        "lerobot/act_aloha_sim_transfer_cube_human",
    ),
    (
        "Diffusion Policy PushT",
        "checkpoints/hf/lerobot__diffusion_pusht_migrated",
        "lerobot/diffusion_pusht",
    ),
    (
        "SmolVLA LIBERO",
        "checkpoints/hf/lerobot__smolvla_libero",
        "lerobot/smolvla_libero",
    ),
]

ROLLOUTS = [
    (
        "ACT ALOHA full rollout",
        "outputs/full_rollouts/act_aloha_transfer_cube_cuda_seed1001/videos/aloha_0/eval_episode_0.mp4",
    ),
    (
        "Diffusion PushT full rollout",
        "outputs/full_rollouts/diffusion_pusht_migrated_cuda/videos/pusht_0/eval_episode_0.mp4",
    ),
    (
        "SmolVLA LIBERO full rollout",
        "outputs/full_rollouts/smolvla_libero_spatial_task0_cuda/videos/libero_spatial_0/eval_episode_0.mp4",
    ),
]

SIM_POLICY_EVIDENCE = [
    (
        "ManiSkill official random PushCube video",
        "outputs/maniskill/random_action_pushcube/0.mp4",
    ),
    (
        "ManiSkill official PPO smoke checkpoint",
        "outputs/maniskill/ppo_vla_smoke/final_ckpt.pt",
    ),
    (
        "ManiSkill official PPO evaluation video",
        "outputs/maniskill/ppo_vla_smoke/test_videos/0.mp4",
    ),
    (
        "ManiSkill official PickCube motion-planning success video",
        "outputs/maniskill/motionplanning_pickcube_long/pickcube_success_slow_concat.mp4",
    ),
    (
        "ManiSkill official PushCube motion-planning success video",
        "outputs/maniskill/motionplanning_pushcube_long/pushcube_success_slow_concat.mp4",
    ),
    (
        "ManiSkill official PPO 2M PushCube checkpoint",
        "outputs/maniskill/ppo_pushcube_2m_official/final_ckpt.pt",
    ),
    (
        "ManiSkill official PPO 2M PushCube success video",
        "outputs/maniskill/ppo_pushcube_2m_official/ppo_pushcube_2m_success_slow_concat.mp4",
    ),
    (
        "robosuite official Lift/Panda rollout video",
        "outputs/robosuite/random_lift_panda.mp4",
    ),
    (
        "robomimic official Lift PH low_dim dataset",
        "datasets/robomimic/lift/ph/low_dim_v15.hdf5",
    ),
    (
        "robomimic official BC Lift checkpoint",
        "outputs/robomimic/trained_models/robomimic_lift_ph_lowdim_bc_100e/20260506171412/models/model_epoch_100.pth",
    ),
    (
        "robomimic official BC Lift success video",
        "outputs/robomimic/robomimic_lift_bc_epoch100_success_slow.mp4",
    ),
]

PROVISIONAL_LOCAL = [
    ("assets/ur5/ur5.urdf", "local handwritten URDF, deprecated; no active ROS2/MoveIt entrypoint should use it"),
    ("assets/ur5/scene_ur5_tabletop.xml", "local handwritten MuJoCo XML, deprecated"),
    ("assets/mujoco_menagerie/", "old asset copy without git provenance; use third_party/mujoco_menagerie instead"),
    ("scripts/reproduce_classic_models.py", "teaching/smoke code only, not paper-level official reproduction"),
    ("05_rl_il/", "local teaching implementations for model-shape and training-loop study"),
    ("03_planning/", "local teaching planners; official planning demos should use OMPL/MoveIt or PythonRobotics"),
    ("04_control/", "local teaching controllers; official/simulator execution should use ROS2 control or upstream envs"),
]

CODE_SUFFIXES = {
    ".py",
    ".launch.py",
    ".xml",
    ".xacro",
    ".yaml",
    ".yml",
    ".sdf",
    ".world",
    ".urdf",
}
EXCLUDE_PARTS = {".git", "outputs", "third_party", "ros2_ws/build", "ros2_ws/install"}


def clean_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in [
        "LD_LIBRARY_PATH",
        "PYTHONPATH",
        "CONDA_PREFIX",
        "CONDA_DEFAULT_ENV",
        "CONDA_PYTHON_EXE",
        "PYTHONHOME",
    ]:
        env.pop(key, None)
    env["PATH"] = "/opt/ros/humble/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    return env


def run(cmd: list[str], cwd: Path = ROOT, timeout: int = 20) -> tuple[bool, str]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=cwd,
            env=clean_env(),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    except Exception as exc:
        return False, str(exc)
    return proc.returncode == 0, proc.stdout.strip()


def bash(script: str, timeout: int = 20) -> tuple[bool, str]:
    return run(["bash", "-lc", script], timeout=timeout)


def rel_or_abs(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else ROOT / candidate


def git_info(name: str, rel_path: str, expected_remote: str) -> dict[str, Any]:
    path = ROOT / rel_path
    if not (path / ".git").exists():
        return {
            "name": name,
            "kind": "git_repo",
            "path": rel_path,
            "status": "missing",
            "expected_remote": expected_remote,
        }

    _, remotes = run([GIT, "-C", str(path), "remote", "-v"])
    _, head = run([GIT, "-C", str(path), "rev-parse", "--short", "HEAD"])
    remote_ok = expected_remote in remotes
    return {
        "name": name,
        "kind": "git_repo",
        "path": rel_path,
        "status": "ready" if remote_ok else "remote_mismatch",
        "expected_remote": expected_remote,
        "head": head,
        "remotes": remotes.splitlines(),
    }


def ros_pkg_info(pkg: str, apt_name: str, role: str) -> dict[str, Any]:
    ok, prefix = bash(f"source {ROS_SETUP} && ros2 pkg prefix {pkg}", timeout=12)
    _, version = run(["dpkg-query", "-W", "-f=${Version}", apt_name], timeout=12)
    return {
        "name": pkg,
        "kind": "ros_package",
        "apt": apt_name,
        "role": role,
        "status": "ready" if ok else "missing",
        "prefix": prefix if ok else "",
        "version": version,
    }


def path_item(name: str, path: str, source: str, kind: str = "asset") -> dict[str, Any]:
    p = rel_or_abs(path)
    return {
        "name": name,
        "kind": kind,
        "path": path,
        "source": source,
        "status": "ready" if p.exists() else "missing",
        "bytes": p.stat().st_size if p.exists() and p.is_file() else None,
    }


def checkpoint_item(name: str, rel_path: str, source: str) -> dict[str, Any]:
    p = ROOT / rel_path
    required = ["config.json", "model.safetensors"]
    missing = [item for item in required if not (p / item).exists()]
    return {
        "name": name,
        "kind": "hf_checkpoint",
        "path": rel_path,
        "source": source,
        "status": "ready" if p.exists() and not missing else "missing_or_partial",
        "missing": missing,
    }


def should_scan(path: Path) -> bool:
    rel = path.relative_to(ROOT).as_posix()
    if rel == "scripts/official_source_audit.py":
        return False
    if any(part in rel for part in EXCLUDE_PARTS):
        return False
    return path.is_file() and (path.suffix in CODE_SUFFIXES or rel.endswith(".launch.py"))


def active_code_references() -> list[dict[str, Any]]:
    patterns = ["assets/ur5/", "ur5.urdf", "scene_ur5_tabletop.xml", "assets/mujoco_menagerie/"]
    refs: list[dict[str, Any]] = []
    for path in ROOT.rglob("*"):
        if not should_scan(path):
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for pattern in patterns:
            if pattern in text:
                refs.append({"path": path.relative_to(ROOT).as_posix(), "pattern": pattern})
                break
    return refs


def build_report() -> dict[str, Any]:
    official_items: list[dict[str, Any]] = []
    official_items.extend(git_info(*item) for item in GIT_REPOS)
    official_items.extend(ros_pkg_info(*item) for item in ROS_PACKAGES)
    official_items.extend(path_item(*item) for item in OFFICIAL_ASSETS)
    official_items.extend(checkpoint_item(*item) for item in CHECKPOINTS)
    official_items.extend(path_item(name, path, "local full rollout output", "rollout_video") for name, path in ROLLOUTS)
    official_items.extend(
        path_item(name, path, "generated by official simulator/baseline route", "sim_policy_evidence")
        for name, path in SIM_POLICY_EVIDENCE
    )

    refs = active_code_references()
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "official_ready": sum(1 for item in official_items if item["status"] == "ready"),
        "official_total": len(official_items),
        "official_items": official_items,
        "provisional_local": [
            {
                "path": path,
                "status": "present" if rel_or_abs(path).exists() else "not_present",
                "note": note,
            }
            for path, note in PROVISIONAL_LOCAL
        ],
        "deprecated_active_code_references": refs,
        "deprecated_active_code_clean": len(refs) == 0,
    }


def write_markdown(report: dict[str, Any]) -> None:
    lines = [
        "# Official Source Audit",
        "",
        f"> Generated: {report['generated_at']}",
        "",
        f"Official/open-source ready: {report['official_ready']} / {report['official_total']}",
        "",
        "## Rule",
        "",
        "Local code is glue, validation, visualization, or teaching smoke unless it directly wraps an official repository, official package, official asset, or official checkpoint.",
        "",
        "## Official Items",
        "",
        "| Item | Kind | Status | Source / Path |",
        "|------|------|--------|---------------|",
    ]
    for item in report["official_items"]:
        source = item.get("source") or item.get("expected_remote") or item.get("apt") or item.get("path", "")
        lines.append(f"| {item['name']} | {item['kind']} | {item['status']} | `{source}` |")

    lines.extend(
        [
            "",
            "## Deprecated / Teaching-Only Local Items",
            "",
            "| Path | Status | Note |",
            "|------|--------|------|",
        ]
    )
    for item in report["provisional_local"]:
        lines.append(f"| `{item['path']}` | {item['status']} | {item['note']} |")

    lines.extend(
        [
            "",
            "## Deprecated Asset References In Active Code",
            "",
        ]
    )
    if report["deprecated_active_code_clean"]:
        lines.append("No active code references to deprecated local UR/Menagerie asset paths were found.")
    else:
        lines.extend(["| File | Pattern |", "|------|---------|"])
        for ref in report["deprecated_active_code_references"]:
            lines.append(f"| `{ref['path']}` | `{ref['pattern']}` |")

    lines.extend(
        [
            "",
            "## Current Migration Result",
            "",
            "- ROS2/RViz robot model now expands `/opt/ros/humble/share/ur_description/urdf/ur.urdf.xacro`.",
            "- MoveIt planning now uses official `ur_description` URDF and official `ur_moveit_config` SRDF/OMPL/kinematics files.",
            "- MuJoCo UR5e scripts now load `third_party/mujoco_menagerie/universal_robots_ur5e/ur5e.xml` from a sparse official git checkout.",
            "- ManiSkill runtime is installed in `vla`; official motion-planning success videos and a 2M-step PPO PushCube checkpoint/video are tracked.",
            "- robosuite Lift/Panda recording uses official robosuite task, robot model, controller, and MuJoCo physics; learned robosuite policy evidence is tracked through official robomimic BC.",
            "- robomimic official Lift PH low_dim dataset is cached locally; BC 100-epoch training produced a checkpoint and success rollout video.",
            "- IsaacLab source is cloned from `isaac-sim/IsaacLab`; runtime remains separate from `vla` until a matched Isaac Sim stack is installed.",
            "- Local BC/ACT/DP/RRT/MPC/PID implementations remain useful for learning, but they must not be described as paper-level official reproductions.",
            "",
        ]
    )
    (OUTPUT_DIR / "source_audit.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report = build_report()
    (OUTPUT_DIR / "source_audit.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    write_markdown(report)
    print(f"[official-source-audit] wrote {OUTPUT_DIR.relative_to(ROOT)}/source_audit.md")
    if not report["deprecated_active_code_clean"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
