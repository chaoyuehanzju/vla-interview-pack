#!/usr/bin/env python3
"""Project inventory and reproduction helper for the VLA workspace."""

from __future__ import annotations

import argparse
import importlib.metadata as metadata
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def tool_path(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    for candidate in (
        Path.home() / "anaconda3" / "bin" / name,
        Path("/usr/bin") / name,
        Path("/bin") / name,
    ):
        if candidate.exists():
            return str(candidate)
    return None


def run(cmd: list[str], cwd: Path | None = None) -> str:
    resolved = tool_path(cmd[0])
    if resolved:
        cmd = [resolved, *cmd[1:]]
    try:
        completed = subprocess.run(
            cmd,
            cwd=cwd or ROOT,
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    except FileNotFoundError:
        return "missing"
    text = completed.stdout.strip()
    if completed.returncode != 0 and not text:
        return f"error({completed.returncode})"
    return text


def package_version(name: str) -> str:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "missing"


def repo_commit(path: Path) -> str:
    if not path.exists():
        return "missing"
    if tool_path("git") is None:
        return "git-missing"
    return run(["git", "rev-parse", "--short", "HEAD"], cwd=path).splitlines()[-1]


def first_useful_line(text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("["):
            return stripped
    return text.splitlines()[0] if text.splitlines() else text


def print_table(rows: list[tuple[str, str, str]]) -> None:
    widths = [0, 0, 0]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))
    for row in rows:
        print("  ".join(cell.ljust(widths[idx]) for idx, cell in enumerate(row)))


def cuda_summary() -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    try:
        import torch

        rows.append(("torch", torch.__version__, "ok"))
        rows.append(("cuda_available", str(torch.cuda.is_available()), ""))
        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            rows.append(("gpu", props.name, f"{props.total_memory / 1024**3:.1f} GB"))
    except Exception as exc:  # pragma: no cover - diagnostic path
        rows.append(("torch", "error", str(exc)))
    return rows


def inventory() -> None:
    print("# VLA workspace inventory")
    print(f"root: {ROOT}")
    print(f"python: {sys.version.split()[0]} ({sys.executable})")
    print(f"platform: {platform.platform()}")
    print(f"conda_env: {os.environ.get('CONDA_DEFAULT_ENV', 'unknown')}")
    print()

    print("## CUDA")
    print_table(cuda_summary())
    print()

    print("## Python packages")
    packages = [
        "numpy",
        "torch",
        "mujoco",
        "gymnasium",
        "lerobot",
        "transformers",
        "tokenizers",
        "peft",
        "timm",
        "bitsandbytes",
        "huggingface-hub",
    ]
    print_table([(pkg, package_version(pkg), "") for pkg in packages])
    print()

    print("## Third-party repos")
    repos = [
        "lerobot",
        "openvla",
        "openpi",
        "vlagents",
        "vla-evaluation-harness",
        "diffusion_policy",
        "act",
        "robomimic",
        "robosuite",
        "LIBERO",
        "ManiSkill",
        "PythonRobotics",
        "ompl",
    ]
    print_table([(name, str(ROOT / "third_party" / name), repo_commit(ROOT / "third_party" / name)) for name in repos])
    print()

    print("## Tooling")
    git = tool_path("git") or "missing"
    gh = tool_path("gh") or "missing"
    tool_rows = [
        ("gh", gh, first_useful_line(run(["gh", "--version"])) if gh != "missing" else "missing"),
        ("git", git, first_useful_line(run(["git", "--version"])) if git != "missing" else "missing"),
        ("browser-use", "conda env: browser-use", "run: conda run -n browser-use browser-use doctor"),
        ("agent-reach", str(Path.home() / ".agent-reach-venv/bin/agent-reach"), "run: ~/.agent-reach-venv/bin/agent-reach doctor"),
    ]
    print_table(tool_rows)
    print()

    print("## Key local artifacts")
    artifacts = [
        "outputs/ik_trajectory.png",
        "outputs/rrt_planning.png",
        "outputs/verify_all/training_curves.png",
        "outputs/verify_all/tiny_rollout.mp4",
        "outputs/classic_models/loss_curves.png",
        "outputs/classic_models/trajectory_comparison.png",
        "outputs/classic_models/classic_model_rollouts.mp4",
        "outputs/official_repos/official_repo_status.md",
        "assets/ur5e_figure8_tracking.mp4",
        "assets/pusht_eval_050000/eval_episode_0.mp4",
    ]
    print_table([(item, "exists" if (ROOT / item).exists() else "missing", "") for item in artifacts])


def model_matrix() -> None:
    rows = [
        ("Model", "Route", "Local recommendation"),
        ("Tiny VLA", "local script", "Run now for interface/PPT JSON"),
        ("SmolVLA", "LeRobot", "Primary real local VLA route on 8GB GPU"),
        ("OpenVLA-7B", "third_party/openvla", "Separate env or remote GPU"),
        ("OpenPI pi0/pi0.5", "third_party/openpi", "Use uv/Docker, do not patch main env"),
        ("Octo", "paper/code reference", "Compare in interview, lower priority"),
    ]
    print_table(rows)
    print()
    print("Recommended next command:")
    print(
        "conda run -n vla python 06_vla/unified_vla_inference.py "
        "--backend tiny --image outputs/verify_all/trajectory.png "
        "--instruction 'push the block to the green target' "
        "--output outputs/vla/tiny_action.json"
    )


def check_env() -> int:
    required = ["numpy", "torch", "mujoco", "lerobot", "transformers", "peft", "timm"]
    missing = [pkg for pkg in required if package_version(pkg) == "missing"]
    if missing:
        print("Missing packages:", ", ".join(missing))
        return 1
    print("Core VLA environment packages are present.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inventory")
    sub.add_parser("model-matrix")
    sub.add_parser("check-env")
    args = parser.parse_args()

    if args.command == "inventory":
        inventory()
        return 0
    if args.command == "model-matrix":
        model_matrix()
        return 0
    if args.command == "check-env":
        return check_env()
    raise ValueError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
