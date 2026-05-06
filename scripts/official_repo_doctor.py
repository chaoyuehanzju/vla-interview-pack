#!/usr/bin/env python3
"""Lightweight doctor for official third-party robotics/VLA repositories.

The goal is not to run full training or download model weights. It checks:
1. source checkout and commit,
2. import / CLI / tiny environment smoke tests,
3. explicit blockers that require isolated environments.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs" / "official_repos"


@dataclass
class RepoCheck:
    name: str
    path: str
    commit: str
    status: str
    check: str
    detail: str
    next_command: str


def run(cmd: str, timeout: int = 30) -> tuple[int, str]:
    env = os.environ.copy()
    try:
        completed = subprocess.run(
            cmd,
            cwd=ROOT,
            shell=True,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            executable="/bin/bash",
            env=env,
        )
        return completed.returncode, completed.stdout.strip()
    except subprocess.TimeoutExpired as exc:
        return 124, (exc.stdout or "") + "\nTIMEOUT"


def git_commit(path: Path) -> str:
    git = shutil.which("git")
    if git is None:
        for candidate in (
            Path.home() / "anaconda3" / "bin" / "git",
            Path("/usr/bin/git"),
            Path("/bin/git"),
        ):
            if candidate.exists():
                git = str(candidate)
                break
    if git is None:
        return "git-missing"
    code, out = run(f"{git} -C {path} rev-parse --short HEAD", timeout=10)
    if code != 0:
        return "missing"
    return out.splitlines()[-1].strip()


def summarize_output(text: str, max_chars: int = 900) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    text = "\n".join(lines[-12:])
    if len(text) > max_chars:
        return text[: max_chars - 3] + "..."
    return text


def check_repo(
    name: str,
    rel_path: str,
    command: str,
    next_command: str,
    timeout: int = 30,
    expected_failure_note: str | None = None,
) -> RepoCheck:
    path = ROOT / rel_path
    commit = git_commit(path)
    code, out = run(command, timeout=timeout)
    if code == 0:
        status = "PASS"
        detail = summarize_output(out) or "ok"
    elif expected_failure_note:
        status = "BLOCKED"
        detail = expected_failure_note + "\n" + summarize_output(out)
    else:
        status = "FAIL"
        detail = summarize_output(out)
    return RepoCheck(
        name=name,
        path=rel_path,
        commit=commit,
        status=status,
        check=command,
        detail=detail,
        next_command=next_command,
    )


def main() -> int:
    checks: list[RepoCheck] = []

    checks.append(
        check_repo(
            "LeRobot installed release",
            "third_party/lerobot",
            "conda run -n vla python -c \"import lerobot; import lerobot.policies as p; print('lerobot release ok', lerobot.__version__)\"",
            "conda run -n vla lerobot-train --help",
        )
    )
    checks.append(
        check_repo(
            "LeRobot source main",
            "third_party/lerobot",
            "PYTHONPATH=third_party/lerobot/src conda run -n vla python -c \"from lerobot.policies.smolvla import SmolVLAPolicy; print('source smolvla ok')\"",
            "conda create -n lerobot-src python=3.12 && conda run -n lerobot-src pip install -e 'third_party/lerobot[smolvla]'",
            expected_failure_note="Expected in main vla env: cloned LeRobot main currently uses Python 3.12 generic syntax; use installed release in vla or a py3.12 source env.",
        )
    )

    checks.append(
        check_repo(
            "ACT official",
            "third_party/act",
            "PYTHONPATH=third_party/act:third_party/act/detr conda run -n vla python -c \"import pyquaternion, rospkg; import policy; print('act official import ok')\"",
            "PYTHONPATH=third_party/act:third_party/act/detr conda run -n act_official python third_party/act/imitate_episodes.py ...",
        )
    )
    checks.append(
        check_repo(
            "Diffusion Policy official",
            "third_party/diffusion_policy",
            "PYTHONPATH=third_party/diffusion_policy conda run -n vla python -c \"from diffusion_policy.workspace.train_diffusion_unet_lowdim_workspace import TrainDiffusionUnetLowdimWorkspace; print('diffusion policy workspace import ok')\"",
            "PYTHONPATH=third_party/diffusion_policy conda run -n vla python third_party/diffusion_policy/train.py --config-dir=third_party/diffusion_policy/diffusion_policy/config --config-name=train_diffusion_unet_lowdim_workspace task=pusht_lowdim training.device=cuda:0",
        )
    )
    checks.append(
        check_repo(
            "robomimic official",
            "third_party/robomimic",
            "PYTHONPATH=third_party/robomimic conda run -n vla python -c \"from robomimic.config import config_factory; import robomimic.utils.obs_utils as ObsUtils; cfg=config_factory('bc'); ObsUtils.initialize_obs_utils_with_config(cfg); print('robomimic bc config ok', cfg.algo_name)\"",
            "PYTHONPATH=third_party/robomimic conda run -n vla python third_party/robomimic/robomimic/scripts/train.py --config <config.json>",
        )
    )
    checks.append(
        check_repo(
            "robosuite official",
            "third_party/robosuite",
            "PYTHONPATH=third_party/robosuite conda run -n vla python -c \"import numpy as np, robosuite as suite; env=suite.make(env_name='Lift', robots='Panda', has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False); obs=env.reset(); low, high=env.action_spec; obs, reward, done, info=env.step(np.random.uniform(low, high)); print('robosuite Lift smoke ok', round(float(reward), 4), len(obs)); env.close()\"",
            "PYTHONPATH=third_party/robosuite conda run -n vla python third_party/robosuite/robosuite/demos/demo_random_action.py --environment Lift --robots Panda",
            timeout=45,
        )
    )
    checks.append(
        check_repo(
            "LIBERO official",
            "third_party/LIBERO",
            "PYTHONPATH=third_party/LIBERO conda run -n vla python -c \"from libero.libero import benchmark; b=benchmark.get_benchmark('libero_spatial')(); print('libero_spatial tasks', b.n_tasks)\"",
            "PYTHONPATH=third_party/LIBERO conda run -n vla python third_party/LIBERO/libero/lifelong/evaluate.py ...",
        )
    )
    checks.append(
        check_repo(
            "PythonRobotics official",
            "third_party/PythonRobotics",
            "PYTHONPATH=third_party/PythonRobotics conda run -n vla python -c \"from PathPlanning.RRTStar.rrt_star import RRTStar; p=RRTStar(start=[0,0], goal=[1,1], obstacle_list=[], rand_area=[-2,2], max_iter=5); path=p.planning(animation=False); print('PythonRobotics RRTStar ok', path is not None)\"",
            "PYTHONPATH=third_party/PythonRobotics conda run -n vla python third_party/PythonRobotics/PathPlanning/RRTStar/rrt_star.py",
        )
    )
    checks.append(
        check_repo(
            "OpenVLA official",
            "third_party/openvla",
            "PYTHONPATH=third_party/openvla conda run -n vla python third_party/openvla/vla-scripts/deploy.py --help",
            "conda create -n openvla python=3.10 && conda run -n openvla pip install -r third_party/openvla/requirements-min.txt && conda run -n openvla python third_party/openvla/vla-scripts/deploy.py --openvla_path openvla/openvla-7b",
            expected_failure_note="Expected in main vla env: OpenVLA pins older transformers and deploy.py patches json_numpy before importing transformers. Use isolated openvla env.",
        )
    )
    checks.append(
        check_repo(
            "OpenPI official",
            "third_party/openpi",
            "cd third_party/openpi && test -f pyproject.toml && test -f uv.lock && echo 'openpi source ready; use uv sync'",
            "cd third_party/openpi && GIT_LFS_SKIP_SMUDGE=1 uv sync && GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .",
        )
    )
    checks.append(
        check_repo(
            "ManiSkill official",
            "third_party/ManiSkill",
            "conda run -n vla python -c \"import mani_skill, sapien; print('mani_skill runtime ok')\"",
            "conda run --no-capture-output -n vla python third_party/ManiSkill/mani_skill/examples/demo_random_action.py -e PushCube-v1 -o state -b cpu -rb cpu --render-mode rgb_array --record-dir outputs/maniskill/random_action_pushcube -s 0 --quiet",
        )
    )
    checks.append(
        check_repo(
            "IsaacLab official source",
            "third_party/IsaacLab",
            "cd third_party/IsaacLab && test -f isaaclab.sh && test -f scripts/reinforcement_learning/rsl_rl/train.py && test -f scripts/imitation_learning/robomimic/train.py && test -f scripts/sim2sim_transfer/rsl_rl_transfer.py && echo 'isaaclab official source ready; runtime requires matched Isaac Sim'",
            "cd third_party/IsaacLab && ./isaaclab.sh -p scripts/environments/list_envs.py",
        )
    )
    checks.append(
        check_repo(
            "OMPL official",
            "third_party/ompl",
            "test -d third_party/ompl/py-bindings && echo 'ompl source ready; py-bindings require build/install'",
            "cd third_party/ompl && pip install ./py-bindings",
        )
    )
    checks.append(
        check_repo(
            "VLA evaluation harness official",
            "third_party/vla-evaluation-harness",
            "cd third_party/vla-evaluation-harness && test -f pyproject.toml && echo 'vla-eval source ready; install with uv or pip'",
            "cd third_party/vla-evaluation-harness && uv sync --python 3.11 --all-extras --dev",
        )
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "root": str(ROOT),
        "checks": [asdict(item) for item in checks],
    }
    (OUT_DIR / "official_repo_status.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    md_lines = [
        "# Official Repo Doctor",
        "",
        f"Generated: {payload['created_at']}",
        "",
        "| Repo | Status | Commit | Next |",
        "|------|--------|--------|------|",
    ]
    for item in checks:
        md_lines.append(
            f"| {item.name} | {item.status} | `{item.commit}` | `{item.next_command}` |"
        )
    md_lines.append("")
    md_lines.append("## Details")
    for item in checks:
        md_lines.extend(
            [
                "",
                f"### {item.name}",
                "",
                f"Status: `{item.status}`",
                "",
                "Check:",
                "",
                f"```bash\n{item.check}\n```",
                "",
                "Detail:",
                "",
                f"```text\n{item.detail}\n```",
            ]
        )
    (OUT_DIR / "official_repo_status.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    for item in checks:
        print(f"{item.status:7} {item.name:32} {item.commit}")
    print(f"Wrote {OUT_DIR / 'official_repo_status.json'}")
    print(f"Wrote {OUT_DIR / 'official_repo_status.md'}")
    return 0 if all(item.status in {"PASS", "BLOCKED"} for item in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
