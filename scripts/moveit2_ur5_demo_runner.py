#!/usr/bin/env python3
"""Launch official UR5e MoveIt2 assets and verify an OMPL joint-space plan."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "moveit2"
ROS_SETUP = "/opt/ros/humble/setup.bash"
ROS_WS_SETUP = PROJECT_ROOT / "ros2_ws" / "install" / "setup.bash"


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


def ros_prefix() -> str:
    return f"source {ROS_SETUP}\nsource {ROS_WS_SETUP}"


def run(script: str, timeout: int = 30) -> dict[str, Any]:
    proc = subprocess.run(
        ["bash", "-lc", f"{ros_prefix()}\n{script}"],
        cwd=PROJECT_ROOT,
        env=clean_env(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=timeout,
        check=False,
    )
    return {"ok": proc.returncode == 0, "returncode": proc.returncode, "output": proc.stdout.strip()}


def start_launch(log_path: Path) -> subprocess.Popen[str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", encoding="utf-8")
    return subprocess.Popen(
        [
            "bash",
            "-lc",
            f"{ros_prefix()}\nros2 launch vla_ur5_moveit_config ur5_move_group.launch.py use_rviz:=false",
        ],
        cwd=PROJECT_ROOT,
        env=clean_env(),
        text=True,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )


def stop_process(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGINT)
        proc.wait(timeout=8)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=5)
        except Exception:
            os.killpg(proc.pid, signal.SIGKILL)


def wait_for_action(timeout_s: int = 35) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    last = {"ok": False, "output": ""}
    while time.time() < deadline:
        last = run("ros2 action list -t", timeout=8)
        if "/move_action" in last["output"] and "moveit_msgs/action/MoveGroup" in last["output"]:
            return {"ok": True, "output": last["output"]}
        time.sleep(1)
    return last


def write_report(result: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "ur5_moveit_plan_result.json"
    md_path = OUTPUT_DIR / "ur5_moveit_plan_result.md"
    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    plan = result.get("plan_result", {})
    lines = [
        "# Official UR5e MoveIt2 / OMPL Plan Result",
        "",
        f"> Generated: {result['generated_at']}",
        "",
        "| Check | Status | Evidence |",
        "|-------|--------|----------|",
        f"| launch_move_group | {'READY' if result.get('move_action_ready') else 'BLOCKED'} | `{result.get('launch_log')}` |",
        f"| ompl_plan | {'READY' if plan.get('success') else 'BLOCKED'} | status={plan.get('status')}, points={plan.get('trajectory_points')}, planning_time={plan.get('planning_time')} |",
        "",
        "## Plan Summary",
        "",
        "```json",
        json.dumps(plan, indent=2, ensure_ascii=False),
        "```",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[moveit2-ur5-demo] wrote {md_path.relative_to(PROJECT_ROOT)}")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    launch_log = OUTPUT_DIR / "ur5_move_group.log"
    client_output = OUTPUT_DIR / "ur5_moveit_plan_client.json"

    proc = start_launch(launch_log)
    try:
        action_ready = wait_for_action()
        client = run(
            f"ros2 run vla_ur5_moveit_config ur5_moveit_plan_client --output {client_output}",
            timeout=60,
        )
        try:
            plan_result = json.loads(client_output.read_text(encoding="utf-8"))
        except Exception:
            plan_result = {
                "success": False,
                "status": "client_output_unreadable",
                "client_stdout": client["output"],
            }

        result = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "move_action_ready": bool(action_ready["ok"]),
            "action_list": action_ready["output"],
            "client_returncode": client["returncode"],
            "client_stdout": client["output"],
            "plan_result": plan_result,
            "launch_log": str(launch_log.relative_to(PROJECT_ROOT)),
        }
    finally:
        stop_process(proc)

    write_report(result)
    if not result["move_action_ready"] or not result["plan_result"].get("success"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
