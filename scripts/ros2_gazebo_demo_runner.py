#!/usr/bin/env python3
"""Run reproducible ROS2, RViz2, and Gazebo simulation checks.

The runner intentionally starts ROS2 from a clean system environment. The local
Anaconda Python is not ABI-compatible with ROS2 Humble's Python 3.10 rclpy
extensions, and Conda libraries can also shadow Gazebo's system libraries.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROS_SETUP = "/opt/ros/humble/setup.bash"
ROS_WS_SETUP = PROJECT_ROOT / "ros2_ws" / "install" / "setup.bash"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "ros2_stack"
VLA_WORLD = PROJECT_ROOT / "ros2_ws" / "src" / "vla_ros2_demo" / "worlds" / "vla_algorithm_lab.world"
EMPTY_WORLD = Path("/opt/ros/humble/share/gazebo_ros/worlds/empty.world")
TB3_MODEL = Path("/opt/ros/humble/share/nav2_bringup/worlds/waffle.model")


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


def shell_prefix(with_ws: bool = False) -> str:
    parts = [f"source {ROS_SETUP}"]
    if with_ws:
        parts.append(f"source {ROS_WS_SETUP}")
    return "\n".join(parts)


def run(script: str, timeout: int = 30, with_ws: bool = False) -> dict[str, Any]:
    cmd = f"{shell_prefix(with_ws)}\n{script}"
    try:
        proc = subprocess.run(
            ["bash", "-lc", cmd],
            cwd=PROJECT_ROOT,
            env=clean_env(),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout if isinstance(exc.stdout, str) else ""
        return {"ok": False, "returncode": 124, "output": output.strip(), "timeout": True}
    return {"ok": proc.returncode == 0, "returncode": proc.returncode, "output": proc.stdout.strip()}


def start_process(script: str, log_path: Path, with_ws: bool = False) -> subprocess.Popen[str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = log_path.open("w", encoding="utf-8")
    cmd = f"{shell_prefix(with_ws)}\n{script}"
    return subprocess.Popen(
        ["bash", "-lc", cmd],
        cwd=PROJECT_ROOT,
        env=clean_env(),
        text=True,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setsid,
    )


def stop_process(proc: subprocess.Popen[str] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGINT)
        proc.wait(timeout=8)
    except Exception:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=5)
        except Exception:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except Exception:
                pass


def wait_for_text(script: str, expected: str, timeout_s: int, with_ws: bool = False) -> dict[str, Any]:
    deadline = time.time() + timeout_s
    last = {"ok": False, "output": ""}
    while time.time() < deadline:
        last = run(script, timeout=8, with_ws=with_ws)
        if expected in str(last.get("output", "")):
            last["ok"] = True
            return last
        time.sleep(1)
    last["ok"] = False
    return last


def echo_once(topic: str, timeout_s: int = 10) -> dict[str, Any]:
    return run(f"timeout {timeout_s}s ros2 topic echo {topic} --once", timeout=timeout_s + 5)


def first_float(pattern: str, text: str) -> float | None:
    match = re.search(pattern, text)
    return float(match.group(1)) if match else None


def parse_odom_xy(text: str) -> tuple[float | None, float | None]:
    pose_match = re.search(r"pose:\s*\n\s*pose:\s*\n\s*position:\s*\n\s*x:\s*([-+eE0-9.]+)\s*\n\s*y:\s*([-+eE0-9.]+)", text)
    if pose_match:
        return float(pose_match.group(1)), float(pose_match.group(2))
    return (
        first_float(r"\n\s*x:\s*([-+eE0-9.]+)", text),
        first_float(r"\n\s*y:\s*([-+eE0-9.]+)", text),
    )


def has_all(text: str, needles: list[str]) -> bool:
    return all(needle in text for needle in needles)


def run_ur5_headless() -> dict[str, Any]:
    log_path = OUTPUT_DIR / "ur5_headless_launch.log"
    proc = start_process(
        "ros2 launch vla_ros2_demo ur5_rviz.launch.py use_rviz:=false",
        log_path,
        with_ws=True,
    )
    try:
        topics = wait_for_text("ros2 topic list", "/joint_states", timeout_s=12, with_ws=True)
        joints = echo_once("/joint_states")
        tf = echo_once("/tf")
        ok = (
            topics["ok"]
            and "/tf" in topics["output"]
            and "shoulder_pan_joint" in joints["output"]
            and "child_frame_id" in tf["output"]
        )
        return {
            "name": "ur5_rviz_headless",
            "ok": ok,
            "topics": topics["output"],
            "joint_states_excerpt": joints["output"][:3000],
            "tf_excerpt": tf["output"][:3000],
            "log": str(log_path.relative_to(PROJECT_ROOT)),
        }
    finally:
        stop_process(proc)


def run_gazebo_clock() -> dict[str, Any]:
    log_path = OUTPUT_DIR / "vla_gazebo_clock.log"
    proc = start_process(
        f"gzserver -s libgazebo_ros_init.so -s libgazebo_ros_factory.so {VLA_WORLD}",
        log_path,
    )
    try:
        clock = wait_for_text("ros2 topic list", "/clock", timeout_s=12)
        clock_msg = echo_once("/clock")
        services = run("ros2 service list", timeout=10)
        ok = clock["ok"] and "clock:" in clock_msg["output"]
        return {
            "name": "gazebo_vla_world_clock",
            "ok": ok,
            "topics": clock["output"],
            "services_excerpt": services["output"][:3000],
            "clock_excerpt": clock_msg["output"][:1000],
            "log": str(log_path.relative_to(PROJECT_ROOT)),
        }
    finally:
        stop_process(proc)


def run_tb3_motion() -> dict[str, Any]:
    log_path = OUTPUT_DIR / "tb3_gazebo_motion.log"
    proc = start_process(
        f"gzserver -s libgazebo_ros_init.so -s libgazebo_ros_factory.so {EMPTY_WORLD}",
        log_path,
    )
    try:
        service = wait_for_text("ros2 service list", "/spawn_entity", timeout_s=12)
        spawn = run(
            f"ros2 run gazebo_ros spawn_entity.py -entity turtlebot3_waffle "
            f"-file {TB3_MODEL} -x 0 -y 0 -z 0.01",
            timeout=45,
        )
        time.sleep(8)
        topics = run("ros2 topic list | sort", timeout=10)
        cmd_info = run("ros2 topic info /cmd_vel", timeout=10)
        odom_before = echo_once("/odom", timeout_s=10)
        pub = run(
            "timeout 10s ros2 topic pub /cmd_vel geometry_msgs/msg/Twist "
            "'{linear: {x: 0.18}, angular: {z: 0.35}}' --rate 10 --times 20",
            timeout=15,
        )
        time.sleep(2)
        odom_after = echo_once("/odom", timeout_s=10)

        before_xy = parse_odom_xy(odom_before["output"])
        after_xy = parse_odom_xy(odom_after["output"])
        distance = None
        if None not in before_xy and None not in after_xy:
            distance = math.hypot(after_xy[0] - before_xy[0], after_xy[1] - before_xy[1])

        expected_topics = ["/clock", "/cmd_vel", "/joint_states", "/odom", "/scan", "/tf"]
        ok = (
            service["ok"]
            and spawn["ok"]
            and has_all(topics["output"], expected_topics)
            and "Subscription count: 1" in cmd_info["output"]
            and distance is not None
            and distance > 0.05
        )
        return {
            "name": "turtlebot3_gazebo_motion",
            "ok": ok,
            "spawn_excerpt": spawn["output"][:3000],
            "topics": topics["output"],
            "cmd_vel_info": cmd_info["output"],
            "odom_before_xy": before_xy,
            "odom_after_xy": after_xy,
            "estimated_distance_m": distance,
            "odom_before_excerpt": odom_before["output"][:3000],
            "odom_after_excerpt": odom_after["output"][:3000],
            "cmd_vel_pub_excerpt": pub["output"][:2000],
            "log": str(log_path.relative_to(PROJECT_ROOT)),
        }
    finally:
        stop_process(proc)


def write_report(results: list[dict[str, Any]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    data = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "results": results,
    }
    json_path = OUTPUT_DIR / "ros2_gazebo_demo_results.json"
    md_path = OUTPUT_DIR / "ros2_gazebo_demo_results.md"
    json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# ROS2 / Gazebo Demo Results",
        "",
        f"> Generated: {data['generated_at']}",
        "",
        "| Demo | Status | Evidence |",
        "|------|--------|----------|",
    ]
    for item in results:
        status = "READY" if item["ok"] else "BLOCKED"
        if item["name"] == "turtlebot3_gazebo_motion":
            evidence = f"distance={item.get('estimated_distance_m')} m, log={item.get('log')}"
        else:
            evidence = f"log={item.get('log')}"
        lines.append(f"| `{item['name']}` | {status} | {evidence} |")

    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- Always run ROS2/Gazebo through a clean system environment.",
            "- `tb3_gazebo_motion` is the stable Gazebo robot interaction demo: factory spawn, sensor topics, odometry, and velocity command are all checked.",
            "- The Nav2 all-in-one `tb3_simulation_launch.py` is not used as the stable path on this machine because its direct gzserver launch did not expose `/spawn_entity` here.",
            "",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[ros2-gazebo-demo] wrote {md_path.relative_to(PROJECT_ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["all", "ur5", "gazebo-clock", "tb3-motion"],
        default="all",
    )
    args = parser.parse_args()

    selected = []
    if args.mode in {"all", "ur5"}:
        selected.append(run_ur5_headless)
    if args.mode in {"all", "gazebo-clock"}:
        selected.append(run_gazebo_clock)
    if args.mode in {"all", "tb3-motion"}:
        selected.append(run_tb3_motion)

    results = []
    for fn in selected:
        print(f"[ros2-gazebo-demo] running {fn.__name__}")
        results.append(fn())
    write_report(results)

    if not all(item["ok"] for item in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
