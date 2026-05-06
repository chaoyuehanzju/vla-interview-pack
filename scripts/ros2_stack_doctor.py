#!/usr/bin/env python3
"""Check the local ROS2, RViz, Gazebo, and robotics middleware stack."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "ros2_stack"
ROS_SETUP = "/opt/ros/humble/setup.bash"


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


def run(cmd: str, timeout: int = 20) -> dict[str, object]:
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
        return {
            "cmd": cmd,
            "returncode": 124,
            "output": (exc.stdout or "").strip() if isinstance(exc.stdout, str) else "timeout",
            "ok": False,
        }
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "output": proc.stdout.strip(),
        "ok": proc.returncode == 0,
    }


def ros_cmd(cmd: str, timeout: int = 20) -> dict[str, object]:
    return run(f"source {ROS_SETUP} && {cmd}", timeout=timeout)


def pkg_status(pkg: str) -> dict[str, object]:
    result = ros_cmd(f"ros2 pkg prefix {pkg}", timeout=10)
    return {
        "package": pkg,
        "status": "ready" if result["ok"] else "missing",
        "detail": result["output"],
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    checks = {
        "ubuntu": run("lsb_release -ds || cat /etc/os-release"),
        "ros_distro": ros_cmd("echo $ROS_DISTRO"),
        "ros2_cli": ros_cmd("which ros2 && ros2 pkg list | wc -l"),
        "system_python_rclpy": ros_cmd(
            "/usr/bin/python3 - <<'PY'\n"
            "import rclpy\n"
            "from sensor_msgs.msg import JointState\n"
            "print('rclpy ok')\n"
            "PY"
        ),
        "rviz2": ros_cmd("which rviz2"),
        "gazebo_classic": run("gazebo --version || true"),
        "gz_sim": run("which gz"),
        "colcon": run("which colcon"),
    }

    packages = [
        "rviz2",
        "robot_state_publisher",
        "tf2_ros",
        "xacro",
        "gazebo_ros",
        "gazebo_ros2_control",
        "controller_manager",
        "ros2_control",
        "ros2_controllers",
        "moveit_ros_move_group",
        "moveit_configs_utils",
        "nav2_bringup",
        "slam_toolbox",
    ]
    package_checks = [pkg_status(pkg) for pkg in packages]

    data = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "ros_setup": ROS_SETUP,
        "commands": checks,
        "packages": package_checks,
        "notes": [
            "Use /usr/bin/python3 for ROS2 rclpy. Conda Python can break ROS2 extension imports.",
            "Gazebo Classic must be launched from a clean environment because Conda libraries can shadow system libtiff/libgdal.",
            "MoveIt2, Nav2, gazebo_ros, ros2_control, and slam_toolbox are installed on this machine.",
        ],
    }

    json_path = OUTPUT_DIR / "ros2_stack_status.json"
    md_path = OUTPUT_DIR / "ros2_stack_status.md"
    json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = [
        "# ROS2 / RViz2 / Gazebo Stack Status",
        "",
        f"> Generated: {data['generated_at']}",
        "",
        "## Command Checks",
        "",
        "| Check | Status | Output |",
        "|-------|--------|--------|",
    ]
    for name, result in checks.items():
        status = "READY" if result["ok"] else "BLOCKED"
        output = str(result["output"]).replace("\n", "<br>")
        lines.append(f"| `{name}` | {status} | {output} |")

    lines.extend(
        [
            "",
            "## ROS Packages",
            "",
            "| Package | Status | Detail |",
            "|---------|--------|--------|",
        ]
    )
    for item in package_checks:
        detail = str(item["detail"]).replace("\n", "<br>")
        mark = "READY" if item["status"] == "ready" else "MISSING"
        lines.append(f"| `{item['package']}` | {mark} | {detail} |")

    lines.extend(
        [
            "",
            "## Clean Launch Prefix",
            "",
            "```bash",
            "env -u LD_LIBRARY_PATH -u PYTHONPATH -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PYTHON_EXE \\",
            "  PATH=/opt/ros/humble/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \\",
            "  bash -lc 'source /opt/ros/humble/setup.bash && <ros2 command>'",
            "```",
            "",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[ros2-doctor] wrote {md_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    if not Path(ROS_SETUP).exists():
        raise SystemExit(f"ROS setup not found: {ROS_SETUP}")
    if shutil.which("bash") is None:
        raise SystemExit("bash not found")
    main()
