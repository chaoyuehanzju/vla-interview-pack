#!/usr/bin/env python3
"""Lightweight end-to-end verification for the VLA learning workspace.

This script checks imports and tiny forward passes only. It intentionally avoids
large model downloads, dataset downloads, long training loops, and GUI viewers.
"""

from __future__ import annotations

import importlib
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs" / "verify_all"

for rel in [
    ".",
    "01_kinematics",
    "02_perception",
    "03_planning",
    "03_simulation",
    "04_control",
    "04_data_collection",
    "05_rl_il",
    "06_vla",
    "08_datasets",
    "09_visualization",
]:
    path = str(ROOT / rel)
    if path not in sys.path:
        sys.path.insert(0, path)


@dataclass
class CheckResult:
    name: str
    status: str
    detail: str


RESULTS: list[CheckResult] = []


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def run_check(name: str, fn, optional: bool = False) -> None:
    try:
        detail = fn()
        RESULTS.append(CheckResult(name, "PASS", detail or "ok"))
    except Exception as exc:
        status = "SKIP" if optional else "FAIL"
        detail = f"{type(exc).__name__}: {exc}"
        RESULTS.append(CheckResult(name, status, detail))
        if not optional:
            traceback.print_exc()


def check_environment() -> str:
    import torch
    import mujoco
    import gymnasium

    return (
        f"torch={torch.__version__}, cuda={torch.cuda.is_available()}, "
        f"mujoco={mujoco.__version__}, gymnasium={gymnasium.__version__}"
    )


def check_kinematics() -> str:
    module = importlib.import_module("01_kinematics.ur5e_official_kinematics")
    twin = module.UR5eOfficialDigitalTwin()
    q = np.array([0.0, -np.pi / 4, np.pi / 2, -np.pi / 2, -np.pi / 2, 0.0])
    twin.set_joint_angles(q)
    pose = twin.get_end_effector_pose()
    pos = np.asarray(pose["pos"])
    require(pos.shape == (3,), "end-effector position must be shape (3,)")
    return f"UR5e FK pos=({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})"


def check_planning() -> str:
    module = importlib.import_module("03_planning.rrt_planner")
    planner = module.RRTStarPlanner(max_iterations=100, seed=7)
    start = np.zeros(6)
    goal = np.array([0.5, 0.3, 0.0, 0.0, 0.0, 0.0])
    path = planner.plan(start, goal, goal_bias=1.0)
    require(path is not None and len(path) >= 2, "RRT* did not return a path")
    return f"RRT* path={len(path)} waypoints"


def check_control() -> str:
    pid_module = importlib.import_module("04_control.pid_controller")
    pid = pid_module.PIDController(kp=10.0, ki=0.1, kd=0.5, dt=0.01)
    u = pid.compute(np.array([0.5, 0.0, 0.3]), np.zeros(3))
    require(u.shape == (3,), "PID vector output must be shape (3,)")

    imp_module = importlib.import_module("04_control.impedance_controller")
    impedance = imp_module.ImpedanceController(K=100.0, D=20.0)
    force = impedance.compute(
        pos_actual=np.zeros(3),
        pos_desired=np.array([0.01, 0.0, 0.0]),
        vel_actual=np.zeros(3),
        vel_desired=np.zeros(3),
    )
    require(force.shape == (3,), "impedance output must be shape (3,)")

    mpc_module = importlib.import_module("04_control.mpc_controller")
    mpc = mpc_module.CEMMPCController(horizon=4, num_samples=32, iterations=2, seed=0)
    action = mpc.act(np.array([-0.5, -0.4]), np.array([0.5, 0.4]))
    require(action.shape == (2,), "MPC action must be shape (2,)")

    return (
        f"PID={np.round(u, 3).tolist()}, "
        f"impedance={np.round(force, 3).tolist()}, "
        f"mpc={np.round(action, 3).tolist()}"
    )


def check_mujoco() -> str:
    import mujoco

    xml = """
    <mujoco>
      <worldbody>
        <geom name="floor" type="plane" size="1 1 .05"/>
        <body name="ball" pos="0 0 1">
          <joint name="ball_j" type="free"/>
          <geom name="ball_g" type="sphere" size=".1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_step(model, data)
    return f"nbody={model.nbody}, timestep={model.opt.timestep}"


def check_pusht() -> str:
    module = importlib.import_module("03_simulation.pusht_env")
    env = module.PushTEnv(module.PushTConfig(max_steps=2, seed=0, render_mode="rgb_array"))
    try:
        obs, _ = env.reset(seed=0)
        action = env.action_space.sample()
        next_obs, reward, terminated, truncated, _ = env.step(action)
        require(next_obs is not None, "PushT step returned empty observation")
        return f"obs_type={type(obs).__name__}, reward={float(reward):.3f}, done={terminated or truncated}"
    finally:
        env.close()


def check_perception_interfaces() -> str:
    yolo_module = importlib.import_module("02_perception.yolo_detector")
    detector = yolo_module.YOLODetector(model_name="yolov8n.pt", lazy=True)
    require(detector.model_name == "yolov8n.pt", "YOLO model_name alias failed")

    pose_module = importlib.import_module("02_perception.foundation_pose")
    pose = pose_module.Pose6D(R=np.eye(3), t=np.zeros(3))
    require(pose.to_matrix().shape == (4, 4), "Pose6D matrix shape failed")

    depth_module = importlib.import_module("02_perception.depth_anything")
    depth = depth_module.DepthAnythingEstimator(model_size="small", device="cpu")
    require(depth.model_size == "small", "DepthAnythingEstimator alias failed")
    return "YOLO lazy, Pose6D, DepthAnything interfaces ready"


def check_lerobot_dataset_mock() -> str:
    module = importlib.import_module("05_rl_il.lerobot_dataset")
    dataset = module.LeRobotDataset(repo_id="mock/pusht", mock=True, normalize=False)
    sample = dataset[0]
    require(sample["obs"].ndim == 1, "mock obs should be flat")
    require(sample["action"].ndim == 1, "mock action should be flat")
    return f"samples={len(dataset)}, obs={tuple(sample['obs'].shape)}, action={tuple(sample['action'].shape)}"


def check_rl_il_networks() -> str:
    import torch

    package = importlib.import_module("05_rl_il")
    bc = package.BCPolicy(input_dim=6, output_dim=2, hidden=32)
    bc_out = bc(torch.zeros(4, 6))
    require(tuple(bc_out.shape) == (4, 2), "BCPolicy output shape failed")

    act = package.ACTPolicy(
        input_dim=9,
        output_dim=2,
        chunk_size=4,
        d_model=32,
        n_heads=4,
        n_layers=1,
        dim_feedforward=64,
    )
    act_out = act(torch.zeros(3, 9))
    require(tuple(act_out.shape) == (3, 4, 2), "ACTPolicy output shape failed")

    diffusion = package.DiffusionPolicy(
        obs_dim=9,
        act_dim=2,
        action_horizon=3,
        hidden=32,
        diffusion_steps=5,
    )
    noise = diffusion(torch.zeros(2, 6), torch.zeros(2, dtype=torch.long), torch.zeros(2, 9))
    require(tuple(noise.shape) == (2, 6), "DiffusionPolicy output shape failed")

    ppo_module = importlib.import_module("05_rl_il.ppo_trainer")
    actor_critic = ppo_module.ActorCritic(obs_dim=9, act_dim=2, hidden=32)
    action, _, value = actor_critic.get_action(torch.zeros(1, 9), deterministic=True)
    require(tuple(action.shape) == (1, 2) and tuple(value.shape) == (1, 1), "PPO ActorCritic failed")

    sac_module = importlib.import_module("05_rl_il.sac_trainer")
    sac_actor = sac_module.SACActor(obs_dim=9, act_dim=2, hidden=32)
    sac_action, _, _, _ = sac_actor.sample(torch.zeros(1, 9))
    require(tuple(sac_action.shape) == (1, 2), "SACActor sample failed")

    return "BC/ACT/Diffusion/PPO/SAC tiny forward passes ok"


def check_vla_interface() -> str:
    module = importlib.import_module("06_vla.openvla_inference")
    vla = module.OpenVLAInference()
    image = np.zeros((224, 224, 3), dtype=np.uint8)
    action = vla.predict(image, "pick up the red block")
    require(action.shape == (7,), "OpenVLA mock action must be shape (7,)")
    return f"model={vla.model_name}, action={np.round(action, 3).tolist()}"


def check_visualization_outputs() -> str:
    module = importlib.import_module("09_visualization.visualizer")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plotter = module.TrainingCurvePlotter("verify curves")
    plotter.add_curve("loss", [1.0, 0.8, 0.5, 0.35], window=2, color="red")
    plotter.add_curve("reward", [0.0, 0.2, 0.45, 0.7], window=2, color="green")
    plotter.save(str(OUTPUT_DIR / "training_curves.png"))

    trajectory = np.column_stack([
        np.linspace(0, 0.2, 16),
        np.sin(np.linspace(0, np.pi, 16)) * 0.05,
        np.linspace(0.1, 0.3, 16),
    ])
    traj_viz = module.TrajectoryVisualizer(is_3d=True)
    traj_viz.add_trajectory(trajectory, label="verify", color="blue")
    traj_viz.plot(save_path=str(OUTPUT_DIR / "trajectory.png"), show=False)

    recorder = module.SimulationRecorder(str(OUTPUT_DIR), fps=4)
    recorder.start()
    for i in range(4):
        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        frame[:, :, 0] = 40 + i * 40
        frame[:, :, 1] = 120
        recorder.add_frame(frame)
    recorder.stop()
    recorder.save("tiny_rollout.mp4")

    return f"saved artifacts under {OUTPUT_DIR.relative_to(ROOT)}"


def main() -> int:
    print("=" * 72)
    print("VLA project verification (lightweight, no downloads/training/viewers)")
    print(f"root: {ROOT}")
    print("=" * 72)

    checks = [
        ("environment", check_environment, False),
        ("01_kinematics", check_kinematics, False),
        ("03_planning", check_planning, False),
        ("04_control", check_control, False),
        ("03_simulation_mujoco", check_mujoco, False),
        ("03_simulation_pusht", check_pusht, False),
        ("02_perception_interfaces", check_perception_interfaces, False),
        ("05_rl_il_dataset_mock", check_lerobot_dataset_mock, False),
        ("05_rl_il_networks", check_rl_il_networks, False),
        ("06_vla_interface", check_vla_interface, False),
        ("09_visualization", check_visualization_outputs, False),
    ]

    for name, fn, optional in checks:
        run_check(name, fn, optional=optional)

    print("\nResults")
    for result in RESULTS:
        print(f"  [{result.status:<4}] {result.name:<28} {result.detail}")

    failures = [r for r in RESULTS if r.status == "FAIL"]
    skipped = [r for r in RESULTS if r.status == "SKIP"]

    print("\nSummary")
    print(f"  pass={len([r for r in RESULTS if r.status == 'PASS'])}")
    print(f"  fail={len(failures)}")
    print(f"  skip={len(skipped)}")

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
