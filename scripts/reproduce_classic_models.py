#!/usr/bin/env python3
"""Reproduce classic robot-learning policies on a tiny reaching task.

This script is deliberately lightweight: it trains BC, ACT, and Diffusion
Policy on synthetic expert demonstrations, then compares them with a model-
based MPC controller on the same 2D reaching task.

Outputs:
    outputs/classic_models/loss_curves.png
    outputs/classic_models/trajectory_comparison.png
    outputs/classic_models/final_distance_bar.png
    outputs/classic_models/classic_model_rollouts.mp4
    outputs/classic_models/rollout_summary.json
    checkpoints/classic_models/*.pt
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]
for rel in [".", "04_control", "05_rl_il"]:
    path = str(ROOT / rel)
    if path not in sys.path:
        sys.path.insert(0, path)


BCPolicy = importlib.import_module("05_rl_il.bc_trainer").BCPolicy
ACTPolicy = importlib.import_module("05_rl_il.act_trainer").ACTPolicy
DiffusionPolicy = importlib.import_module("05_rl_il.diffusion_policy_trainer").DiffusionPolicy
mpc_module = importlib.import_module("04_control.mpc_controller")
CEMMPCController = mpc_module.CEMMPCController
PointMassDynamics = mpc_module.PointMassDynamics


@dataclass
class ReachingDataset:
    obs: torch.Tensor
    action: torch.Tensor
    action_chunk: torch.Tensor


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def expert_action(position: np.ndarray, goal: np.ndarray) -> np.ndarray:
    error = goal - position
    distance = np.linalg.norm(error) + 1e-6
    swirl = np.array([-error[1], error[0]], dtype=np.float32) * 0.12 * np.exp(-distance)
    action = 2.3 * error + swirl
    return np.clip(action, -1.0, 1.0).astype(np.float32)


def make_obs(position: np.ndarray, goal: np.ndarray) -> np.ndarray:
    error = goal - position
    return np.concatenate([position, goal, error]).astype(np.float32)


def generate_dataset(
    episodes: int,
    steps: int,
    horizon: int,
    dt: float,
    seed: int,
) -> ReachingDataset:
    rng = np.random.default_rng(seed)
    obs_items: list[np.ndarray] = []
    act_items: list[np.ndarray] = []
    chunk_items: list[np.ndarray] = []

    for _ in range(episodes):
        position = rng.uniform(-0.95, 0.95, size=2).astype(np.float32)
        goal = rng.uniform(-0.85, 0.85, size=2).astype(np.float32)
        positions = [position.copy()]
        actions: list[np.ndarray] = []

        for _t in range(steps + horizon):
            action = expert_action(position, goal)
            action = np.clip(action + rng.normal(0.0, 0.025, size=2), -1.0, 1.0).astype(np.float32)
            actions.append(action)
            position = (position + dt * action).astype(np.float32)
            positions.append(position.copy())

        for t in range(steps):
            obs_items.append(make_obs(positions[t], goal))
            act_items.append(actions[t])
            chunk_items.append(np.stack(actions[t : t + horizon], axis=0))

    return ReachingDataset(
        obs=torch.tensor(np.asarray(obs_items), dtype=torch.float32),
        action=torch.tensor(np.asarray(act_items), dtype=torch.float32),
        action_chunk=torch.tensor(np.asarray(chunk_items), dtype=torch.float32),
    )


def train_bc(dataset: ReachingDataset, device: torch.device, epochs: int, batch_size: int, lr: float):
    model = BCPolicy(input_dim=6, output_dim=2, hidden=96).to(device)
    loader = DataLoader(TensorDataset(dataset.obs, dataset.action), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    losses: list[float] = []

    for _epoch in range(epochs):
        total = 0.0
        for obs, action in loader:
            obs = obs.to(device)
            action = action.to(device)
            pred = model(obs)
            loss = criterion(pred, action)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * obs.shape[0]
        losses.append(total / len(dataset.obs))
    return model, losses


def train_act(dataset: ReachingDataset, horizon: int, device: torch.device, epochs: int, batch_size: int, lr: float):
    model = ACTPolicy(
        input_dim=6,
        output_dim=2,
        chunk_size=horizon,
        d_model=64,
        n_heads=4,
        n_layers=2,
        dim_feedforward=128,
        dropout=0.0,
    ).to(device)
    loader = DataLoader(TensorDataset(dataset.obs, dataset.action_chunk), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.MSELoss()
    losses: list[float] = []

    for _epoch in range(epochs):
        total = 0.0
        for obs, chunk in loader:
            obs = obs.to(device)
            chunk = chunk.to(device)
            pred = model(obs)
            loss = criterion(pred, chunk)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * obs.shape[0]
        losses.append(total / len(dataset.obs))
    return model, losses


def train_diffusion(
    dataset: ReachingDataset,
    horizon: int,
    diffusion_steps: int,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
):
    model = DiffusionPolicy(
        obs_dim=6,
        act_dim=2,
        action_horizon=horizon,
        hidden=96,
        diffusion_steps=diffusion_steps,
    ).to(device)
    flat_chunk = dataset.action_chunk.reshape(dataset.action_chunk.shape[0], -1)
    loader = DataLoader(TensorDataset(dataset.obs, flat_chunk), batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    losses: list[float] = []

    for _epoch in range(epochs):
        total = 0.0
        for obs, action_flat in loader:
            obs = obs.to(device)
            action_flat = action_flat.to(device)
            batch = obs.shape[0]
            t = torch.randint(0, diffusion_steps, (batch,), device=device)
            noise = torch.randn_like(action_flat)
            noisy_action = model.q_sample(action_flat, t, noise)
            noise_pred = model(noisy_action, t, obs)
            loss = criterion(noise_pred, noise)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * batch
        losses.append(total / len(dataset.obs))
    return model, losses


def rollout(
    policy_name: str,
    policy_fn,
    start: np.ndarray,
    goal: np.ndarray,
    steps: int,
    dt: float,
) -> dict:
    position = start.astype(np.float32).copy()
    positions = [position.copy()]
    actions = []
    for step in range(steps):
        action = np.clip(policy_fn(position, goal, step), -1.0, 1.0).astype(np.float32)
        actions.append(action.copy())
        position = (position + dt * action).astype(np.float32)
        positions.append(position.copy())
    positions_arr = np.asarray(positions, dtype=np.float32)
    final_distance = float(np.linalg.norm(positions_arr[-1] - goal))
    path_length = float(np.linalg.norm(np.diff(positions_arr, axis=0), axis=1).sum())
    return {
        "name": policy_name,
        "positions": positions_arr,
        "actions": np.asarray(actions, dtype=np.float32),
        "final_distance": final_distance,
        "path_length": path_length,
        "success": final_distance < 0.06,
    }


def make_policy_fns(bc, act, diffusion, mpc, horizon: int, device: torch.device):
    def obs_tensor(position, goal):
        obs = torch.tensor(make_obs(position, goal)[None, :], dtype=torch.float32, device=device)
        return obs

    def bc_fn(position, goal, _step):
        with torch.no_grad():
            return bc(obs_tensor(position, goal)).cpu().numpy()[0]

    act_queue: deque[np.ndarray] = deque()

    def act_fn(position, goal, _step):
        if not act_queue:
            with torch.no_grad():
                chunk = act(obs_tensor(position, goal)).cpu().numpy()[0]
            act_queue.extend(chunk)
        return act_queue.popleft()

    diffusion_queue: deque[np.ndarray] = deque()

    def diffusion_fn(position, goal, _step):
        if not diffusion_queue:
            with torch.no_grad():
                chunk = diffusion.sample(obs_tensor(position, goal)).cpu().numpy()[0]
            diffusion_queue.extend(chunk)
        return diffusion_queue.popleft()

    def mpc_fn(position, goal, _step):
        return mpc.act(position, goal)

    def expert_fn(position, goal, _step):
        return expert_action(position, goal)

    return {
        "Expert": expert_fn,
        "BC": bc_fn,
        "ACT": act_fn,
        "DiffusionPolicy": diffusion_fn,
        "MPC-CEM": mpc_fn,
    }


def plot_losses(losses: dict[str, list[float]], output: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5), dpi=140)
    for name, values in losses.items():
        ax.plot(values, label=name, linewidth=2)
    ax.set_title("Classic policy reproduction: training losses")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE / noise prediction loss")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def plot_trajectories(rollouts: list[dict], start: np.ndarray, goal: np.ndarray, output: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 6.5), dpi=150)
    for item in rollouts:
        path = item["positions"]
        ax.plot(path[:, 0], path[:, 1], marker="o", markersize=2.5, linewidth=2, label=item["name"])
    ax.scatter([start[0]], [start[1]], s=90, marker="s", color="black", label="start", zorder=5)
    ax.scatter([goal[0]], [goal[1]], s=110, marker="*", color="gold", edgecolor="black", label="goal", zorder=6)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect("equal")
    ax.set_title("Rollout trajectories on 2D reaching")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def plot_final_distances(rollouts: list[dict], output: Path) -> None:
    names = [item["name"] for item in rollouts]
    distances = [item["final_distance"] for item in rollouts]
    colors = ["#4C78A8" if d < 0.06 else "#E45756" for d in distances]
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=140)
    ax.bar(names, distances, color=colors)
    ax.axhline(0.06, color="black", linestyle="--", linewidth=1, label="success threshold")
    ax.set_ylabel("Final distance to goal")
    ax.set_title("Final rollout error")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output)
    plt.close(fig)


def fig_to_frame(fig) -> np.ndarray:
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return rgba[:, :, :3].copy()


def make_video(rollouts: list[dict], start: np.ndarray, goal: np.ndarray, output: Path, fps: int = 8) -> None:
    max_len = max(len(item["positions"]) for item in rollouts)
    frames = []
    for frame_idx in range(max_len):
        fig, ax = plt.subplots(figsize=(6, 6), dpi=120)
        for item in rollouts:
            path = item["positions"][: frame_idx + 1]
            ax.plot(path[:, 0], path[:, 1], linewidth=2, label=item["name"])
            ax.scatter(path[-1, 0], path[-1, 1], s=35)
        ax.scatter([start[0]], [start[1]], s=80, marker="s", color="black", label="start", zorder=5)
        ax.scatter([goal[0]], [goal[1]], s=120, marker="*", color="gold", edgecolor="black", label="goal", zorder=6)
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.25)
        ax.set_title(f"Classic model rollouts | step {frame_idx:02d}")
        if frame_idx == 0:
            ax.legend(loc="upper left", fontsize=7)
        fig.tight_layout()
        frames.append(fig_to_frame(fig))
        plt.close(fig)
    imageio.mimsave(output, frames, fps=fps)


def write_summary(rollouts: list[dict], output: Path, args: argparse.Namespace) -> None:
    payload = {
        "task": "2D point-mass reaching",
        "note": "Lightweight local reproduction, not full paper-scale training.",
        "args": vars(args),
        "metrics": [
            {
                "name": item["name"],
                "final_distance": round(float(item["final_distance"]), 6),
                "path_length": round(float(item["path_length"]), 6),
                "success": bool(item["success"]),
            }
            for item in rollouts
        ],
    }
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--diffusion-steps", type=int, default=12)
    parser.add_argument("--rollout-steps", type=int, default=34)
    parser.add_argument("--dt", type=float, default=0.18)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output-dir", default="outputs/classic_models")
    parser.add_argument("--checkpoint-dir", default="checkpoints/classic_models")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is False")
    else:
        device = torch.device(args.device)

    output_dir = ROOT / args.output_dir
    checkpoint_dir = ROOT / args.checkpoint_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Generating expert dataset: episodes={args.episodes}, steps={args.steps}")
    dataset = generate_dataset(args.episodes, args.steps, args.horizon, args.dt, args.seed)
    print(f"      samples={len(dataset.obs)}, obs_dim={dataset.obs.shape[-1]}, act_dim={dataset.action.shape[-1]}")

    print(f"[2/5] Training BC/ACT/Diffusion on {device}")
    bc, bc_losses = train_bc(dataset, device, args.epochs, args.batch_size, args.lr)
    act, act_losses = train_act(dataset, args.horizon, device, args.epochs, args.batch_size, args.lr)
    diffusion, diffusion_losses = train_diffusion(
        dataset,
        args.horizon,
        args.diffusion_steps,
        device,
        args.epochs,
        args.batch_size,
        args.lr,
    )

    torch.save(bc.state_dict(), checkpoint_dir / "bc_reaching.pt")
    torch.save(act.state_dict(), checkpoint_dir / "act_reaching.pt")
    torch.save(diffusion.state_dict(), checkpoint_dir / "diffusion_reaching.pt")

    print("[3/5] Rolling out learned policies and MPC")
    dynamics = PointMassDynamics(dt=args.dt, action_limit=1.0)
    mpc = CEMMPCController(dynamics=dynamics, horizon=12, num_samples=256, iterations=4, seed=args.seed)
    start = np.array([-0.82, -0.62], dtype=np.float32)
    goal = np.array([0.78, 0.58], dtype=np.float32)
    policy_fns = make_policy_fns(bc, act, diffusion, mpc, args.horizon, device)
    rollouts = [
        rollout(name, fn, start, goal, args.rollout_steps, args.dt)
        for name, fn in policy_fns.items()
    ]

    print("[4/5] Saving plots/video/summary")
    plot_losses(
        {"BC": bc_losses, "ACT": act_losses, "DiffusionPolicy": diffusion_losses},
        output_dir / "loss_curves.png",
    )
    plot_trajectories(rollouts, start, goal, output_dir / "trajectory_comparison.png")
    plot_final_distances(rollouts, output_dir / "final_distance_bar.png")
    make_video(rollouts, start, goal, output_dir / "classic_model_rollouts.mp4")
    write_summary(rollouts, output_dir / "rollout_summary.json", args)

    print("[5/5] Results")
    for item in rollouts:
        print(
            f"      {item['name']:<16} final_distance={item['final_distance']:.4f} "
            f"path_length={item['path_length']:.3f} success={item['success']}"
        )
    print(f"      outputs: {output_dir}")
    print(f"      checkpoints: {checkpoint_dir}")


if __name__ == "__main__":
    main()
