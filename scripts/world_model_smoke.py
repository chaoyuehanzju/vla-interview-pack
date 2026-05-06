#!/usr/bin/env python3
"""Train a tiny state-prediction world model and export interview visuals."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "world_model"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--sequences", type=int, default=512)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def generate_sequences(num_sequences: int, steps: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    dt = 0.08
    states = np.zeros((num_sequences, steps + 1, 6), dtype=np.float32)
    actions = np.zeros((num_sequences, steps, 2), dtype=np.float32)

    for episode in range(num_sequences):
        pos = rng.uniform(-0.9, 0.9, size=2).astype(np.float32)
        vel = rng.uniform(-0.05, 0.05, size=2).astype(np.float32)
        target = rng.uniform(-0.75, 0.75, size=2).astype(np.float32)
        states[episode, 0] = np.array([pos[0], pos[1], vel[0], vel[1], target[0], target[1]], dtype=np.float32)

        for t in range(steps):
            error = target - pos
            scripted = 1.45 * error - 0.35 * vel
            action = scripted + rng.normal(0.0, 0.08, size=2)
            action = np.clip(action, -1.5, 1.5).astype(np.float32)

            contact_drag = 0.04 * np.tanh(3.0 * pos)
            vel = (0.90 * vel + dt * action - contact_drag).astype(np.float32)
            pos = np.clip(pos + dt * vel, -1.2, 1.2).astype(np.float32)

            actions[episode, t] = action
            states[episode, t + 1] = np.array(
                [pos[0], pos[1], vel[0], vel[1], target[0], target[1]],
                dtype=np.float32,
            )

    return states, actions


class WorldModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(8, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Linear(128, 6),
        )

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([state, action], dim=-1))


def build_dataset(states: np.ndarray, actions: np.ndarray) -> TensorDataset:
    current = states[:, :-1].reshape(-1, states.shape[-1])
    next_state = states[:, 1:].reshape(-1, states.shape[-1])
    act = actions.reshape(-1, actions.shape[-1])
    delta = next_state - current
    return TensorDataset(
        torch.from_numpy(current),
        torch.from_numpy(act),
        torch.from_numpy(delta),
    )


def train_model(
    model: WorldModel,
    dataset: TensorDataset,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> list[float]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-5)
    losses: list[float] = []
    model.to(device)
    model.train()

    for epoch in range(epochs):
        total = 0.0
        count = 0
        for state, action, delta in loader:
            state = state.to(device)
            action = action.to(device)
            delta = delta.to(device)
            pred = model(state, action)
            loss = torch.mean((pred - delta) ** 2)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += float(loss.detach().cpu()) * state.shape[0]
            count += state.shape[0]
        losses.append(total / max(count, 1))
        print(f"[world-model] epoch={epoch + 1:02d} loss={losses[-1]:.8f}")

    return losses


@torch.no_grad()
def rollout_prediction(
    model: WorldModel,
    initial_state: np.ndarray,
    actions: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    predicted = [initial_state.astype(np.float32)]
    state = torch.from_numpy(initial_state.astype(np.float32)).to(device).unsqueeze(0)

    for action_np in actions:
        action = torch.from_numpy(action_np.astype(np.float32)).to(device).unsqueeze(0)
        delta = model(state, action)
        state = state + delta
        state[:, 4:] = torch.from_numpy(initial_state[4:].astype(np.float32)).to(device)
        predicted.append(state.squeeze(0).cpu().numpy())

    return np.stack(predicted, axis=0)


def save_loss_curve(losses: list[float], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4), dpi=140)
    ax.plot(np.arange(1, len(losses) + 1), losses, marker="o", color="#2563eb")
    ax.set_title("World Model Smoke Test Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_trajectory_plot(actual: np.ndarray, predicted: np.ndarray, path: Path) -> None:
    target = actual[0, 4:6]
    fig, ax = plt.subplots(figsize=(6, 6), dpi=150)
    ax.plot(actual[:, 0], actual[:, 1], label="ground truth", color="#0f766e", linewidth=2.5)
    ax.plot(predicted[:, 0], predicted[:, 1], label="predicted", color="#dc2626", linestyle="--", linewidth=2.5)
    ax.scatter([target[0]], [target[1]], marker="*", s=180, color="#f59e0b", label="target", zorder=5)
    ax.scatter([actual[0, 0]], [actual[0, 1]], marker="o", s=70, color="#111827", label="start", zorder=5)
    ax.set_title("Tiny World Model: Future Trajectory Prediction")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(-1.25, 1.25)
    ax.set_ylim(-1.25, 1.25)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def figure_to_rgb(fig: plt.Figure) -> np.ndarray:
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    return rgba[:, :, :3].copy()


def save_rollout_video(actual: np.ndarray, predicted: np.ndarray, path: Path, fps: int = 12) -> None:
    frames: list[np.ndarray] = []
    target = actual[0, 4:6]
    total_steps = actual.shape[0]

    for t in range(total_steps):
        fig, ax = plt.subplots(figsize=(6, 6), dpi=120)
        ax.plot(actual[: t + 1, 0], actual[: t + 1, 1], color="#0f766e", linewidth=2.5, label="ground truth")
        ax.plot(predicted[: t + 1, 0], predicted[: t + 1, 1], color="#dc2626", linestyle="--", linewidth=2.5, label="predicted")
        ax.scatter([target[0]], [target[1]], marker="*", s=160, color="#f59e0b", zorder=5)
        ax.scatter([actual[t, 0]], [actual[t, 1]], marker="o", s=70, color="#0f766e", zorder=6)
        ax.scatter([predicted[t, 0]], [predicted[t, 1]], marker="x", s=80, color="#dc2626", zorder=6)
        ax.text(-1.18, 1.08, f"step {t:02d}/{total_steps - 1}", fontsize=11, color="#111827")
        ax.set_xlim(-1.25, 1.25)
        ax.set_ylim(-1.25, 1.25)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right")
        fig.tight_layout()
        frames.append(figure_to_rgb(fig))
        plt.close(fig)

    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for {path}")

    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    writer.release()


def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    position_error = np.linalg.norm(actual[:, :2] - predicted[:, :2], axis=1)
    return {
        "mean_position_error": float(np.mean(position_error)),
        "final_position_error": float(position_error[-1]),
        "max_position_error": float(np.max(position_error)),
    }


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("[world-model] CUDA requested but unavailable; falling back to CPU")
        args.device = "cpu"

    set_seed(args.seed)
    device = torch.device(args.device)
    states, actions = generate_sequences(args.sequences, args.steps, args.seed)
    dataset = build_dataset(states, actions)
    model = WorldModel()

    losses = train_model(model, dataset, args.epochs, args.batch_size, device)
    demo_index = min(3, args.sequences - 1)
    actual = states[demo_index]
    predicted = rollout_prediction(model, actual[0], actions[demo_index], device)
    metrics = compute_metrics(actual, predicted)

    loss_curve = output_dir / "loss_curve.png"
    trajectory_plot = output_dir / "trajectory_prediction.png"
    video_path = output_dir / "world_model_prediction.mp4"
    summary_path = output_dir / "world_model_summary.json"

    save_loss_curve(losses, loss_curve)
    save_trajectory_plot(actual, predicted, trajectory_plot)
    save_rollout_video(actual, predicted, video_path)

    summary = {
        "status": "ok",
        "description": "Tiny state-prediction world model smoke test.",
        "epochs": args.epochs,
        "sequences": args.sequences,
        "steps": args.steps,
        "device": str(device),
        "final_loss": float(losses[-1]) if losses else math.nan,
        **metrics,
        "outputs": {
            "loss_curve": str(loss_curve.relative_to(PROJECT_ROOT)),
            "trajectory_prediction": str(trajectory_plot.relative_to(PROJECT_ROOT)),
            "video": str(video_path.relative_to(PROJECT_ROOT)),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

