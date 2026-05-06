#!/usr/bin/env python3
"""Run a headless PyBullet scene and export a short MP4 for PPT material."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "pybullet"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--seed", type=int, default=11)
    return parser.parse_args()


def make_box(pb, half_extents: tuple[float, float, float], rgba: tuple[float, float, float, float]) -> int:
    collision = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=half_extents)
    visual = pb.createVisualShape(pb.GEOM_BOX, halfExtents=half_extents, rgbaColor=rgba)
    return collision, visual


def render_frame(pb, width: int, height: int) -> np.ndarray:
    view = pb.computeViewMatrix(
        cameraEyePosition=[2.1, -2.2, 1.45],
        cameraTargetPosition=[0.0, 0.0, 0.35],
        cameraUpVector=[0, 0, 1],
    )
    proj = pb.computeProjectionMatrixFOV(
        fov=50,
        aspect=width / height,
        nearVal=0.02,
        farVal=10.0,
    )
    _, _, rgb, _, _ = pb.getCameraImage(
        width,
        height,
        viewMatrix=view,
        projectionMatrix=proj,
        renderer=pb.ER_TINY_RENDERER,
    )
    return np.reshape(rgb, (height, width, 4))[:, :, :3].astype(np.uint8)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)

    try:
        import pybullet as p
        import pybullet_data
    except Exception as exc:  # pragma: no cover - import guard for user machines
        raise SystemExit(
            "PyBullet is not available. Install it with: conda run -n vla pip install pybullet"
        ) from exc

    client = p.connect(p.DIRECT)
    video_path = args.output_dir / "pybullet_quickstart.mp4"
    summary_path = args.output_dir / "pybullet_quickstart_summary.json"

    try:
        p.resetSimulation()
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)
        p.setTimeStep(1.0 / 240.0)
        p.loadURDF("plane.urdf")

        collision, visual = make_box(p, (0.12, 0.12, 0.12), (0.11, 0.47, 0.84, 1.0))
        bodies = []
        for i in range(5):
            body = p.createMultiBody(
                baseMass=0.45,
                baseCollisionShapeIndex=collision,
                baseVisualShapeIndex=visual,
                basePosition=[-0.45 + 0.22 * i, 0.0, 0.22 + 0.18 * i],
                baseOrientation=p.getQuaternionFromEuler([0.05 * i, 0.02 * i, 0.15 * i]),
            )
            bodies.append(body)

        sphere_collision = p.createCollisionShape(p.GEOM_SPHERE, radius=0.11)
        sphere_visual = p.createVisualShape(p.GEOM_SPHERE, radius=0.11, rgbaColor=(0.95, 0.55, 0.12, 1.0))
        sphere = p.createMultiBody(
            baseMass=0.35,
            baseCollisionShapeIndex=sphere_collision,
            baseVisualShapeIndex=sphere_visual,
            basePosition=[-0.75, -0.15, 0.9],
        )
        p.resetBaseVelocity(sphere, linearVelocity=[1.15, 0.25, 0.0], angularVelocity=[0.0, 4.0, 0.0])
        bodies.append(sphere)

        writer = cv2.VideoWriter(
            str(video_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            args.fps,
            (args.width, args.height),
        )
        if not writer.isOpened():
            raise RuntimeError(f"Could not open video writer for {video_path}")

        substeps_per_frame = max(1, int(240 / args.fps))
        for frame_idx in range(args.steps):
            for _ in range(substeps_per_frame):
                p.stepSimulation()
            frame = render_frame(p, args.width, args.height)
            label = f"PyBullet DIRECT smoke test | frame {frame_idx + 1:03d}/{args.steps:03d}"
            cv2.putText(
                frame,
                label,
                (24, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (20, 20, 20),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                label,
                (24, 42),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (245, 245, 245),
                1,
                cv2.LINE_AA,
            )
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()

        final_positions = {}
        for idx, body in enumerate(bodies):
            pos, orn = p.getBasePositionAndOrientation(body)
            final_positions[f"body_{idx}"] = {
                "position": [float(v) for v in pos],
                "orientation_quat": [float(v) for v in orn],
            }

        summary = {
            "status": "ok",
            "description": "Headless PyBullet physics and TinyRenderer video smoke test.",
            "steps": args.steps,
            "fps": args.fps,
            "width": args.width,
            "height": args.height,
            "video": str(video_path.relative_to(PROJECT_ROOT)),
            "final_positions": final_positions,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
    finally:
        p.disconnect(client)


if __name__ == "__main__":
    main()

