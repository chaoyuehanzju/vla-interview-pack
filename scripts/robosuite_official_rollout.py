#!/usr/bin/env python3
"""Record a robosuite official environment rollout.

This is glue code only: the robot, task, controller, MuJoCo model, and physics
come from the official ARISE-Initiative/robosuite repository.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import imageio.v2 as imageio
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "outputs" / "robosuite" / "random_lift_panda.mp4"
DEFAULT_SUMMARY = ROOT / "outputs" / "robosuite" / "random_lift_panda_summary.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="Lift")
    parser.add_argument("--robot", default="Panda")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--camera", default="agentview")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--summary", default=str(DEFAULT_SUMMARY))
    args = parser.parse_args()

    os.environ.setdefault("MUJOCO_GL", "egl")

    import robosuite as suite

    rng = np.random.default_rng(args.seed)
    output = Path(args.output)
    summary = Path(args.summary)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary.parent.mkdir(parents=True, exist_ok=True)

    env = suite.make(
        env_name=args.env,
        robots=args.robot,
        has_renderer=False,
        has_offscreen_renderer=True,
        use_camera_obs=False,
        camera_names=args.camera,
        camera_heights=args.height,
        camera_widths=args.width,
        control_freq=20,
        horizon=args.steps,
    )

    low, high = env.action_spec
    writer = imageio.get_writer(output, fps=20)
    total_reward = 0.0
    final_done = False
    try:
        env.reset()
        for step in range(args.steps):
            action = rng.uniform(low, high)
            _, reward, done, _ = env.step(action)
            total_reward += float(reward)
            frame = env.sim.render(
                camera_name=args.camera,
                width=args.width,
                height=args.height,
            )[::-1]
            writer.append_data(frame)
            final_done = bool(done)
            if done:
                break
    finally:
        writer.close()
        env.close()

    result = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "source": "ARISE-Initiative/robosuite",
        "env": args.env,
        "robot": args.robot,
        "camera": args.camera,
        "steps": step + 1,
        "done": final_done,
        "return": total_reward,
        "video": str(output.relative_to(ROOT)),
    }
    summary.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
