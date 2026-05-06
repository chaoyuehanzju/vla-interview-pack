#!/usr/bin/env python3
"""Compose short rollout clips into a slower, presentation-friendly video."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio


def compose(inputs: list[Path], output: Path, fps: int, slow_factor: int) -> dict[str, object]:
    output.parent.mkdir(parents=True, exist_ok=True)
    frames = 0
    source_frames = 0
    with imageio.get_writer(output, fps=fps) as writer:
        for path in inputs:
            reader = imageio.get_reader(path)
            try:
                for frame in reader:
                    source_frames += 1
                    for _ in range(slow_factor):
                        writer.append_data(frame)
                        frames += 1
            finally:
                reader.close()
    return {
        "output": str(output),
        "inputs": [str(path) for path in inputs],
        "fps": fps,
        "slow_factor": slow_factor,
        "source_frames": source_frames,
        "written_frames": frames,
        "duration_seconds": frames / fps if fps else None,
        "bytes": output.stat().st_size,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", action="append", required=True, help="Input mp4 path. Repeat for multiple clips.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--fps", type=int, default=20)
    parser.add_argument("--slow-factor", type=int, default=3)
    args = parser.parse_args()

    inputs = [Path(path) for path in args.input]
    missing = [str(path) for path in inputs if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing input videos: {missing}")
    result = compose(inputs, Path(args.output), args.fps, args.slow_factor)
    summary = Path(args.summary)
    summary.parent.mkdir(parents=True, exist_ok=True)
    summary.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
