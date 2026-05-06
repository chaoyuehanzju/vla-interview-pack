#!/usr/bin/env python3
"""Unified VLA inference entrypoint.

This script keeps a stable robot-policy interface while the heavy backends are
introduced gradually:

* tiny: deterministic local educational backend, no downloads.
* openvla: official Hugging Face AutoClass path, gated by --allow-download.
* smolvla: LeRobot policy load/info path, gated by --allow-download.

The action schema used by the local wrapper is:
    [delta_x, delta_y, delta_z, delta_roll, delta_pitch, delta_yaw, gripper_close]

All values are normalized to roughly [-1, 1]. Dataset-specific policies still
need their own normalization and robot adapters.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw


ACTION_SCHEMA = [
    "delta_x",
    "delta_y",
    "delta_z",
    "delta_roll",
    "delta_pitch",
    "delta_yaw",
    "gripper_close",
]


@dataclass
class InferenceResult:
    backend: str
    status: str
    model_id: str
    instruction: str
    image_path: str | None
    action_schema: list[str]
    action: list[float] | None
    notes: list[str]
    created_at: str


def load_or_create_image(path: str | None, size: int = 224) -> tuple[Image.Image, str | None]:
    if path:
        image_path = Path(path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        return Image.open(image_path).convert("RGB").resize((size, size)), str(image_path)

    image = Image.new("RGB", (size, size), (232, 232, 232))
    draw = ImageDraw.Draw(image)
    draw.rectangle((35, 85, 105, 155), fill=(210, 48, 52))
    draw.ellipse((132, 78, 190, 136), fill=(42, 160, 96))
    draw.line((58, 178, 178, 178), fill=(40, 40, 40), width=4)
    return image, None


def deterministic_noise(instruction: str, dim: int) -> np.ndarray:
    digest = hashlib.blake2b(instruction.encode("utf-8"), digest_size=dim).digest()
    values = np.frombuffer(digest, dtype=np.uint8).astype(np.float32)
    return (values / 255.0 - 0.5) * 0.08


def image_spatial_bias(image: Image.Image) -> np.ndarray:
    arr = np.asarray(image).astype(np.float32) / 255.0
    height, width, _ = arr.shape
    yy, xx = np.mgrid[0:height, 0:width]

    red_score = np.clip(arr[..., 0] - 0.5 * (arr[..., 1] + arr[..., 2]), 0.0, 1.0)
    green_score = np.clip(arr[..., 1] - 0.5 * (arr[..., 0] + arr[..., 2]), 0.0, 1.0)
    score = red_score + green_score
    total = float(score.sum())

    if total < 1e-6:
        return np.zeros(3, dtype=np.float32)

    cx = float((xx * score).sum() / total) / max(width - 1, 1)
    cy = float((yy * score).sum() / total) / max(height - 1, 1)
    color_gap = float(green_score.mean() - red_score.mean())
    return np.array([(cx - 0.5) * 0.4, (0.5 - cy) * 0.4, color_gap * 0.25], dtype=np.float32)


def tiny_predict(image: Image.Image, instruction: str) -> tuple[np.ndarray, list[str]]:
    text = instruction.lower()
    action = np.zeros(7, dtype=np.float32)
    notes: list[str] = ["tiny backend is deterministic and intended for interface validation."]

    spatial = image_spatial_bias(image)
    action[:3] += spatial

    if any(word in text for word in ("left", "左")):
        action[0] -= 0.35
        notes.append("keyword left adjusted delta_x.")
    if any(word in text for word in ("right", "右")):
        action[0] += 0.35
        notes.append("keyword right adjusted delta_x.")
    if any(word in text for word in ("forward", "front", "前")):
        action[1] += 0.30
    if any(word in text for word in ("back", "backward", "后")):
        action[1] -= 0.30
    if any(word in text for word in ("up", "lift", "raise", "上", "pick")):
        action[2] += 0.30
    if any(word in text for word in ("down", "lower", "place", "下")):
        action[2] -= 0.20
    if any(word in text for word in ("rotate", "turn", "旋转")):
        action[5] += 0.25
    if any(word in text for word in ("push", "推")):
        action[0] += 0.20 if action[0] >= 0 else -0.20
        action[1] += 0.10
    if any(word in text for word in ("pick", "grasp", "grab", "close", "夹", "抓")):
        action[6] = 1.0
        notes.append("gripper_close set by grasp-like instruction.")
    elif any(word in text for word in ("open", "release", "放开", "松开")):
        action[6] = -1.0
        notes.append("gripper_close opened by release-like instruction.")
    else:
        action[6] = 0.05

    action += deterministic_noise(instruction, 7)
    action[6] = np.clip(action[6], -1.0, 1.0)
    return np.clip(action, -1.0, 1.0), notes


def openvla_prompt(instruction: str, model_id: str) -> str:
    system_prompt = (
        "A chat between a curious user and an artificial intelligence assistant. "
        "The assistant gives helpful, detailed, and polite answers to the user's questions."
    )
    if "v01" in model_id:
        return f"{system_prompt} USER: What action should the robot take to {instruction.lower()}? ASSISTANT:"
    return f"In: What action should the robot take to {instruction.lower()}?\nOut:"


def run_openvla(
    image: Image.Image,
    instruction: str,
    model_id: str,
    unnorm_key: str | None,
    allow_download: bool,
) -> tuple[np.ndarray | None, list[str], str]:
    notes = [
        "OpenVLA backend follows the official AutoProcessor/AutoModelForVision2Seq path.",
        "Use a separate OpenVLA environment for exact reproduction because dependency pins differ.",
    ]
    if not allow_download:
        notes.append("dry run only; pass --allow-download to load weights.")
        return None, notes, "dry_run"

    import torch
    from transformers import AutoModelForVision2Seq, AutoProcessor

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        model_id,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).to(device)
    model.eval()

    prompt = openvla_prompt(instruction, model_id)
    inputs = processor(prompt, image).to(device, dtype=dtype)
    with torch.no_grad():
        action = model.predict_action(**inputs, unnorm_key=unnorm_key, do_sample=False)
    return np.asarray(action, dtype=np.float32).reshape(-1), notes, "ok"


def run_smolvla(model_id: str, allow_download: bool) -> tuple[np.ndarray | None, list[str], str]:
    notes = [
        "SmolVLA real inference needs a LeRobot observation matching the checkpoint features.",
        "Use lerobot-rollout or the async policy server for robot/simulator execution.",
    ]
    if not allow_download:
        notes.append("dry run only; pass --allow-download to load the policy config/weights.")
        return None, notes, "dry_run"

    try:
        from lerobot.policies.smolvla import SmolVLAPolicy
    except ImportError:
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    policy = SmolVLAPolicy.from_pretrained(model_id)
    cfg = policy.config
    notes.append(f"loaded policy with chunk_size={cfg.chunk_size}, n_action_steps={cfg.n_action_steps}.")
    notes.append(f"input_features={list(cfg.input_features.keys())}")
    notes.append(f"output_features={list(cfg.output_features.keys())}")
    return None, notes, "loaded_policy"


def build_result(
    backend: str,
    status: str,
    model_id: str,
    instruction: str,
    image_path: str | None,
    action: np.ndarray | None,
    notes: list[str],
) -> InferenceResult:
    return InferenceResult(
        backend=backend,
        status=status,
        model_id=model_id,
        instruction=instruction,
        image_path=image_path,
        action_schema=ACTION_SCHEMA,
        action=None if action is None else [round(float(x), 6) for x in action.tolist()],
        notes=notes,
        created_at=datetime.now(timezone.utc).isoformat(),
    )


def write_result(result: InferenceResult, output: str | None) -> None:
    payload = asdict(result)
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if output:
        output_path = Path(output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(text + "\n", encoding="utf-8")
        print(f"Wrote {output_path}")
    print(text)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["tiny", "openvla", "smolvla"], default="tiny")
    parser.add_argument("--image", default=None, help="RGB image path. If omitted, a synthetic image is used.")
    parser.add_argument("--instruction", default="push the red block to the green target")
    parser.add_argument("--output", default=None)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--unnorm-key", default="bridge_orig")
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow heavy backends to download/load model weights.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image, image_path = load_or_create_image(args.image)

    if args.backend == "tiny":
        model_id = args.model_id or "local/tiny-vla-interface"
        action, notes = tiny_predict(image, args.instruction)
        status = "ok"
    elif args.backend == "openvla":
        model_id = args.model_id or "openvla/openvla-7b"
        action, notes, status = run_openvla(
            image=image,
            instruction=args.instruction,
            model_id=model_id,
            unnorm_key=args.unnorm_key,
            allow_download=args.allow_download,
        )
    else:
        model_id = args.model_id or "lerobot/smolvla_base"
        action, notes, status = run_smolvla(model_id=model_id, allow_download=args.allow_download)

    default_output = "outputs/vla/tiny_action.json" if args.backend == "tiny" else f"outputs/vla/{args.backend}_result.json"
    output = args.output or default_output
    result = build_result(
        backend=args.backend,
        status=status,
        model_id=model_id,
        instruction=args.instruction,
        image_path=image_path,
        action=action,
        notes=notes,
    )
    write_result(result, output)


if __name__ == "__main__":
    main()
