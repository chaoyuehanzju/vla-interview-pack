#!/usr/bin/env python3
"""Weights-first helper for open VLA and robot policy checkpoints.

The project uses this script to keep training as a smoke test while making
pretrained checkpoint download, inspection, and visual inference the main path.
Large checkpoints are dry-run by default so a laptop GPU does not accidentally
spend hours downloading models it cannot run comfortably.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
HF_ROOT = ROOT / "checkpoints" / "hf"
OUTPUT_DIR = ROOT / "outputs" / "model_weights"
LARGE_DOWNLOAD_GB = 2.0


@dataclass(frozen=True)
class ModelEntry:
    key: str
    model_id: str
    source: str
    family: str
    priority: str
    local_role: str
    expected_size_gb: float | None
    local_fit: str
    status: str
    run_hint: str
    notes: str
    license_note: str = "See upstream model card or repository."


MODEL_CATALOG: list[ModelEntry] = [
    ModelEntry(
        key="smolvla-base",
        model_id="lerobot/smolvla_base",
        source="huggingface",
        family="VLA / LeRobot",
        priority="P0",
        local_role="Primary local pretrained VLA checkpoint to download first.",
        expected_size_gb=0.85,
        local_fit="Good for local storage; real rollout needs latest LeRobot/py3.12 environment.",
        status="open weights",
        run_hint="download, inspect config, then run LeRobot rollout/policy server in lerobot-src env.",
        notes="SmolVLA is the best first real VLA target for an 8GB laptop workflow.",
    ),
    ModelEntry(
        key="smolvla-libero",
        model_id="lerobot/smolvla_libero",
        source="huggingface",
        family="VLA / LIBERO",
        priority="P0",
        local_role="Best VLA checkpoint for simulator visualization and interview recording.",
        expected_size_gb=0.85,
        local_fit="Good for local storage; use LIBERO/LeRobot matching observation schema.",
        status="open weights",
        run_hint="download and pair with LIBERO tasks for visual rollout material.",
        notes="Fine-tuned SmolVLA variant is more suitable for local simulator demos than the base model.",
    ),
    ModelEntry(
        key="act-aloha-cube",
        model_id="lerobot/act_aloha_sim_transfer_cube_human",
        source="huggingface",
        family="ACT / LeRobot",
        priority="P0",
        local_role="Classic ACT pretrained policy for quick checkpoint-based explanation.",
        expected_size_gb=0.20,
        local_fit="Downloaded comfortably on this machine; good first classic-policy checkpoint.",
        status="open weights",
        run_hint="download, inspect config, then use LeRobot ACT policy for simulated ALOHA material.",
        notes="Use this instead of long local ACT training when making PPT/video assets.",
    ),
    ModelEntry(
        key="diffusion-pusht",
        model_id="lerobot/diffusion_pusht",
        source="huggingface",
        family="Diffusion Policy / LeRobot",
        priority="P0",
        local_role="Classic Diffusion Policy pretrained checkpoint for PushT visual inference.",
        expected_size_gb=0.98,
        local_fit="Downloaded comfortably on this machine; good first PushT visual-inference checkpoint.",
        status="open weights",
        run_hint="download and run PushT evaluation/rollout via LeRobot or local adapter.",
        notes="This is the most useful classic-policy checkpoint for quick video material.",
    ),
    ModelEntry(
        key="diffusion-pusht-keypoints",
        model_id="lerobot/diffusion_pusht_keypoints",
        source="huggingface",
        family="Diffusion Policy / LeRobot",
        priority="P1",
        local_role="Keypoint-observation Diffusion Policy variant for explaining observation design.",
        expected_size_gb=0.93,
        local_fit="Likely small enough; verify with inspect before download.",
        status="open weights",
        run_hint="download after diffusion-pusht if you want a perception/keypoint comparison.",
        notes="Good for interview discussion: low-dimensional/keypoint observations versus images.",
    ),
    ModelEntry(
        key="openvla-7b",
        model_id="openvla/openvla-7b",
        source="huggingface",
        family="OpenVLA",
        priority="P1",
        local_role="Classic 7B VLA checkpoint for architecture study and remote/isolated inference.",
        expected_size_gb=14.05,
        local_fit="Too large for comfortable 8GB local GPU inference; use openvla env or remote GPU.",
        status="open weights",
        run_hint="inspect locally; download only with --allow-large when you have disk/GPU ready.",
        notes="High interview value, but not the first local visual inference target.",
    ),
    ModelEntry(
        key="openvla-libero-spatial",
        model_id="openvla/openvla-7b-finetuned-libero-spatial",
        source="huggingface",
        family="OpenVLA / LIBERO",
        priority="P1",
        local_role="Official OpenVLA LIBERO checkpoint for benchmark-style simulator videos.",
        expected_size_gb=14.05,
        local_fit="Large 7B-class checkpoint; use isolated OpenVLA env or remote GPU.",
        status="open weights",
        run_hint="download only after OpenVLA env and LIBERO eval harness are ready.",
        notes="Useful when you want an official VLA benchmark checkpoint instead of base OpenVLA.",
    ),
    ModelEntry(
        key="pi0-base",
        model_id="lerobot/pi0_base",
        source="huggingface",
        family="pi0 / LeRobot",
        priority="P2",
        local_role="Frontier VLA reference checkpoint, mostly for study on this laptop.",
        expected_size_gb=13.04,
        local_fit="Too large for comfortable 8GB local GPU inference.",
        status="open weights",
        run_hint="inspect only; train/infer on remote GPU or separate large-memory machine.",
        notes="Good for PPT comparison with SmolVLA and OpenVLA.",
        license_note="Gemma-derived license; check model card before redistribution.",
    ),
    ModelEntry(
        key="pi05-base",
        model_id="lerobot/pi05_base",
        source="huggingface",
        family="pi0.5 / LeRobot",
        priority="P2",
        local_role="Newer frontier VLA reference checkpoint, mostly for study on this laptop.",
        expected_size_gb=13.47,
        local_fit="Too large for comfortable 8GB local GPU inference.",
        status="open weights",
        run_hint="inspect only; use remote GPU for real inference.",
        notes="Good for latest-model comparison and interview Q&A.",
        license_note="Gemma-derived license; check model card before redistribution.",
    ),
    ModelEntry(
        key="pi0fast-base",
        model_id="lerobot/pi0fast-base",
        source="huggingface",
        family="pi0-FAST / LeRobot",
        priority="P2",
        local_role="FAST action-tokenizer VLA reference checkpoint.",
        expected_size_gb=10.89,
        local_fit="Large frontier checkpoint; inspect before download.",
        status="open weights",
        run_hint="inspect only first; use latest LeRobot source environment.",
        notes="Useful to explain action tokenization versus continuous/flow actions.",
        license_note="Check upstream model card before redistribution.",
    ),
]


OPENPI_CHECKPOINTS: list[dict[str, str]] = [
    {
        "key": "openpi-pi0-base",
        "model_id": "gs://openpi-assets/checkpoints/pi0_base",
        "role": "base checkpoint for fine-tuning",
        "local_fit": "requires OpenPI uv/Docker; not a main vla env download",
    },
    {
        "key": "openpi-pi0-fast-base",
        "model_id": "gs://openpi-assets/checkpoints/pi0_fast_base",
        "role": "base autoregressive pi0-FAST checkpoint",
        "local_fit": "requires OpenPI uv/Docker; large-memory recommended",
    },
    {
        "key": "openpi-pi05-base",
        "model_id": "gs://openpi-assets/checkpoints/pi05_base",
        "role": "base pi0.5 checkpoint for fine-tuning",
        "local_fit": "requires OpenPI uv/Docker; large-memory recommended",
    },
    {
        "key": "openpi-pi05-droid",
        "model_id": "gs://openpi-assets/checkpoints/pi05_droid",
        "role": "expert checkpoint for DROID-style inference",
        "local_fit": "good frontier reference; use OpenPI server on stronger GPU",
    },
    {
        "key": "openpi-pi05-libero",
        "model_id": "gs://openpi-assets/checkpoints/pi05_libero",
        "role": "expert checkpoint for LIBERO benchmark inference",
        "local_fit": "good benchmark reference; use OpenPI uv/Docker environment",
    },
]


SMOLVLA_BACKBONE_REQUIRED_FILES = [
    "config.json",
    "generation_config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.json",
    "model.safetensors",
]


def catalog_by_key() -> dict[str, ModelEntry]:
    return {entry.key: entry for entry in MODEL_CATALOG}


def ensure_dirs() -> None:
    HF_ROOT.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def hf_api() -> Any:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:  # pragma: no cover - only used as env diagnostic
        raise SystemExit("huggingface_hub is required: pip install huggingface-hub") from exc
    return HfApi()


def hf_model_info(model_id: str) -> dict[str, Any]:
    api = hf_api()
    info = api.model_info(model_id, files_metadata=True)
    files = []
    total_size = 0
    for sibling in info.siblings:
        size = int(sibling.size or 0)
        total_size += size
        files.append({"rfilename": sibling.rfilename, "size": size})
    largest = sorted(files, key=lambda item: item["size"], reverse=True)[:8]
    return {
        "model_id": model_id,
        "private": bool(info.private),
        "downloads": info.downloads,
        "likes": info.likes,
        "tags": info.tags or [],
        "sha": info.sha,
        "last_modified": None if info.last_modified is None else info.last_modified.isoformat(),
        "file_count": len(files),
        "total_size": total_size,
        "total_size_gb": round(total_size / 1024**3, 3),
        "largest_files": largest,
    }


def local_dir_for(model_id: str) -> Path:
    return HF_ROOT / model_id.replace("/", "__")


def dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def local_status(model_id: str) -> dict[str, Any]:
    path = local_dir_for(model_id)
    size = dir_size_bytes(path)
    return {
        "path": str(path),
        "downloaded": path.exists() and size > 0,
        "size_gb": round(size / 1024**3, 3),
    }


def human_gb(value: float | None) -> str:
    return "unknown" if value is None else f"{value:.2f} GB"


def print_table(rows: list[list[str]]) -> None:
    widths = [0] * len(rows[0])
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))
    for row in rows:
        print("  ".join(cell.ljust(widths[idx]) for idx, cell in enumerate(row)))


def write_catalog_outputs(include_live: bool) -> dict[str, Any]:
    ensure_dirs()
    live: dict[str, Any] = {}
    if include_live:
        for entry in MODEL_CATALOG:
            if entry.source != "huggingface":
                continue
            try:
                print(f"[live] querying {entry.model_id} ...", flush=True)
                live[entry.key] = hf_model_info(entry.model_id)
            except Exception as exc:  # pragma: no cover - network diagnostic
                live[entry.key] = {"error": f"{type(exc).__name__}: {exc}"}

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "root": str(ROOT),
        "hf_cache_root": str(HF_ROOT),
        "large_download_threshold_gb": LARGE_DOWNLOAD_GB,
        "models": [
            {**asdict(entry), "local": local_status(entry.model_id)}
            for entry in MODEL_CATALOG
        ],
        "openpi_checkpoints": OPENPI_CHECKPOINTS,
        "live_hf_info": live,
    }
    (OUTPUT_DIR / "open_weight_catalog.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (OUTPUT_DIR / "open_weight_catalog.md").write_text(render_catalog_md(payload), encoding="utf-8")
    return payload


def render_catalog_md(payload: dict[str, Any]) -> str:
    lines = [
        "# Open Weight Catalog",
        "",
        f"Generated: `{payload['generated_at']}`",
        f"HF cache root: `{payload['hf_cache_root']}`",
        "",
        "## Priority Route",
        "",
        "Training is only a smoke test in this project. The main route is:",
        "",
        "```text",
        "download open checkpoints -> inspect schema -> run local/isolated inference -> record videos -> explain in PPT",
        "```",
        "",
        "## Hugging Face Checkpoints",
        "",
        "| Key | Model | Priority | Size | Local | Local Fit | Role |",
        "|-----|-------|----------|------|-------|-----------|------|",
    ]
    live = payload.get("live_hf_info", {})
    for item in payload["models"]:
        info = live.get(item["key"], {})
        size = info.get("total_size_gb", item.get("expected_size_gb"))
        lines.append(
            "| {key} | `{model_id}` | {priority} | {size} | {local} | {fit} | {role} |".format(
                key=item["key"],
                model_id=item["model_id"],
                priority=item["priority"],
                size=human_gb(size),
                local=(
                    f"downloaded {item['local']['size_gb']:.2f} GB"
                    if item.get("local", {}).get("downloaded")
                    else "not downloaded"
                ),
                fit=item["local_fit"],
                role=item["local_role"],
            )
        )
    lines.extend(
        [
            "",
            "## OpenPI GCS Checkpoints",
            "",
            "| Key | Checkpoint | Role | Local Fit |",
            "|-----|------------|------|-----------|",
        ]
    )
    for item in payload["openpi_checkpoints"]:
        lines.append(f"| {item['key']} | `{item['model_id']}` | {item['role']} | {item['local_fit']} |")
    lines.extend(
        [
            "",
            "## Default Commands",
            "",
            "```bash",
            "conda run -n vla python scripts/model_weight_manager.py catalog --live",
            "conda run -n vla python scripts/model_weight_manager.py inspect --model smolvla-base",
            "conda run -n vla python scripts/model_weight_manager.py download --model smolvla-base",
            "conda run -n vla python scripts/model_weight_manager.py visualize-demo",
            "```",
            "",
            "Use `--allow-large` only when you intentionally want to download multi-GB checkpoints.",
            "",
        ]
    )
    return "\n".join(lines)


def command_catalog(args: argparse.Namespace) -> int:
    payload = write_catalog_outputs(include_live=args.live)
    rows = [["Key", "Model", "Priority", "Expected Size", "Local", "Local Fit"]]
    for entry in MODEL_CATALOG:
        status = local_status(entry.model_id)
        rows.append([
            entry.key,
            entry.model_id,
            entry.priority,
            human_gb(entry.expected_size_gb),
            f"downloaded {status['size_gb']:.2f} GB" if status["downloaded"] else "not downloaded",
            entry.local_fit,
        ])
    print_table(rows)
    print()
    print(f"Wrote {OUTPUT_DIR / 'open_weight_catalog.md'}")
    print(f"Wrote {OUTPUT_DIR / 'open_weight_catalog.json'}")
    if not args.live:
        print("Tip: add --live to query current Hugging Face metadata and exact file sizes.")
    if payload.get("live_hf_info"):
        print("Live Hugging Face metadata included.")
    return 0


def resolve_model(key_or_id: str) -> ModelEntry:
    catalog = catalog_by_key()
    if key_or_id in catalog:
        return catalog[key_or_id]
    for entry in MODEL_CATALOG:
        if entry.model_id == key_or_id:
            return entry
    raise SystemExit(f"Unknown model '{key_or_id}'. Run catalog to see valid keys.")


def command_inspect(args: argparse.Namespace) -> int:
    entry = resolve_model(args.model)
    if entry.source != "huggingface":
        raise SystemExit("Only Hugging Face models can be inspected by this command.")
    print(f"[inspect] querying Hugging Face metadata for {entry.model_id} ...", flush=True)
    info = hf_model_info(entry.model_id)
    print(json.dumps({"catalog": asdict(entry), "hf": info}, indent=2, ensure_ascii=False))
    return 0


def command_download(args: argparse.Namespace) -> int:
    entry = resolve_model(args.model)
    if entry.source != "huggingface":
        raise SystemExit("Only Hugging Face models can be downloaded by this command.")

    print(f"[download] checking Hugging Face metadata for {entry.model_id} ...", flush=True)
    info = hf_model_info(entry.model_id)
    size_gb = float(info["total_size_gb"])
    target = local_dir_for(entry.model_id)
    print(f"Model: {entry.model_id}")
    print(f"Size:  {size_gb:.3f} GB")
    print(f"Dir:   {target}")

    if size_gb > LARGE_DOWNLOAD_GB and not args.allow_large:
        print()
        print(
            f"Dry-run stop: {entry.key} is larger than {LARGE_DOWNLOAD_GB:.1f} GB. "
            "Re-run with --allow-large if you intentionally want this download."
        )
        return 0
    if args.dry_run:
        print("Dry run requested; no files downloaded.")
        return 0

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("huggingface_hub is required: pip install huggingface-hub") from exc

    ensure_dirs()
    print(f"[download] starting snapshot download for {entry.model_id} ...", flush=True)
    downloaded = snapshot_download(
        repo_id=entry.model_id,
        local_dir=target,
    )
    print(f"Downloaded to {downloaded}")
    return 0


def command_openpi(args: argparse.Namespace) -> int:
    rows = [["Key", "Checkpoint", "Role", "Local Fit"]]
    for item in OPENPI_CHECKPOINTS:
        rows.append([item["key"], item["model_id"], item["role"], item["local_fit"]])
    print_table(rows)
    print()
    print("OpenPI checkpoints are downloaded by the OpenPI code with download.maybe_download(...).")
    print("Recommended cache root:")
    print(f"  OPENPI_DATA_HOME={ROOT / 'checkpoints' / 'openpi'}")
    print()
    print("Example:")
    print("  cd third_party/openpi")
    print("  OPENPI_DATA_HOME=/home/ubuntu2204/projects/vla/checkpoints/openpi uv run scripts/serve_policy.py ...")
    return 0


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def policy_class(policy_type: str) -> Any:
    if policy_type == "act":
        from lerobot.policies.act.modeling_act import ACTPolicy

        return ACTPolicy
    if policy_type == "diffusion":
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy

        return DiffusionPolicy
    if policy_type == "smolvla":
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        return SmolVLAPolicy
    raise SystemExit(f"Unsupported policy type for local load smoke: {policy_type}")


def hf_cache_status(repo_id: str, filenames: list[str]) -> dict[str, Any]:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return {
            "repo_id": repo_id,
            "available": False,
            "missing": filenames,
            "cached": [],
            "error": "huggingface_hub is not installed",
        }

    cached: list[str] = []
    missing: list[str] = []
    for filename in filenames:
        found = try_to_load_from_cache(repo_id=repo_id, filename=filename)
        if isinstance(found, str) and Path(found).exists():
            cached.append(filename)
        else:
            missing.append(filename)
    return {
        "repo_id": repo_id,
        "available": len(missing) == 0,
        "cached": cached,
        "missing": missing,
        "required_files": filenames,
    }


def write_blocked_policy_load(
    entry: ModelEntry,
    path: Path,
    output: Path,
    reason: str,
    detail: dict[str, Any],
) -> None:
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_key": entry.key,
        "model_id": entry.model_id,
        "path": str(path),
        "status": "blocked",
        "reason": reason,
        "detail": detail,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"Wrote {output}")


def command_load_policy(args: argparse.Namespace) -> int:
    entry = resolve_model(args.model)
    path = Path(args.path) if args.path else local_dir_for(entry.model_id)
    config_path = path / "config.json"
    if not config_path.exists():
        raise SystemExit(f"Missing config.json in {path}. Download the checkpoint first.")

    raw_config = read_json(config_path)
    raw_policy_type = raw_config.get("type")
    if not raw_policy_type:
        raise SystemExit(f"Missing policy type in {config_path}")
    print(
        f"[load-policy] loading {entry.key} from {path} "
        f"(type={raw_policy_type}, device={args.device}) ...",
        flush=True,
    )

    output = Path(args.output) if args.output else OUTPUT_DIR / f"{entry.key}_policy_load.json"
    if raw_policy_type == "smolvla":
        backbone_id = raw_config.get("vlm_model_name", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct")
        status = hf_cache_status(backbone_id, SMOLVLA_BACKBONE_REQUIRED_FILES)
        if not status["available"] and not args.allow_backbone_download:
            print(
                f"[load-policy] blocked: SmolVLA backbone cache is incomplete for {backbone_id}. "
                "Use --allow-backbone-download when network is available.",
                flush=True,
            )
            write_blocked_policy_load(
                entry=entry,
                path=path,
                output=output,
                reason="missing_smolvla_backbone_cache",
                detail=status,
            )
            return 2
        if status["available"] and not args.allow_backbone_download:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            print("[load-policy] SmolVLA backbone cache found; using offline mode.", flush=True)

    cls = policy_class(raw_policy_type)

    from lerobot.configs.policies import PreTrainedConfig

    cfg = PreTrainedConfig.from_pretrained(path, local_files_only=True)
    cfg.device = args.device

    print(f"[load-policy] instantiating {cls.__name__}; this may take 10-60 seconds ...", flush=True)
    policy = cls.from_pretrained(path, config=cfg, local_files_only=True, strict=args.strict)
    print("[load-policy] policy loaded; writing schema summary ...", flush=True)
    info = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_key": entry.key,
        "model_id": entry.model_id,
        "path": str(path),
        "policy_type": cfg.type,
        "device": cfg.device,
        "class": f"{cls.__module__}.{cls.__name__}",
        "parameter_count": sum(param.numel() for param in policy.parameters()),
        "input_features": {
            key: {"type": str(value.type), "shape": list(value.shape)}
            for key, value in cfg.input_features.items()
        },
        "output_features": {
            key: {"type": str(value.type), "shape": list(value.shape)}
            for key, value in cfg.output_features.items()
        },
        "chunk_size": getattr(cfg, "chunk_size", None),
        "n_action_steps": getattr(cfg, "n_action_steps", None),
        "status": "loaded_policy",
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(info, indent=2, ensure_ascii=False))
    print(f"Wrote {output}")
    return 0


def command_visualize_demo(args: argparse.Namespace) -> int:
    output = Path(args.output)
    cmd = [
        sys.executable,
        str(ROOT / "06_vla" / "unified_vla_inference.py"),
        "--backend",
        "tiny",
        "--instruction",
        args.instruction,
        "--output",
        str(output),
    ]
    if args.image:
        cmd.extend(["--image", args.image])
    completed = subprocess.run(cmd, cwd=ROOT, text=True, check=False)
    return completed.returncode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    catalog = sub.add_parser("catalog", help="Print and write the open checkpoint catalog.")
    catalog.add_argument("--live", action="store_true", help="Query live Hugging Face metadata and file sizes.")

    inspect = sub.add_parser("inspect", help="Inspect one Hugging Face model without downloading weights.")
    inspect.add_argument("--model", required=True, help="Catalog key or Hugging Face repo id.")

    download = sub.add_parser("download", help="Download one Hugging Face model snapshot.")
    download.add_argument("--model", required=True, help="Catalog key or Hugging Face repo id.")
    download.add_argument("--allow-large", action="store_true", help="Allow downloads larger than 2 GB.")
    download.add_argument("--dry-run", action="store_true", help="Inspect and print target path only.")

    sub.add_parser("openpi", help="Print OpenPI GCS checkpoint notes.")

    load = sub.add_parser("load-policy", help="Load a downloaded LeRobot policy and report its schema.")
    load.add_argument("--model", required=True, help="Catalog key or Hugging Face repo id.")
    load.add_argument("--path", default=None, help="Optional local checkpoint path.")
    load.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="Device for the load smoke.")
    load.add_argument("--strict", action="store_true", help="Use strict state-dict loading.")
    load.add_argument(
        "--allow-backbone-download",
        action="store_true",
        help="For SmolVLA, allow downloading the HuggingFaceTB/SmolVLM2 backbone if it is not cached.",
    )
    load.add_argument("--output", default=None)

    visual = sub.add_parser("visualize-demo", help="Run the local tiny VLA visual inference demo.")
    visual.add_argument("--image", default="outputs/verify_all/trajectory.png")
    visual.add_argument("--instruction", default="push the block to the green target")
    visual.add_argument("--output", default="outputs/model_weights/tiny_visual_inference.json")

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.command == "catalog":
        return command_catalog(args)
    if args.command == "inspect":
        return command_inspect(args)
    if args.command == "download":
        return command_download(args)
    if args.command == "openpi":
        return command_openpi(args)
    if args.command == "load-policy":
        return command_load_policy(args)
    if args.command == "visualize-demo":
        return command_visualize_demo(args)
    raise ValueError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
