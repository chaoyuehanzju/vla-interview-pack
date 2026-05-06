#!/usr/bin/env python3
"""Create a robomimic official BC config for Lift low-dim reproduction."""

from __future__ import annotations

import argparse
from pathlib import Path

from robomimic.config import config_factory


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=str(ROOT / "datasets/robomimic/lift/ph/low_dim_v15.hdf5"))
    parser.add_argument("--output", default=str(ROOT / "configs/robomimic_lift_ph_lowdim_bc_100e.json"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--rollout-rate", type=int, default=20)
    parser.add_argument("--rollout-n", type=int, default=10)
    args = parser.parse_args()

    config = config_factory("bc")
    with config.values_unlocked():
        config.experiment.name = "robomimic_lift_ph_lowdim_bc_100e"
        config.experiment.validate = False
        config.experiment.logging.terminal_output_to_txt = False
        config.experiment.logging.log_tb = True
        config.experiment.logging.log_wandb = False
        config.experiment.save.enabled = True
        config.experiment.save.every_n_epochs = 20
        config.experiment.save.on_best_rollout_success_rate = True
        config.experiment.render = False
        config.experiment.render_video = True
        config.experiment.keep_all_videos = True
        config.experiment.video_skip = 3
        config.experiment.rollout.enabled = True
        config.experiment.rollout.n = args.rollout_n
        config.experiment.rollout.horizon = 400
        config.experiment.rollout.rate = args.rollout_rate
        config.experiment.rollout.warmstart = 0
        config.experiment.rollout.terminate_on_success = True

        config.train.data = [{"path": str(Path(args.dataset).resolve())}]
        config.train.output_dir = str((ROOT / "outputs/robomimic/trained_models").resolve())
        config.train.num_data_workers = 0
        config.train.hdf5_cache_mode = "all"
        config.train.hdf5_filter_key = "train"
        config.train.hdf5_validation_filter_key = None
        config.train.cuda = True
        config.train.batch_size = 100
        config.train.num_epochs = args.epochs
        config.train.seed = 1

        config.observation.modalities.obs.low_dim = [
            "robot0_eef_pos",
            "robot0_eef_quat",
            "robot0_gripper_qpos",
            "object",
        ]
        config.observation.modalities.obs.rgb = []
        config.observation.modalities.obs.depth = []
        config.observation.modalities.goal.low_dim = []
        config.observation.modalities.goal.rgb = []
        config.observation.modalities.goal.depth = []

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    config.dump(str(output))
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
