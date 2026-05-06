#!/usr/bin/env python3
"""Create a local project dashboard for recording and interview preparation."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_ROOT / "outputs" / "project_dashboard.md"


ARTIFACTS = [
    ("全局验证曲线", "outputs/verify_all/training_curves.png", "自检入口"),
    ("自检 rollout 视频", "outputs/verify_all/tiny_rollout.mp4", "可视化链路"),
    ("IK 轨迹图", "outputs/ik_trajectory.png", "教学 smoke，不作为官方复现"),
    ("RRT 规划图", "outputs/rrt_planning.png", "教学 smoke，正式规划看 MoveIt2/OMPL"),
    ("UR5e 录像", "assets/ur5e_figure8_tracking.mp4", "官方 MuJoCo Menagerie 资产生成"),
    ("经典模型 loss", "outputs/classic_models/loss_curves.png", "教学 smoke，不作为官方复现"),
    ("经典模型 rollout", "outputs/classic_models/classic_model_rollouts.mp4", "教学 smoke，不作为官方复现"),
    ("FULL Diffusion PushT 成功 rollout", "outputs/full_rollouts/diffusion_pusht_migrated_cuda/videos/pusht_0/eval_episode_0.mp4", "完整推理"),
    ("FULL ACT ALOHA 成功 rollout", "outputs/full_rollouts/act_aloha_transfer_cube_cuda_seed1001/videos/aloha_0/eval_episode_0.mp4", "双臂机器人"),
    ("FULL ACT ALOHA 慢放版", "outputs/full_rollouts/act_aloha_transfer_cube_cuda_seed1001/videos/aloha_0/eval_episode_0_slow2x.mp4", "录屏/PPT"),
    ("FULL ACT ALOHA 失败样本", "outputs/full_rollouts/act_aloha_transfer_cube_cuda/videos/aloha_0/eval_episode_0.mp4", "失败分析"),
    ("FULL SmolVLA LIBERO 成功 rollout", "outputs/full_rollouts/smolvla_libero_spatial_task0_cuda/videos/libero_spatial_0/eval_episode_0.mp4", "语言条件 VLA"),
    ("FULL SmolVLA LIBERO 慢放版", "outputs/full_rollouts/smolvla_libero_spatial_task0_cuda/videos/libero_spatial_0/eval_episode_0_slow8x.mp4", "录屏/PPT"),
    ("ROS2/RViz2/Gazebo 状态", "outputs/ros2_stack/ros2_stack_status.md", "ROS2 软件栈"),
    ("ROS2/Gazebo 演示自检", "outputs/ros2_stack/ros2_gazebo_demo_results.md", "UR5/Gazebo/TB3"),
    ("Official UR5e MoveIt2/OMPL 规划自检", "outputs/moveit2/ur5_moveit_plan_result.md", "官方 UR/MoveIt 配置"),
    ("官方来源审计", "outputs/official_sources/source_audit.md", "资产/代码 provenance"),
    ("仿真策略栈 doctor", "outputs/sim_policy_stack/sim_policy_stack_status.md", "Isaac/ManiSkill/robosuite 路线"),
    ("ManiSkill PushCube 官方录制", "outputs/maniskill/random_action_pushcube/0.mp4", "链路检查，不做效果展示"),
    ("ManiSkill PPO smoke checkpoint", "outputs/maniskill/ppo_vla_smoke/final_ckpt.pt", "链路检查，不做效果展示"),
    ("ManiSkill PPO smoke eval 视频", "outputs/maniskill/ppo_vla_smoke/test_videos/0.mp4", "链路检查，不做效果展示"),
    ("ManiSkill PickCube 官方运动规划长视频", "outputs/maniskill/motionplanning_pickcube_long/pickcube_success_slow_concat.mp4", "3/3 成功，录屏素材"),
    ("ManiSkill PushCube 官方运动规划长视频", "outputs/maniskill/motionplanning_pushcube_long/pushcube_success_slow_concat.mp4", "3/3 成功，录屏素材"),
    ("ManiSkill PPO 2M checkpoint", "outputs/maniskill/ppo_pushcube_2m_official/final_ckpt.pt", "官方 PPO baseline 充分训练"),
    ("ManiSkill PPO 2M 成功长视频", "outputs/maniskill/ppo_pushcube_2m_official/ppo_pushcube_2m_success_slow_concat.mp4", "20/20 final eval 成功"),
    ("robosuite Lift/Panda 官方录制", "outputs/robosuite/random_lift_panda.mp4", "官方 robosuite 环境"),
    ("robomimic Lift PH low_dim 数据集", "datasets/robomimic/lift/ph/low_dim_v15.hdf5", "官方 HDF5，200 条示教"),
    ("robomimic BC Lift 成功长视频", "outputs/robomimic/robomimic_lift_bc_epoch100_success_slow.mp4", "BC 100 epoch，rollout success 1.0"),
    ("ACT 官方 demo", "outputs/model_weights/official_assets/act_aloha_demo.gif", "官方权重"),
    ("Diffusion PushT replay", "outputs/model_weights/official_assets/diffusion_pusht_replay.mp4", "官方权重"),
    ("SmolVLA collage", "outputs/model_weights/official_assets/smolvla_base_collage.gif", "VLA 权重"),
    ("PyBullet quickstart", "outputs/pybullet/pybullet_quickstart.mp4", "仿真对比"),
    ("世界模型视频", "outputs/world_model/world_model_prediction.mp4", "世界模型"),
    ("世界模型轨迹图", "outputs/world_model/trajectory_prediction.png", "世界模型"),
    ("课程对标资料", "resources/course_reference/zdjszx_embodied_course/course_reference_summary.md", "学习结构"),
]


DOCS = [
    ("总路线图", "LEARNING_ROADMAP.md"),
    ("权重优先推理", "docs/13_WEIGHTS_FIRST_INFERENCE_GUIDE.md"),
    ("课程对标升级", "docs/14_COURSE_BENCHMARK_PROJECT_OPTIMIZATION.md"),
    ("触觉/力 VLA", "docs/15_TACTILE_FORCE_VLA_PRIMER.md"),
    ("世界模型", "docs/16_ROBOT_WORLD_MODEL_PRIMER.md"),
    ("Sim2Real/数据采集", "docs/17_SIM2REAL_AND_DATA_COLLECTION.md"),
    ("完整环境 Rollout", "docs/18_FULL_ROLLOUT_REPRODUCTION_GUIDE.md"),
    ("仿真软件栈/ROS2/Isaac", "docs/19_SIMULATION_SOFTWARE_ROS2_ISAAC_RUNBOOK.md"),
    ("官方资产审计/迁移", "docs/20_OFFICIAL_ASSET_AUDIT_AND_MIGRATION.md"),
    ("仿真策略部署路线", "docs/21_SIM_POLICY_DEPLOYMENT_RUNBOOK.md"),
    ("策略效果与长视频升级", "docs/22_POLICY_QUALITY_UPGRADE_RESULTS.md"),
    ("VLA 模型对比", "06_vla/vla_model_comparison.md"),
    ("PPT 素材索引", "09_visualization/ppt_asset_index.md"),
]


WEIGHT_SUMMARIES = [
    "outputs/model_weights/act-aloha-cube_policy_load.json",
    "outputs/model_weights/diffusion-pusht_policy_load.json",
    "outputs/model_weights/smolvla-base_policy_load.json",
    "outputs/model_weights/smolvla-libero_policy_load.json",
]


ROLLOUT_SUMMARIES = [
    ("diffusion-pusht-full", "outputs/full_rollouts/diffusion_pusht_migrated_cuda/eval_info.json"),
    ("act-aloha-full-success", "outputs/full_rollouts/act_aloha_transfer_cube_cuda_seed1001/eval_info.json"),
    ("act-aloha-full-failure-seed1000", "outputs/full_rollouts/act_aloha_transfer_cube_cuda/eval_info.json"),
    ("smolvla-libero-full-success", "outputs/full_rollouts/smolvla_libero_spatial_task0_cuda/eval_info.json"),
]


def check(path: str) -> tuple[str, int | None]:
    full = PROJECT_ROOT / path
    if not full.exists():
        return "missing", None
    if full.is_file():
        return "ready", full.stat().st_size
    return "ready", None


def human_size(size: int | None) -> str:
    if size is None:
        return ""
    units = ["B", "KB", "MB", "GB"]
    value = float(size)
    unit = units[0]
    for unit in units:
        if value < 1024 or unit == units[-1]:
            break
        value /= 1024.0
    return f"{value:.1f} {unit}"


def read_policy_status(path: str) -> str:
    full = PROJECT_ROOT / path
    if not full.exists():
        return "missing"
    try:
        data = json.loads(full.read_text(encoding="utf-8"))
    except Exception:
        return "unreadable"
    return str(data.get("status", "unknown"))


def make_markdown() -> str:
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# VLA 项目本地 Dashboard",
        "",
        f"> 生成时间: {now}",
        "",
        "## 1. 关键素材状态",
        "",
        "| 状态 | 素材 | 路径 | 大小 | 用途 |",
        "|------|------|------|------|------|",
    ]
    for name, path, purpose in ARTIFACTS:
        status, size = check(path)
        mark = "READY" if status == "ready" else "TODO"
        lines.append(f"| {mark} | {name} | `{path}` | {human_size(size)} | {purpose} |")

    lines.extend(
        [
            "",
            "## 2. 文档入口",
            "",
            "| 状态 | 文档 | 路径 |",
            "|------|------|------|",
        ]
    )
    for name, path in DOCS:
        status, _ = check(path)
        mark = "READY" if status == "ready" else "TODO"
        lines.append(f"| {mark} | {name} | `{path}` |")

    lines.extend(
        [
            "",
            "## 3. 官方权重加载状态",
            "",
            "| 模型 | Summary | 状态 |",
            "|------|---------|------|",
        ]
    )
    for path in WEIGHT_SUMMARIES:
        model = Path(path).stem.replace("_policy_load", "")
        lines.append(f"| `{model}` | `{path}` | {read_policy_status(path)} |")

    lines.extend(
        [
            "",
            "## 4. 完整 Rollout 指标",
            "",
            "| 任务 | Eval Info | Success | Avg Reward | Video |",
            "|------|-----------|---------|------------|-------|",
        ]
    )
    for name, path in ROLLOUT_SUMMARIES:
        full = PROJECT_ROOT / path
        if not full.exists():
            lines.append(f"| `{name}` | `{path}` | TODO |  |  |")
            continue
        try:
            data = json.loads(full.read_text(encoding="utf-8"))
            overall = data.get("overall", data.get("aggregated", {}))
            success = overall.get("pc_success", "")
            reward = overall.get("avg_sum_reward", "")
            videos = overall.get("video_paths", [])
            video = videos[0] if videos else ""
            lines.append(f"| `{name}` | `{path}` | {success} | {reward} | `{video}` |")
        except Exception:
            lines.append(f"| `{name}` | `{path}` | unreadable |  |  |")

    lines.extend(
        [
            "",
            "## 5. 推荐下一步",
            "",
            "```bash",
            "cd /home/ubuntu2204/projects/vla",
            "conda run --no-capture-output -n vla python scripts/verify_all.py",
            "xdg-open outputs/full_rollouts/diffusion_pusht_migrated_cuda/videos/pusht_0/eval_episode_0.mp4",
            "xdg-open outputs/full_rollouts/act_aloha_transfer_cube_cuda_seed1001/videos/aloha_0/eval_episode_0.mp4",
            "xdg-open outputs/full_rollouts/act_aloha_transfer_cube_cuda_seed1001/videos/aloha_0/eval_episode_0_slow2x.mp4",
            "xdg-open outputs/full_rollouts/smolvla_libero_spatial_task0_cuda/videos/libero_spatial_0/eval_episode_0_slow8x.mp4",
            "xdg-open docs/19_SIMULATION_SOFTWARE_ROS2_ISAAC_RUNBOOK.md",
            "xdg-open outputs/ros2_stack/ros2_stack_status.md",
            "python3 scripts/ros2_gazebo_demo_runner.py --mode all",
            "xdg-open outputs/ros2_stack/ros2_gazebo_demo_results.md",
            "python3 scripts/moveit2_ur5_demo_runner.py",
            "xdg-open outputs/moveit2/ur5_moveit_plan_result.md",
            "python3 scripts/official_source_audit.py",
            "xdg-open outputs/official_sources/source_audit.md",
            "python3 scripts/sim_policy_stack_doctor.py",
            "xdg-open outputs/sim_policy_stack/sim_policy_stack_status.md",
            "xdg-open outputs/maniskill/motionplanning_pickcube_long/pickcube_success_slow_concat.mp4",
            "xdg-open outputs/maniskill/motionplanning_pushcube_long/pushcube_success_slow_concat.mp4",
            "xdg-open outputs/maniskill/ppo_pushcube_2m_official/ppo_pushcube_2m_success_slow_concat.mp4",
            "xdg-open outputs/robomimic/robomimic_lift_bc_epoch100_success_slow.mp4",
            "xdg-open outputs/robosuite/random_lift_panda.mp4",
            "xdg-open docs/18_FULL_ROLLOUT_REPRODUCTION_GUIDE.md",
            "xdg-open docs/21_SIM_POLICY_DEPLOYMENT_RUNBOOK.md",
            "conda run --no-capture-output -n vla python scripts/make_project_dashboard.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    markdown = make_markdown()
    OUTPUT_PATH.write_text(markdown, encoding="utf-8")
    print(f"[dashboard] wrote {OUTPUT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
