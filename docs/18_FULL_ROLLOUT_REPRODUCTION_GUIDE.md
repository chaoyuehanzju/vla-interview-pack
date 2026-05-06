# 完整环境 Rollout 复现手册

> 更新: 2026-05-06  
> 定位: 本文优先级高于 smoke demo。目标是复现真实闭环：`observation -> policy inference -> action -> env.step -> render/video/metrics`。

---

## 1. 当前已完成

| 路线 | 环境 | 权重 | 状态 | 视频 |
|------|------|------|------|------|
| Diffusion Policy PushT | `gym_pusht/PushT-v0` | `lerobot/diffusion_pusht` | 成功，1 episode，100% | `outputs/full_rollouts/diffusion_pusht_migrated_cuda/videos/pusht_0/eval_episode_0.mp4` |
| ACT ALOHA | `gym_aloha/AlohaTransferCube-v0` | `lerobot/act_aloha_sim_transfer_cube_human` | seed 1001 成功，1 episode，100% | `outputs/full_rollouts/act_aloha_transfer_cube_cuda_seed1001/videos/aloha_0/eval_episode_0.mp4` |
| ACT ALOHA 失败样本 | `gym_aloha/AlohaTransferCube-v0` | 同上 | seed 1000 未成功，用于讲多 seed 评估 | `outputs/full_rollouts/act_aloha_transfer_cube_cuda/videos/aloha_0/eval_episode_0.mp4` |
| SmolVLA LIBERO | `libero_spatial` task 0 | `lerobot/smolvla_libero` | 成功，1 episode，100% | `outputs/full_rollouts/smolvla_libero_spatial_task0_cuda/videos/libero_spatial_0/eval_episode_0.mp4` |

录屏建议优先打开慢放版：

```bash
xdg-open outputs/full_rollouts/act_aloha_transfer_cube_cuda_seed1001/videos/aloha_0/eval_episode_0_slow2x.mp4
xdg-open outputs/full_rollouts/smolvla_libero_spatial_task0_cuda/videos/libero_spatial_0/eval_episode_0_slow8x.mp4
```

---

## 2. Diffusion Policy PushT

先迁移旧 checkpoint 到 LeRobot processor 格式：

```bash
cd /home/ubuntu2204/projects/vla

conda run --no-capture-output -n vla python -m lerobot.processor.migrate_policy_normalization \
  --pretrained-path checkpoints/hf/lerobot__diffusion_pusht \
  --output-dir checkpoints/hf/lerobot__diffusion_pusht_migrated
```

跑完整 rollout：

```bash
conda run --no-capture-output -n vla lerobot-eval \
  --policy.path=checkpoints/hf/lerobot__diffusion_pusht_migrated \
  --env.type=pusht \
  --eval.n_episodes=1 \
  --eval.batch_size=1 \
  --eval.use_async_envs=false \
  --policy.device=cuda \
  --policy.use_amp=false \
  --output_dir=outputs/full_rollouts/diffusion_pusht_migrated_cuda
```

查看：

```bash
xdg-open outputs/full_rollouts/diffusion_pusht_migrated_cuda/videos/pusht_0/eval_episode_0.mp4
cat outputs/full_rollouts/diffusion_pusht_migrated_cuda/eval_info.json
```

已跑结果：

```text
avg_sum_reward = 123.1326
avg_max_reward = 1.0
pc_success = 100.0
video_frames = 283
fps = 10
```

讲法：

```text
这个复现用官方 Diffusion Policy 权重驱动 PushT 环境。每一步输入包括渲染图像和 agent 位置，
policy 生成 2D action，env.step 推动物体，最终完成 T 形块对齐任务。
```

---

## 3. ACT ALOHA 双臂机器人

安装 ALOHA 环境：

```bash
conda run --no-capture-output -n vla python -m pip install 'gym-aloha>=0.1.2,<0.2.0'
```

验证：

```bash
conda run --no-capture-output -n vla python -c "import gymnasium as gym, gym_aloha; print([k for k in gym.envs.registry.keys() if 'Aloha' in k])"
```

迁移权重：

```bash
conda run --no-capture-output -n vla python -m lerobot.processor.migrate_policy_normalization \
  --pretrained-path checkpoints/hf/lerobot__act_aloha_sim_transfer_cube_human \
  --output-dir checkpoints/hf/lerobot__act_aloha_sim_transfer_cube_human_migrated
```

跑成功 seed：

```bash
conda run --no-capture-output -n vla lerobot-eval \
  --policy.path=checkpoints/hf/lerobot__act_aloha_sim_transfer_cube_human_migrated \
  --env.type=aloha \
  --env.task=AlohaTransferCube-v0 \
  --eval.n_episodes=1 \
  --eval.batch_size=1 \
  --eval.use_async_envs=false \
  --policy.device=cuda \
  --policy.use_amp=false \
  --seed=1001 \
  --output_dir=outputs/full_rollouts/act_aloha_transfer_cube_cuda_seed1001
```

查看：

```bash
xdg-open outputs/full_rollouts/act_aloha_transfer_cube_cuda_seed1001/videos/aloha_0/eval_episode_0.mp4
cat outputs/full_rollouts/act_aloha_transfer_cube_cuda_seed1001/eval_info.json
```

已跑结果：

```text
avg_sum_reward = 164.0
avg_max_reward = 4.0
pc_success = 100.0
video_frames = 229
fps = 50
slow_video = outputs/full_rollouts/act_aloha_transfer_cube_cuda_seed1001/videos/aloha_0/eval_episode_0_slow2x.mp4
```

讲法：

```text
这是双臂 ALOHA 在 MuJoCo/dm-control 里的 transfer cube 任务。
输入是 top camera 图像和 14 维双臂状态，ACT 一次输出 100 步 action chunk，
环境逐步推进并录制双机械臂与方块的完整交互。
```

失败 seed 也保留：

```bash
conda run --no-capture-output -n vla lerobot-eval \
  --policy.path=checkpoints/hf/lerobot__act_aloha_sim_transfer_cube_human_migrated \
  --env.type=aloha \
  --env.task=AlohaTransferCube-v0 \
  --eval.n_episodes=1 \
  --eval.batch_size=1 \
  --eval.use_async_envs=false \
  --policy.device=cuda \
  --policy.use_amp=false \
  --seed=1000 \
  --output_dir=outputs/full_rollouts/act_aloha_transfer_cube_cuda
```

seed 1000 当前指标：

```text
avg_sum_reward = 77.0
avg_max_reward = 2.0
pc_success = 0.0
```

这可以用于面试解释：机器人策略评估必须看多 seed、多 episode，不能只拿一条成功视频。

---

## 4. SmolVLA + LIBERO 语言任务机器人

这是当前项目最重要的 VLA 复现证据：开源 SmolVLA 权重在 LIBERO 官方 MuJoCo 场景里做完整闭环推理。

```text
输入: 两路相机图像 + 机器人状态 + 语言任务
模型: SmolVLA policy, backbone 为 HuggingFaceTB/SmolVLM2-500M-Video-Instruct
输出: 7 维末端执行器动作
闭环: policy.select_action -> LIBERO env.step -> render -> success metric
```

LIBERO runtime 安装。注意 `egl_probe` 与 CMake 4.x 不兼容，所以先把 Python `cmake` 固定到 3.x：

```bash
conda run --no-capture-output -n vla python -m pip install --force-reinstall 'cmake>=3.29,<4.0'
conda run --no-capture-output -n vla python -m pip install --no-build-isolation 'egl_probe==1.0.2' 'hf-egl-probe==1.0.2'
conda run --no-capture-output -n vla python -m pip install 'hf-libero>=0.1.3,<0.2.0'
```

验证 benchmark：

```bash
conda run --no-capture-output -n vla python -c "from libero.libero import benchmark; b=benchmark.get_benchmark('libero_spatial')(); print(b.n_tasks)"
```

第一次运行会自动下载 LIBERO MuJoCo 资产到 `~/.cache/libero/assets`。如果 Hugging Face 需要走 Clash 代理，可在命令前加：

```bash
export http_proxy=http://127.0.0.1:7897
export https_proxy=http://127.0.0.1:7897
export HTTP_PROXY=http://127.0.0.1:7897
export HTTPS_PROXY=http://127.0.0.1:7897
```

先跑 2 步短测，确认环境、渲染、policy 接口全部打通：

```bash
MUJOCO_GL=egl conda run --no-capture-output -n vla lerobot-eval \
  --policy.path=checkpoints/hf/lerobot__smolvla_libero \
  --env.type=libero \
  --env.task=libero_spatial \
  --env.task_ids='[0]' \
  --env.observation_height=256 \
  --env.observation_width=256 \
  --env.episode_length=2 \
  --eval.n_episodes=1 \
  --eval.batch_size=1 \
  --eval.use_async_envs=false \
  --policy.device=cuda \
  --policy.use_amp=false \
  --rename_map='{"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}' \
  --output_dir=outputs/full_rollouts/smolvla_libero_spatial_cuda_debug2_rename
```

再跑完整 episode：

```bash
MUJOCO_GL=egl conda run --no-capture-output -n vla lerobot-eval \
  --policy.path=checkpoints/hf/lerobot__smolvla_libero \
  --env.type=libero \
  --env.task=libero_spatial \
  --env.task_ids='[0]' \
  --eval.n_episodes=1 \
  --eval.batch_size=1 \
  --eval.use_async_envs=false \
  --policy.device=cuda \
  --policy.use_amp=false \
  --rename_map='{"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}' \
  --output_dir=outputs/full_rollouts/smolvla_libero_spatial_task0_cuda
```

查看：

```bash
xdg-open outputs/full_rollouts/smolvla_libero_spatial_task0_cuda/videos/libero_spatial_0/eval_episode_0.mp4
cat outputs/full_rollouts/smolvla_libero_spatial_task0_cuda/eval_info.json
```

已跑结果：

```text
task = libero_spatial task_id 0
avg_sum_reward = 1.0
avg_max_reward = 1.0
pc_success = 100.0
success_step = about 77
video_frames = 78
fps = 80
slow_video = outputs/full_rollouts/smolvla_libero_spatial_task0_cuda/videos/libero_spatial_0/eval_episode_0_slow8x.mp4
```

讲法：

```text
这是 SmolVLA 在 LIBERO 语言条件机器人任务上的完整推理。
环境是真实 MuJoCo/robosuite 场景，包含机械臂、碗、盘子、桌面和初始化状态。
模型根据相机图像、机器人状态和语言任务输出连续动作，直到环境 success signal 触发。
```

关键参数解释：

```text
--env.task=libero_spatial
选择 LIBERO spatial suite。

--env.task_ids='[0]'
只跑第 0 个任务，便于录屏和复现实验固定。

--rename_map='{"observation.images.image":"observation.images.camera1","observation.images.image2":"observation.images.camera2"}'
SmolVLA checkpoint 的相机名是 camera1/camera2/camera3，而 LIBERO env 默认相机名是 image/image2。
这个参数不是改模型，只是做官方 LeRobot 接口重命名。

MUJOCO_GL=egl
使用离屏 EGL 渲染，适合 Ubuntu 本地/远程录制。
```

如果不加 `rename_map`，会报：

```text
Feature mismatch between dataset/environment and policy config.
Missing features: observation.images.camera1/camera2/camera3
Extra features: observation.images.image/image2
```

这不是模型失败，而是环境相机 key 与 checkpoint 相机 key 不一致。

旧命令如果只写下面这样，可能会卡在特征名校验或一次性跑全部任务：

```bash
conda run --no-capture-output -n vla lerobot-eval \
  --policy.path=checkpoints/hf/lerobot__smolvla_libero \
  --env.type=libero \
  --env.task=libero_spatial \
  --eval.n_episodes=1 \
  --eval.batch_size=1 \
  --eval.use_async_envs=false \
  --policy.device=cuda \
  --policy.use_amp=false \
  --output_dir=outputs/full_rollouts/smolvla_libero_spatial_cuda
```

---

## 5. 当前优先级

```text
P0 已完成: Diffusion Policy PushT 完整推理成功视频
P0 已完成: ACT ALOHA 双臂机器人成功视频
P0 已完成: SmolVLA LIBERO 语言任务机器人成功视频
P0 已完成: ROS2/RViz2 UR5 TF 自检、Gazebo VLA world `/clock`、TurtleBot3 `/cmd_vel -> /odom` 运动闭环
P1 已完成: UR5 MoveIt2/OMPL RRTConnect 规划，18 点轨迹
P2 待做: Isaac Lab / IsaacLab Arena 独立环境
```

smoke demo 只保留为自检，不再作为主要展示材料。

ROS2/RViz2/Gazebo/Isaac 软件栈的完整路线见：

```text
docs/19_SIMULATION_SOFTWARE_ROS2_ISAAC_RUNBOOK.md
```

ROS2/Gazebo 自动自检入口：

```bash
cd /home/ubuntu2204/projects/vla
python3 scripts/ros2_gazebo_demo_runner.py --mode all
xdg-open outputs/ros2_stack/ros2_gazebo_demo_results.md

python3 scripts/moveit2_ur5_demo_runner.py
xdg-open outputs/moveit2/ur5_moveit_plan_result.md
```
