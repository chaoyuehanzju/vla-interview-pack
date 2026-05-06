# 官方算法进仿真环境路线

> 更新: 2026-05-06  
> 目标: 不再停留在玩具 demo，而是用官方仓库、官方环境、官方 baseline，把算法放进完整机器人仿真闭环里，形成可录屏、可讲解、可复现的材料。

---

## 0. 本轮质量升级结论

你指出的两个问题是对的：旧视频里 `random rollout` 和 `5120 step PPO smoke` 只能证明链路通，不能证明“策略学会了任务”；单集短视频也不适合录制讲解。

本轮已经补齐三类可展示素材：

| 类型 | 任务 | 状态 | 指标 | 推荐视频 |
|------|------|------|------|----------|
| 官方求解器 | ManiSkill PickCube-v1 | READY | 3/3 success | `outputs/maniskill/motionplanning_pickcube_long/pickcube_success_slow_concat.mp4` |
| 官方求解器 | ManiSkill PushCube-v1 | READY | 3/3 success | `outputs/maniskill/motionplanning_pushcube_long/pushcube_success_slow_concat.mp4` |
| 官方 RL baseline | ManiSkill PPO PushCube-v1 | READY | final eval 20 episodes, success_once=1.0, success_at_end=1.0 | `outputs/maniskill/ppo_pushcube_2m_official/ppo_pushcube_2m_success_slow_concat.mp4` |
| 官方 IL baseline | robomimic BC Lift/Panda | READY | epoch 100 rollout success_rate=1.0 | `outputs/robomimic/robomimic_lift_bc_epoch100_success_slow.mp4` |

旧的 `outputs/maniskill/random_action_pushcube/0.mp4`、`outputs/maniskill/ppo_vla_smoke/test_videos/0.mp4`、`outputs/robosuite/random_lift_panda.mp4` 只作为“环境和录制链路证据”，不要作为最终效果视频录入 PPT。

打开新素材：

```bash
cd /home/ubuntu2204/projects/vla

xdg-open outputs/maniskill/motionplanning_pickcube_long/pickcube_success_slow_concat.mp4
xdg-open outputs/maniskill/motionplanning_pushcube_long/pushcube_success_slow_concat.mp4
xdg-open outputs/maniskill/ppo_pushcube_2m_official/ppo_pushcube_2m_success_slow_concat.mp4
xdg-open outputs/robomimic/robomimic_lift_bc_epoch100_success_slow.mp4
```

---

## 1. 当前结论

| 路线 | 官方来源 | 仿真环境 | 本地状态 | 已有证据 |
|------|----------|----------|----------|----------|
| ManiSkill 官方运动规划 | `haosulab/ManiSkill` | PickCube-v1 / PushCube-v1 | READY | 3 集成功轨迹 + 30s 慢放合成视频 |
| ManiSkill PPO 2M | `third_party/ManiSkill/examples/baselines/ppo/ppo.py` | PushCube-v1 | READY | `outputs/maniskill/ppo_pushcube_2m_official/final_ckpt.pt` + 38s 成功长视频 |
| ManiSkill random / PPO smoke | `haosulab/ManiSkill` | PushCube-v1 | READY chain check | 只证明环境/训练/录制链路，不做效果展示 |
| robosuite rollout | `ARISE-Initiative/robosuite` | robosuite / MuJoCo | READY chain check | `outputs/robosuite/random_lift_panda.mp4` |
| robomimic BC | `ARISE-Initiative/robomimic` | robosuite Lift/Panda | READY | 官方 Lift PH low_dim dataset + BC 100 epoch + success 1.0 video |
| robomimic BC-RNN / IQL | `ARISE-Initiative/robomimic` | robosuite datasets | NEXT | 复用已下载数据集，下一步训练时序 IL / offline RL |
| LIBERO + SmolVLA | `Lifelong-Robot-Learning/LIBERO` + LeRobot | LIBERO / robosuite / MuJoCo | READY | `outputs/full_rollouts/smolvla_libero_spatial_task0_cuda/videos/libero_spatial_0/eval_episode_0.mp4` |
| Isaac Lab RL/IL/sim2sim | `isaac-sim/IsaacLab` | Isaac Sim / PhysX / RTX | SOURCE READY, RUNTIME MISSING | `third_party/IsaacLab` 已克隆 |

一句话边界：ManiSkill 和 robosuite 已能在 `vla` 环境里跑；IsaacLab 源码已经补齐，但 Isaac Sim 运行时很重，必须新建独立环境后再执行训练和录屏。

---

## 2. 总自检

```bash
cd /home/ubuntu2204/projects/vla

python3 scripts/sim_policy_stack_doctor.py
xdg-open outputs/sim_policy_stack/sim_policy_stack_status.md

python3 scripts/official_source_audit.py
xdg-open outputs/official_sources/source_audit.md
```

你要看三类结果：

```text
1. repos: ManiSkill / robosuite / robomimic / LIBERO / IsaacLab 都来自官方 GitHub remote
2. imports: mani_skill / sapien / robosuite / robomimic / libero 为 READY；isaacsim 暂为 MISSING
3. evidence: ManiSkill motion planning、ManiSkill PPO 2M、robomimic BC、SmolVLA LIBERO 视频文件为 READY
```

---

## 3. ManiSkill: 官方 PPO 进仿真

### 3.1 官方运动规划成功 rollout

这一步使用 ManiSkill 仓库里的官方 Panda motion planning solution，不是本地手写求解器。它适合先录“机器人真实完成任务”的可视化基准，用来和后面的 RL/IL 策略对照。

环境说明：ManiSkill motion planning 依赖 `mplib/toppra` 二进制扩展，本地已把 `vla` 环境的 NumPy 调整为 `1.26.4`，以匹配这些扩展的 ABI；`cv2`、`toppra`、`mplib` import 已验证通过。

```bash
cd /home/ubuntu2204/projects/vla

rm -rf outputs/maniskill/motionplanning_pickcube_long
GIT_PYTHON_GIT_EXECUTABLE=/home/ubuntu2204/anaconda3/bin/git \
conda run --no-capture-output -n vla python \
  third_party/ManiSkill/mani_skill/examples/motionplanning/panda/run.py \
  -e PickCube-v1 \
  -n 3 \
  --only-count-success \
  --save-video \
  --record-dir outputs/maniskill/motionplanning_pickcube_long \
  --traj-name pickcube_success \
  --sim-backend cpu \
  --render-mode rgb_array

rm -rf outputs/maniskill/motionplanning_pushcube_long
GIT_PYTHON_GIT_EXECUTABLE=/home/ubuntu2204/anaconda3/bin/git \
conda run --no-capture-output -n vla python \
  third_party/ManiSkill/mani_skill/examples/motionplanning/panda/run.py \
  -e PushCube-v1 \
  -n 3 \
  --only-count-success \
  --save-video \
  --record-dir outputs/maniskill/motionplanning_pushcube_long \
  --traj-name pushcube_success \
  --sim-backend cpu \
  --render-mode rgb_array
```

本地已验证：

```text
PickCube-v1: 3/3 success, success_rate=1.0
PushCube-v1: 3/3 success, success_rate=1.0
```

为了录屏讲解，已把 3 集短视频合成慢放长视频：

```bash
xdg-open outputs/maniskill/motionplanning_pickcube_long/pickcube_success_slow_concat.mp4
xdg-open outputs/maniskill/motionplanning_pushcube_long/pushcube_success_slow_concat.mp4
```

### 3.2 环境链路随机视频

```bash
cd /home/ubuntu2204/projects/vla

rm -rf outputs/maniskill/random_action_pushcube
conda run --no-capture-output -n vla python \
  third_party/ManiSkill/mani_skill/examples/demo_random_action.py \
  -e PushCube-v1 \
  -o state \
  -b cpu \
  -rb cpu \
  --render-mode rgb_array \
  --record-dir outputs/maniskill/random_action_pushcube \
  -s 0 \
  --quiet

xdg-open outputs/maniskill/random_action_pushcube/0.mp4
```

这条只用于证明官方环境、渲染、视频录制通了，不当作算法效果。

### 3.3 官方 PPO smoke 小训练

```bash
cd /home/ubuntu2204/projects/vla/third_party/ManiSkill/examples/baselines/ppo

conda run --no-capture-output -n vla python ppo.py \
  --env_id=PushCube-v1 \
  --num_envs=16 \
  --num_eval_envs=1 \
  --total_timesteps=5120 \
  --eval_freq=1 \
  --num-steps=16 \
  --num_eval_steps=50 \
  --update_epochs=2 \
  --num_minibatches=4 \
  --exp_name=vla_smoke
```

训练结束后把 checkpoint 归档到项目输出目录：

```bash
cd /home/ubuntu2204/projects/vla
mkdir -p outputs/maniskill/ppo_vla_smoke
cp -a third_party/ManiSkill/examples/baselines/ppo/runs/vla_smoke/. outputs/maniskill/ppo_vla_smoke/
```

### 3.4 官方 PPO smoke 推理评估并录视频

```bash
cd /home/ubuntu2204/projects/vla/third_party/ManiSkill/examples/baselines/ppo

GIT_PYTHON_GIT_EXECUTABLE=/home/ubuntu2204/anaconda3/bin/git \
conda run --no-capture-output -n vla python ppo.py \
  --env_id=PushCube-v1 \
  --evaluate \
  --checkpoint=/home/ubuntu2204/projects/vla/outputs/maniskill/ppo_vla_smoke/final_ckpt.pt \
  --num_eval_envs=1 \
  --num_eval_steps=80 \
  --exp_name=vla_smoke_eval

xdg-open /home/ubuntu2204/projects/vla/outputs/maniskill/ppo_vla_smoke/test_videos/0.mp4
```

面试说法要严谨：这是官方 PPO baseline 的本地 smoke train/eval，训练步数很小，目标是证明“官方算法能进入官方仿真并产生 policy checkpoint 和 rollout 视频”，不是宣称达到论文 benchmark。

### 3.5 官方 PPO 2M 充分训练与成功推理

这一步才是录制“RL 策略学会 PushCube”的素材。它仍然使用 ManiSkill 官方 PPO baseline，只把步数从 smoke 的 `5120` 提升到官方 README 推荐量级 `2_000_000`。

```bash
cd /home/ubuntu2204/projects/vla

rm -rf third_party/ManiSkill/examples/baselines/ppo/runs/ppo_pushcube_2m_official
cd third_party/ManiSkill/examples/baselines/ppo

GIT_PYTHON_GIT_EXECUTABLE=/home/ubuntu2204/anaconda3/bin/git \
conda run --no-capture-output -n vla python ppo.py \
  --env_id=PushCube-v1 \
  --num_envs=2048 \
  --update_epochs=8 \
  --num_minibatches=32 \
  --total_timesteps=2000000 \
  --eval_freq=10 \
  --num-steps=20 \
  --num_eval_envs=1 \
  --num_eval_steps=1000 \
  --exp_name=ppo_pushcube_2m_official
```

独立加载 checkpoint 做最终推理评估：

```bash
cd /home/ubuntu2204/projects/vla/third_party/ManiSkill/examples/baselines/ppo

GIT_PYTHON_GIT_EXECUTABLE=/home/ubuntu2204/anaconda3/bin/git \
conda run --no-capture-output -n vla python ppo.py \
  --env_id=PushCube-v1 \
  --evaluate \
  --checkpoint=runs/ppo_pushcube_2m_official/final_ckpt.pt \
  --num_eval_envs=1 \
  --num_eval_steps=1000 \
  --exp_name=ppo_pushcube_2m_official_eval
```

本地最终评估结果：

```text
evaluated episodes: 20
eval_success_once_mean: 1.0
eval_success_at_end_mean: 1.0
eval_return_mean: 41.7614
eval_episode_len_mean: 50.0
```

归档和播放：

```bash
cd /home/ubuntu2204/projects/vla

mkdir -p outputs/maniskill/ppo_pushcube_2m_official
cp -a third_party/ManiSkill/examples/baselines/ppo/runs/ppo_pushcube_2m_official/. \
  outputs/maniskill/ppo_pushcube_2m_official/

xdg-open outputs/maniskill/ppo_pushcube_2m_official/ppo_pushcube_2m_success_slow_concat.mp4
```

---

## 4. robosuite: 官方机器人任务录屏

```bash
cd /home/ubuntu2204/projects/vla

PYTHONPATH=third_party/robosuite MUJOCO_GL=egl \
conda run --no-capture-output -n vla python scripts/robosuite_official_rollout.py \
  --env Lift \
  --robot Panda \
  --steps 80 \
  --camera agentview \
  --output outputs/robosuite/random_lift_panda.mp4 \
  --summary outputs/robosuite/random_lift_panda_summary.json

xdg-open outputs/robosuite/random_lift_panda.mp4
```

这条路线的重点是：环境、机器人、控制器、MuJoCo 模型都来自官方 robosuite；本地脚本只负责采样 action、渲染 frame、写 mp4 和 JSON summary。

下一步要升级为“算法推理”时，不改 robosuite 环境，直接接 robomimic 训练出的 agent 或加载已有 robomimic checkpoint：

```bash
PYTHONPATH=third_party/robomimic conda run --no-capture-output -n vla python \
  third_party/robomimic/robomimic/scripts/run_trained_agent.py \
  --agent <trained_model.pth> \
  --n_rollouts 5 \
  --render_video \
  --video_path outputs/robomimic/<task>_rollout.mp4
```

---

## 5. robomimic: BC / BC-RNN / ACT-like IL 路线

robomimic 是 robosuite 的官方离线模仿学习/离线强化学习栈。本轮已经把 Lift/Panda 的官方 `ph/low_dim_v15.hdf5` 数据集下载到本地，并完成 BC 100 epoch 训练与成功推理录屏。

先确认官方配置系统可用：

```bash
cd /home/ubuntu2204/projects/vla

PYTHONPATH=third_party/robomimic conda run --no-capture-output -n vla python -c "\
from robomimic.config import config_factory; \
import robomimic.utils.obs_utils as ObsUtils; \
cfg=config_factory('bc'); \
ObsUtils.initialize_obs_utils_with_config(cfg); \
print('robomimic official algo', cfg.algo_name)"
```

已缓存的数据集：

```text
datasets/robomimic/lift/ph/low_dim_v15.hdf5
total trajectories: 200
total transitions: 9666
env: Lift / Panda / OSC_POSE / control_freq=20
```

复查数据集：

```bash
cd /home/ubuntu2204/projects/vla

PYTHONPATH=third_party/robomimic conda run --no-capture-output -n vla python \
  third_party/robomimic/robomimic/scripts/get_dataset_info.py \
  --dataset datasets/robomimic/lift/ph/low_dim_v15.hdf5 \
  --verbose
```

生成本项目使用的 BC 配置：

```bash
cd /home/ubuntu2204/projects/vla

PYTHONPATH=third_party/robomimic conda run --no-capture-output -n vla python \
  scripts/create_robomimic_lift_bc_config.py \
  --epochs 100 \
  --rollout-rate 20 \
  --rollout-n 10
```

训练官方 BC：

```bash
cd /home/ubuntu2204/projects/vla

PYTHONPATH=third_party/robomimic:third_party/robosuite \
MUJOCO_GL=egl \
HTTPS_PROXY=http://127.0.0.1:7897 \
HTTP_PROXY=http://127.0.0.1:7897 \
conda run --no-capture-output -n vla python \
  third_party/robomimic/robomimic/scripts/train.py \
  --config configs/robomimic_lift_ph_lowdim_bc_100e.json
```

本地训练结果：

```text
epoch 20 rollout success_rate: 0.4
epoch 40 rollout success_rate: 0.7
epoch 60 rollout success_rate: 0.8
epoch 80 rollout success_rate: 1.0
epoch 100 rollout success_rate: 1.0
final train action loss: 0.02198
```

播放成功推理长视频：

```bash
xdg-open outputs/robomimic/robomimic_lift_bc_epoch100_success_slow.mp4
```

原始训练输出位置：

```text
outputs/robomimic/trained_models/robomimic_lift_ph_lowdim_bc_100e/20260506171412/
```

后续路线是：

```text
download_datasets.py -> get_dataset_info.py -> train.py --config config.json -> run_trained_agent.py --render_video
```

下一批建议任务：

| 优先级 | 任务 | 算法 | 目标素材 |
|--------|------|------|----------|
| P0 done | Lift / Panda | BC | 机械臂抓 cube 的完整训练和推理 |
| P1 | Lift / Panda | BC-RNN | 展示时序观测和长时程控制 |
| P1 | Can / Panda | BC / BC-RNN | 展示更复杂物体操控 |
| P1 | Square / Panda | IQL / BCQ 可选 | 展示离线 RL 与 IL 区别 |

---

## 6. Isaac Lab: 官方 RL/IL/sim2sim 路线

源码已准备：

```bash
cd /home/ubuntu2204/projects/vla
git -C third_party/IsaacLab rev-parse --short HEAD
find third_party/IsaacLab/scripts/reinforcement_learning -maxdepth 2 -name 'train.py' -o -name 'play.py'
find third_party/IsaacLab/scripts/imitation_learning -maxdepth 3 -name '*.py'
find third_party/IsaacLab/scripts/sim2sim_transfer -maxdepth 3 -type f
```

IsaacLab 本地 README 标明当前 checkout 面向 Python 3.11，并要求与 Isaac Sim 4.5 / 5.0 / 5.1 匹配。不要把它塞进 `vla` 环境，下一步新建独立环境后执行：

```bash
cd /home/ubuntu2204/projects/vla/third_party/IsaacLab

# 安装完成后先列环境
./isaaclab.sh -p scripts/environments/list_envs.py

# RL smoke: Franka reaching
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Reach-Franka-v0 \
  --num_envs 32 \
  --max_iterations 20 \
  --headless

# Policy replay / 推理录屏
./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Reach-Franka-v0 \
  --num_envs 1 \
  --checkpoint <checkpoint.pt>

# robomimic imitation learning 入口
./isaaclab.sh -p scripts/imitation_learning/robomimic/train.py \
  --task <isaaclab_task> \
  --dataset <dataset.hdf5>

# sim2sim transfer 入口
./isaaclab.sh -p scripts/sim2sim_transfer/rsl_rl_transfer.py \
  --config scripts/sim2sim_transfer/config/newton_to_physx_go2.yaml
```

录屏目标不是空场景，而是三段：

```text
1. Isaac Lab Franka reaching/lift RL 训练画面或 TensorBoard 曲线
2. 训练后 play.py 策略推理视频
3. sim2sim transfer 脚本/配置展示：同一策略从一个物理后端迁到另一个后端
```

---

## 7. 面试材料记录模板

每条路线都按同一格式记录：

```text
论文/算法:
官方仓库:
仿真器:
任务:
观测:
动作:
控制频率:
训练/推理命令:
checkpoint:
rollout 视频:
指标:
失败样本:
我做的工程工作:
边界说明:
```

本项目当前最稳的讲法：

```text
我先用 LeRobot/ACT/Diffusion/SmolVLA 跑通 MuJoCo/LIBERO 的完整 policy rollout；
随后清理非官方 URDF/XML，切到 ROS 官方 UR description、MoveIt 官方 UR config、MuJoCo Menagerie；
再把 ManiSkill 官方 PPO baseline 和 robosuite 官方 Lift/Panda 环境纳入同一个 doctor；
IsaacLab 已经克隆官方源码并梳理 RL/IL/sim2sim 入口，下一步在独立 Isaac Sim 环境中执行。
```
