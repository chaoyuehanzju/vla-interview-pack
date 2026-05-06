# 官方代码复现运行手册

> 更新: 2026-05-05  
> 目标: 你下一步可以按顺序交互式运行、录制素材、学习知识点。  
> 原则: 官方仓库和官方权重优先；本地脚本只做 doctor、路径适配、结果收集和可视化。

---

## 1. 当前准备状态

先运行官方仓库 doctor：

```bash
cd /home/ubuntu2204/projects/vla
conda run -n vla python scripts/official_repo_doctor.py
```

本轮结果已保存到：

```text
outputs/official_repos/official_repo_status.md
outputs/official_repos/official_repo_status.json
```

再运行开源权重清单：

```bash
conda run -n vla python scripts/model_weight_manager.py catalog --live
```

当前已下载并加载过的权重：

| 权重 | 状态 | 产物 |
|------|------|------|
| `lerobot/smolvla_base` | 已下载，policy load 通过 | `outputs/model_weights/smolvla-base_policy_load.json` |
| `lerobot/smolvla_libero` | 已下载，policy load 通过，LIBERO rollout 成功 | `outputs/full_rollouts/smolvla_libero_spatial_task0_cuda/eval_info.json` |
| `lerobot/act_aloha_sim_transfer_cube_human` | 已下载，policy load 通过 | `outputs/model_weights/act-aloha-cube_policy_load.json` |
| `lerobot/diffusion_pusht` | 已下载，policy load 通过 | `outputs/model_weights/diffusion-pusht_policy_load.json` |

当前状态摘要：

| 官方仓库 | 状态 | 说明 |
|----------|------|------|
| LeRobot installed release | PASS | 主 `vla` 环境可用官方 release |
| LeRobot source main | BLOCKED | cloned main 使用 Python 3.12 语法，需 `lerobot-src` py3.12 环境 |
| ACT official | PASS | `third_party/act` import 已通过，完整仿真需 ACT 隔离环境 |
| Diffusion Policy official | PASS | workspace import 和 Hydra help 已通过 |
| robomimic official | PASS | BC config smoke 已通过 |
| robosuite official | PASS | Lift/Panda 无渲染 step 已通过 |
| LIBERO official | PASS | `libero_spatial` benchmark 初始化通过，已配置 `~/.libero/config.yaml` |
| PythonRobotics official | PASS | RRTStar smoke 已通过 |
| OpenPI official | PASS | 源码/uv 工程就绪，重模型需独立 uv 环境 |
| OMPL official | PASS | 源码就绪，Python binding 需单独 build |
| VLA evaluation harness | PASS | 源码就绪，建议 uv 环境 |
| OpenVLA official | BLOCKED | 主环境 transformers/json_numpy/依赖不匹配，必须 `openvla` 隔离环境 |
| ManiSkill official | BLOCKED | 主环境缺 `sapien`，必须 `maniskill` 隔离环境 |

---

## 2. 交互式运行顺序

建议你下一步按这个顺序跑，难度从低到高：

```text
权重清单/加载 -> 完整 rollout 视频 -> PythonRobotics/robosuite/LIBERO
    -> Diffusion Policy/ACT/SmolVLA 官方权重复跑
    -> OpenVLA/OpenPI/ManiSkill/VLA evaluation
```

原因：

| 阶段 | 为什么先跑 |
|------|------------|
| 权重清单/加载 | 直接验证真实 checkpoint、schema、参数量，训练只做 smoke |
| 官方可视化素材 | ACT/DP checkpoint 自带 demo/curve，可直接用于 PPT |
| PythonRobotics | 经典规划算法，依赖最轻，适合录屏讲基础 |
| robosuite | 官方 MuJoCo manipulation benchmark，能快速出仿真环境素材 |
| robomimic | 官方 imitation learning 框架，适合讲 BC/RNN/Transformer policy |
| LIBERO | VLA/长期任务 benchmark，适合连接 OpenVLA/OpenPI |
| Diffusion Policy | 经典论文官方仓库，训练依赖和数据更重 |
| ACT | ALOHA 原始实现，官方依赖偏旧，需要隔离 |
| OpenVLA/OpenPI | 大模型显存/版本要求高，最后推进 |

---

## 3. 已可直接运行的官方 smoke 命令

### 3.1 权重优先验收

```bash
conda run -n vla python scripts/model_weight_manager.py load-policy --model act-aloha-cube --device cpu
conda run -n vla python scripts/model_weight_manager.py load-policy --model diffusion-pusht --device cpu
conda run -n vla python scripts/model_weight_manager.py load-policy --model smolvla-libero --device cpu
conda run -n vla python scripts/model_weight_manager.py visualize-demo
```

直接打开素材：

```bash
xdg-open outputs/model_weights/official_assets/act_aloha_demo.gif
xdg-open outputs/model_weights/official_assets/diffusion_pusht_replay.mp4
xdg-open outputs/model_weights/official_assets/smolvla_base_collage.gif
```

### 3.1.1 完整 rollout 优先验收

不要把上面的 demo 当作主成果。当前主成果是下面三条完整闭环视频：

```bash
xdg-open outputs/full_rollouts/diffusion_pusht_migrated_cuda/videos/pusht_0/eval_episode_0.mp4
xdg-open outputs/full_rollouts/act_aloha_transfer_cube_cuda_seed1001/videos/aloha_0/eval_episode_0.mp4
xdg-open outputs/full_rollouts/smolvla_libero_spatial_task0_cuda/videos/libero_spatial_0/eval_episode_0.mp4
xdg-open docs/18_FULL_ROLLOUT_REPRODUCTION_GUIDE.md
```

复跑命令统一收在 `docs/18_FULL_ROLLOUT_REPRODUCTION_GUIDE.md`。

### 3.2 PythonRobotics RRT*

```bash
PYTHONPATH=third_party/PythonRobotics \
conda run -n vla python -c "from PathPlanning.RRTStar.rrt_star import RRTStar; p=RRTStar(start=[0,0], goal=[1,1], obstacle_list=[], rand_area=[-2,2], max_iter=5); path=p.planning(animation=False); print(path is not None)"
```

录制素材建议：

```text
对比本项目 scripts/simulate_rrt.py 和 PythonRobotics 官方 RRTStar。
```

### 3.3 robosuite Lift/Panda

```bash
PYTHONPATH=third_party/robosuite \
conda run -n vla python -c "import numpy as np, robosuite as suite; env=suite.make(env_name='Lift', robots='Panda', has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False); obs=env.reset(); low, high=env.action_spec; obs, reward, done, info=env.step(np.random.uniform(low, high)); print('reward', reward, 'obs_keys', len(obs)); env.close()"
```

后续录制时再打开 renderer 或 offscreen video。

### 3.4 robomimic BC config

```bash
PYTHONPATH=third_party/robomimic \
conda run -n vla python -c "from robomimic.config import config_factory; import robomimic.utils.obs_utils as ObsUtils; cfg=config_factory('bc'); ObsUtils.initialize_obs_utils_with_config(cfg); print(cfg.algo_name)"
```

真正训练需要 robomimic hdf5 dataset：

```bash
PYTHONPATH=third_party/robomimic \
conda run -n vla python third_party/robomimic/robomimic/scripts/train.py --config <config.json>
```

### 3.5 LIBERO benchmark

我已预先创建：

```text
~/.libero/config.yaml
```

验证命令：

```bash
PYTHONPATH=third_party/LIBERO \
conda run -n vla python -c "from libero.libero import benchmark; b=benchmark.get_benchmark('libero_spatial')(); print(b.n_tasks)"
```

### 3.6 Diffusion Policy official

官方 workspace import：

```bash
PYTHONPATH=third_party/diffusion_policy \
conda run -n vla python -c "from diffusion_policy.workspace.train_diffusion_unet_lowdim_workspace import TrainDiffusionUnetLowdimWorkspace; print('ok')"
```

官方 Hydra help：

```bash
PYTHONPATH=third_party/diffusion_policy \
conda run -n vla python third_party/diffusion_policy/train.py --help
```

后续训练入口：

```bash
PYTHONPATH=third_party/diffusion_policy \
conda run -n vla python third_party/diffusion_policy/train.py \
  --config-dir=third_party/diffusion_policy/diffusion_policy/config \
  --config-name=train_diffusion_unet_lowdim_workspace \
  task=pusht_lowdim \
  training.device=cuda:0
```

### 3.7 ACT official

主环境已能 import 官方 policy：

```bash
PYTHONPATH=third_party/act:third_party/act/detr \
conda run -n vla python -c "import pyquaternion, rospkg; import policy; print('act official import ok')"
```

完整官方仿真/训练依赖旧版 MuJoCo/dm_control，建议独立环境：

```bash
conda create -n act_official python=3.8.10 -y
conda run -n act_official pip install torch torchvision pyquaternion pyyaml rospkg pexpect mujoco==2.3.7 dm_control==1.0.14 opencv-python matplotlib einops packaging h5py ipython
conda run -n act_official pip install -e third_party/act/detr
```

---

## 4. 必须隔离环境的仓库

### 4.1 OpenVLA

不要把 OpenVLA 官方依赖装进主 `vla` 环境。原因：

```text
OpenVLA 官方 requirements-min.txt pin:
transformers==4.40.1
tokenizers==0.19.1
timm==0.9.10
```

当前主环境为了 LeRobot/其它工具使用更新版本。准备命令：

```bash
conda create -n openvla python=3.10 -y
conda run -n openvla pip install -r third_party/openvla/requirements-min.txt
conda run -n openvla pip install json-numpy fastapi uvicorn draccus rich
conda run -n openvla pip install -e third_party/openvla
```

推理 server：

```bash
PYTHONPATH=third_party/openvla \
conda run -n openvla python third_party/openvla/vla-scripts/deploy.py \
  --openvla_path openvla/openvla-7b \
  --host 0.0.0.0 \
  --port 8000
```

### 4.2 OpenPI

官方建议 uv/Docker：

```bash
cd third_party/openpi
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

注意：OpenPI PyTorch 路线会 patch transformers，必须留在它自己的 `.venv`。

### 4.3 ManiSkill

主环境缺 `sapien`，不要硬装进主环境。建议：

```bash
conda create -n maniskill python=3.10 -y
conda run -n maniskill pip install -e third_party/ManiSkill
```

### 4.4 LeRobot source main / SmolVLA

`third_party/lerobot` 当前 main 分支使用 Python 3.12 新语法。建议：

```bash
conda create -n lerobot-src python=3.12 -y
conda run -n lerobot-src pip install -e "third_party/lerobot[smolvla]"
```

主 `vla` 环境先使用已安装的 LeRobot release。

---

## 5. 录制素材建议

| 素材 | 命令/来源 | PPT 讲法 |
|------|-----------|----------|
| PythonRobotics RRT* | `third_party/PythonRobotics` | “经典规划算法用官方 PythonRobotics 对照验证” |
| robosuite Lift | `third_party/robosuite` | “标准 MuJoCo manipulation benchmark” |
| robomimic config/train | `third_party/robomimic` | “官方模仿学习框架，BC/RNN/Transformer policy” |
| LIBERO tasks | `third_party/LIBERO` | “VLA 长期任务 benchmark” |
| Diffusion Policy Hydra config | `third_party/diffusion_policy/train.py --help` | “官方 Diffusion Policy 训练入口和任务配置” |
| ACT official policy | `third_party/act` | “ACT/ALOHA 原始实现结构” |
| OpenVLA deploy.py | `third_party/openvla/vla-scripts/deploy.py` | “经典 7B VLA server/client 推理接口” |
| OpenPI README/simple_client | `third_party/openpi` | “pi0/pi0.5 最新 VLA 路线” |
