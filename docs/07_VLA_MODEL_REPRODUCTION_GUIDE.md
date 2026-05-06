# VLA 模型复现指南

> 更新: 2026-05-05  
> 范围: OpenVLA、SmolVLA、OpenPI、Octo/RT 系列对照，以及本地推理落地顺序。

---

## 1. 模型路线总表

| 模型 | 定位 | 本机优先级 | 本地状态 | 推荐动作 |
|------|------|------------|----------|----------|
| OpenVLA-7B | 经典开源 VLA，对标 RT-2-X，面试价值高 | P1 | `third_party/openvla` 已下载，权重清单已验证约 14GB | 独立 env 或远端 GPU 跑官方推理/LoRA |
| SmolVLA-450M | 轻量开源 VLA，适合消费级硬件和 LeRobot | P0 | base/libero 权重已下载，policy load 已通过 | 作为本机真实 VLA 主路线 |
| OpenPI pi0/pi0-FAST/pi0.5 | 最新前沿路线，覆盖 flow matching 和 FAST action tokenizer | P1 | `third_party/openpi` 已下载 | 独立 uv/Docker 环境，先读代码和跑 simple_client |
| Octo | 老牌通用机器人策略模型 | P2 | 仅接口占位 | 用于论文对比，不作为当前主复现 |
| Tiny VLA backend | 本地教育/接口验证 | P0 | 已实现 | 立刻跑通图像+语言到 7-DoF 动作 JSON |

---

## 2. 本地已可运行的统一推理接口

先用 tiny backend 验证完整输入输出链路：

```bash
cd /home/ubuntu2204/projects/vla
conda run -n vla python 06_vla/unified_vla_inference.py \
  --backend tiny \
  --image outputs/verify_all/trajectory.png \
  --instruction "push the block to the green target" \
  --output outputs/vla/tiny_action.json
```

输出是统一动作格式：

```text
[delta_x, delta_y, delta_z, delta_roll, delta_pitch, delta_yaw, gripper_close]
```

这个 backend 不是论文模型，它的价值是先固定工程接口：

```text
image + instruction -> preprocessing -> action vector -> JSON/log/video/PPT
```

后面替换 SmolVLA/OpenVLA 时，不再改上层可视化和录屏逻辑。

权重优先的完整操作手册看：

```text
docs/13_WEIGHTS_FIRST_INFERENCE_GUIDE.md
```

---

## 3. SmolVLA 主路线

SmolVLA 是当前本机最现实的 VLA 复现路线。原因：

| 点 | 说明 |
|----|------|
| 模型大小 | 约 450M，显存压力远小于 7B 级 VLA |
| 框架 | 已集成在 LeRobot |
| 数据 | 推荐 LeRobot 数据集格式 |
| 面试价值 | 可以讲“轻量 VLA 如何落地到消费级硬件和低成本机械臂” |

### 3.1 环境和权重检查

```bash
conda run -n vla python scripts/model_weight_manager.py catalog --live
conda run -n vla python scripts/model_weight_manager.py inspect --model smolvla-base
```

### 3.2 已下载权重和加载策略

当前已下载：

```text
checkpoints/hf/lerobot__smolvla_base
checkpoints/hf/lerobot__smolvla_libero
```

加载验证：

```bash
conda run -n vla python scripts/model_weight_manager.py load-policy --model smolvla-base --device cpu
conda run -n vla python scripts/model_weight_manager.py load-policy --model smolvla-libero --device cpu
```

主环境曾补装 `num2words`，因为 SmolVLA 底层 SmolVLM processor 需要它。LeRobot 0.4.4 的类导入路径是 `lerobot.policies.smolvla.modeling_smolvla.SmolVLAPolicy`，统一入口已经兼容这个路径。

### 3.3 推理方式

SmolVLA 真实推理必须提供和训练 checkpoint 匹配的 observation：

```text
observation.images.*
observation.state
observation.language tokens
```

建议顺序：

1. 先跑 `06_vla/unified_vla_inference.py --backend tiny` 固定动作接口。
2. 用 LeRobot 官方 `lerobot-rollout` 或 async policy server 跑真实策略。
3. 选择一个 SO100/SO101 或 PushT/仿真数据集做微调。
4. 再把 rollout checkpoint 接回统一输出和可视化脚本。

### 3.4 训练只作为 smoke 或后置微调

当前不把长训练作为主线。只有在你已经完成素材录制和 schema 学习后，再做 100 到 1000 step 的 smoke fine-tune。8GB 显存从小 batch 开始；面试中要主动说明：真实机器人任务更依赖数据质量，官方通常建议先采集几十条以上覆盖充分的 episodes。

---

## 4. OpenVLA 经典路线

OpenVLA 的价值在于它是经典开源 7B VLA：

```text
视觉编码器 SigLIP + DINOv2 -> LLM/VLM -> action tokenizer/action prediction
```

本地状态：

```bash
cd /home/ubuntu2204/projects/vla/third_party/openvla
git rev-parse --short HEAD
cat requirements-min.txt
cd /home/ubuntu2204/projects/vla
conda run -n vla python scripts/model_weight_manager.py inspect --model openvla-7b
```

官方依赖关键约束：

```text
transformers==4.40.1
tokenizers==0.19.1
timm==0.9.10
flash-attn==2.5.5
```

当前主 `vla` 环境使用更新的 `transformers/tokenizers` 来兼容 LeRobot/SmolVLA，所以 OpenVLA 不建议装进主环境。

### 4.1 推荐新环境

```bash
conda create -n openvla python=3.10 -y
conda run -n openvla pip install -e third_party/openvla
conda run -n openvla pip install -r third_party/openvla/requirements-min.txt
```

Flash Attention 如果编译失败，先跳过训练，只做 CPU/远端 GPU 的代码阅读和 server/client 接口验证。

### 4.2 官方推理 server

```bash
cd third_party/openvla
conda run -n openvla python vla-scripts/deploy.py \
  --openvla_path openvla/openvla-7b \
  --host 0.0.0.0 \
  --port 8000
```

客户端输入格式：

```python
{
    "image": np.ndarray, 
    "instruction": "pick up the red block",
    "unnorm_key": "bridge_orig"
}
```

输出：

```text
action: np.ndarray
```

### 4.3 面试讲法

```text
OpenVLA 的关键不是“会调用模型”，而是把通用 VLM 的语义理解能力接到机器人动作空间。
工程难点有三个：动作空间归一化/反归一化、不同 robot embodiment 的数据对齐、以及 7B 模型部署显存。
```

---

## 5. OpenPI 最新路线

OpenPI 当前包含：

| 模型 | 核心 |
|------|------|
| pi0 | flow-based VLA |
| pi0-FAST | autoregressive VLA + FAST action tokenizer |
| pi0.5 | pi0 升级版，更强调开放世界泛化 |

本地状态：

```bash
cd /home/ubuntu2204/projects/vla/third_party/openpi
git rev-parse --short HEAD
sed -n '1,180p' README.md
```

官方推荐 uv/Docker：

```bash
cd third_party/openpi
GIT_LFS_SKIP_SMUDGE=1 uv sync
GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
```

不要在主 `vla` 环境里 patch transformers。OpenPI PyTorch 路线会覆盖 transformers 包内文件，必须独立 uv 环境或 Docker。

### 5.1 推理模板

```python
from openpi.training import config as _config
from openpi.policies import policy_config
from openpi.shared import download

config = _config.get_config("pi05_droid")
checkpoint_dir = download.maybe_download("gs://openpi-assets/checkpoints/pi05_droid")
policy = policy_config.create_trained_policy(config, checkpoint_dir)
action_chunk = policy.infer(example)["actions"]
```

本机 8GB 显存边界很紧，OpenPI 更适合：

```text
读源码 + 跑 simple_client 小样例 + 远端/云 GPU 做真实推理
```

---

## 6. 权重和数据目录

建议统一放置：

```text
checkpoints/hf/          Hugging Face 缓存
checkpoints/smolvla/     SmolVLA 微调结果
checkpoints/openvla/     OpenVLA 权重或转换后模型
checkpoints/openpi/      OpenPI checkpoint 缓存
datasets/                本地 LeRobot/OXE 数据
outputs/vla/             推理 JSON、截图、视频
```

大文件不要提交 Git。

---

## 7. 复现顺序

1. `tiny` backend 跑通统一接口。
2. SmolVLA 加载 pretrained config，确认 observation/action schema。
3. 下载一个小 LeRobot 数据集，跑 100 到 1000 step smoke training。
4. 录一段 inference/rollout 视频，生成 PPT 第一版。
5. OpenVLA 独立环境跑官方 server/client，至少完成一次 dry-run 或远端推理。
6. OpenPI 独立 uv/Docker 跑 simple_client，并整理 pi0/pi0.5 面试对比。

---

## 8. 面试对比表

| 问题 | 回答抓手 |
|------|----------|
| OpenVLA 和 ACT/Diffusion Policy 区别 | ACT/DP 通常是任务/平台内策略，OpenVLA 通过大规模跨机器人数据和语言视觉模型获得更强泛化 |
| SmolVLA 为什么适合你这个项目 | 本机能推进真实复现，且和 LeRobot 数据采集/训练链路自然结合 |
| pi0/FAST/pi0.5 有什么新 | flow matching、动作 token 化、自回归动作生成、开放世界泛化 |
| VLA 最大工程坑 | 数据格式、动作归一化、相机/状态对齐、实时性、显存、sim-to-real |
| 面试 Demo 怎么讲 | “我先搭了可验证机器人闭环，再把策略层从 BC/ACT/DP 升级到 VLA” |
