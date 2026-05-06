# VLA 项目总执行计划

> 更新: 2026-05-05  
> 目标: 把本地仓库整理成“可学习、可复现、可录屏、可面试讲述”的机器人 VLA 工作台。

---

## 1. 当前结论

当前项目已经从“散落的 Cline 生成文件”进入可执行主线。最新策略已经调整为 **权重推理优先，训练只做 smoke**：

```text
经典机器人基础 -> 官方开源权重 -> policy load/schema 检查
    -> 仿真/可视化推理 -> 视频/PPT/面试稿
```

本机核心约束：

| 项 | 结论 |
|----|------|
| GPU | RTX 4070 Laptop 8GB |
| 主环境 | `conda run -n vla python ...` |
| 浏览器自动化环境 | `conda run -n browser-use ...` |
| 第三方仓库 | 放在 `third_party/`，不要混进主项目源码 |
| 大模型策略 | 8GB 显存优先 SmolVLA/轻量推理，OpenVLA/OpenPI 用隔离环境或远端 GPU |
| PPT 策略 | 优先使用官方 checkpoint 自带 demo/曲线和本地 policy load/schema 结果，再补真实 rollout |

执行原则已调整为：

```text
官方开源仓库优先，本地代码只做 glue/smoke test/可视化包装。
```

详见：

```text
docs/11_OFFICIAL_REPOS_FIRST_POLICY.md
docs/13_WEIGHTS_FIRST_INFERENCE_GUIDE.md
```

每次开工先运行：

```bash
cd /home/ubuntu2204/projects/vla
conda run -n vla python scripts/verify_all.py
conda run -n vla python scripts/vla_repro_manager.py inventory
conda run -n vla python scripts/model_weight_manager.py catalog --live
```

---

## 2. 里程碑

### M0: 工程地基已经可用

| 任务 | 状态 | 产物 |
|------|------|------|
| 全局轻量自检 | 已完成 | `scripts/verify_all.py`, 11 pass |
| FK/Jacobian | 已完成 | `scripts/simulate_kinematics.py` |
| IK 轨迹 | 已完成 | `outputs/ik_trajectory.png` |
| RRT/RRT* | 已完成 | `outputs/rrt_planning.png` |
| MuJoCo 基础 | 已完成 | `03_simulation/test_mujoco.py` |
| PushT | 已完成 | `03_simulation/test_pusht.py` |
| 控制器接口 | 已完成 | `04_control/pid_controller.py`, `04_control/impedance_controller.py` |

交付标准：

```bash
conda run -n vla python scripts/verify_all.py
MPLBACKEND=Agg conda run -n vla python scripts/simulate_ik.py
MPLBACKEND=Agg conda run -n vla python scripts/simulate_rrt.py
```

### M1: 可视化和视频素材库

| 任务 | 命令 | 产物 |
|------|------|------|
| UR5e 轨迹视频 | `conda run -n vla python 03_simulation/ur5e_interview_video_generator.py` | `assets/ur5e_figure8_tracking.mp4` |
| PushT 评估视频 | 已有资产，后续接入策略评估 | `assets/pusht_eval_050000/*.mp4` |
| IK/RRT 图表 | 已跑通 | `outputs/*.png` |
| 训练曲线占位 | `scripts/verify_all.py` | `outputs/verify_all/training_curves.png` |

交付标准：PPT 第一版必须至少包含 2 张图、2 个视频片段、1 张系统架构图。

### M2: IL/RL 算法复现

当前阶段不追求长时间本地训练。优先级改为：

```text
下载官方权重 -> 加载官方 policy -> 看真实 schema/参数量/官方 demo -> 再用本地训练 smoke 解释原理
```

| 优先级 | 算法 | 目标 |
|--------|------|------|
| P0 | ACT | 已下载官方 LeRobot 权重，先做 policy load 和 ALOHA demo |
| P0 | Diffusion Policy | 已下载官方 PushT 权重，先做 policy load 和 replay 视频 |
| P1 | BC | 用 robomimic/LeRobot 配置和本地 smoke 解释监督学习 baseline |
| P1 | PPO/SAC | 用 PushT 或低维环境做奖励曲线展示 |
| P2 | LeRobot 数据集 | 下载小型公开数据，学习 episode/action/observation 格式 |

当前已完成本地轻量复现：

```bash
conda run -n vla python scripts/reproduce_classic_models.py
```

产物：

```text
outputs/classic_models/loss_curves.png
outputs/classic_models/trajectory_comparison.png
outputs/classic_models/final_distance_bar.png
outputs/classic_models/classic_model_rollouts.mp4
outputs/classic_models/rollout_summary.json
```

交付标准：每个算法都要有“原理一句话、核心公式、代码入口、失败坑点、面试讲法”。

权重优先验收命令：

```bash
conda run -n vla python scripts/model_weight_manager.py load-policy --model act-aloha-cube --device cpu
conda run -n vla python scripts/model_weight_manager.py load-policy --model diffusion-pusht --device cpu
```

### M3: VLA 模型复现

| 路线 | 当前建议 | 原因 |
|------|----------|------|
| SmolVLA | 主路线 | 450M 级别，更适合本机和 LeRobot 工作流 |
| OpenVLA | 经典模型路线 | OpenVLA-7B 是面试中很有代表性的开源 VLA，但本机显存不适合直接全量推理 |
| OpenPI | 最新路线 | 包含 pi0、pi0-FAST、pi0.5，适合讲前沿，但需要独立 uv/Docker 环境 |
| tiny backend | 本地接口路线 | `06_vla/unified_vla_inference.py --backend tiny` 立刻跑通图像+语言到动作 JSON |

交付标准：

```bash
conda run -n vla python 06_vla/unified_vla_inference.py \
  --backend tiny \
  --image outputs/verify_all/trajectory.png \
  --instruction "push the block to the green target" \
  --output outputs/vla/tiny_action.json
```

后续真实模型按 `docs/07_VLA_MODEL_REPRODUCTION_GUIDE.md` 执行。

已完成权重级验收：

```bash
conda run -n vla python scripts/model_weight_manager.py load-policy --model smolvla-base --device cpu
conda run -n vla python scripts/model_weight_manager.py load-policy --model smolvla-libero --device cpu
```

对应输出在：

```text
outputs/model_weights/smolvla-base_policy_load.json
outputs/model_weights/smolvla-libero_policy_load.json
```

### M4: 浏览器和 Agent 工具

| 工具 | 当前状态 | 用途 |
|------|----------|------|
| GitHub CLI | 已认证 | clone、issue、repo 信息、后续 PR/commit |
| browser-use | 已安装在 `browser-use` env | 浏览器自动化、登录态复用、网页操作录屏辅助 |
| profile-use | 已安装 | 本地浏览器 profile/cookie 管理 |
| Agent Reach | 已安装到 `~/.agent-reach-venv` | 聚合读取 GitHub/web/RSS/视频等资料 |

安全规则：cookie/profile 只保存在 home 目录，不写进项目，不贴到聊天，不提交到 Git。

---

## 3. 每日执行节奏

### Day A: 机器人基础讲清楚

```bash
conda run -n vla python scripts/verify_all.py
MPLBACKEND=Agg conda run -n vla python scripts/simulate_kinematics.py
MPLBACKEND=Agg conda run -n vla python scripts/simulate_ik.py
MPLBACKEND=Agg conda run -n vla python scripts/simulate_rrt.py
```

学习输出：

```text
FK: DH 参数和齐次变换
IK: DLS 公式、奇异点、误差收敛
RRT*: sampling、nearest、steer、rewire、collision check
PID/阻抗: 误差反馈和力位耦合
```

### Day B: 仿真和视频

```bash
conda run -n vla python 03_simulation/test_mujoco.py
conda run -n vla python 03_simulation/test_pusht.py
conda run -n vla python 03_simulation/ur5e_interview_video_generator.py
```

学习输出：

```text
MuJoCo: MjModel/MjData/mj_step/worldbody
PushT: observation/action/reward/success
视频: 轨迹跟踪、环境 step、算法闭环
```

### Day C: VLA 模型接口

```bash
conda run -n vla python scripts/vla_repro_manager.py model-matrix
conda run -n vla python 06_vla/unified_vla_inference.py --backend tiny
```

学习输出：

```text
OpenVLA: VLM + action tokenizer/action head
SmolVLA: VLM + flow matching action expert
OpenPI: pi0/pi0-FAST/pi0.5, flow matching/autoregressive action tokenizer
```

### Day D: 面试材料整理

```bash
conda run -n vla python scripts/vla_repro_manager.py inventory
```

然后更新：

```text
07_interview/
docs/09_INTERVIEW_PPT_KNOWLEDGE_SYSTEM.md
PPT 截图和视频片段
```

---

## 4. 不做什么

现阶段不要把所有前沿仓库直接装进主 `vla` 环境。原因：

| 仓库 | 风险 |
|------|------|
| OpenVLA | 官方 pin `transformers==4.40.1`，与当前 LeRobot/SmolVLA 依赖不一致 |
| OpenPI | 官方推荐 uv/Docker，并且 PyTorch 路线需要 patch transformers |
| 大型权重 | OpenVLA 权重约 30GB，OpenPI 推理也需要超过 8GB 的余量 |

正确做法：

```text
主 vla env: 经典机器人、LeRobot、SmolVLA 轻量路线
openvla env: OpenVLA 7B 官方复现
openpi uv env / Docker: pi0/pi0.5 官方复现
browser-use env: 浏览器自动化
```

---

## 5. 自检清单

每完成一个阶段，回答这 5 个问题：

| 问题 | 标准 |
|------|------|
| 能不能一条命令复现？ | 有命令、有输出路径 |
| 能不能录屏？ | 有图、有视频、有稳定可重复脚本 |
| 能不能讲原理？ | 有公式、有模块数据流 |
| 能不能讲工程坑？ | 有环境冲突、显存、数据格式、调参经验 |
| 能不能放 PPT？ | 有 1 页架构、1 页结果、1 页对比、1 页下一步 |
