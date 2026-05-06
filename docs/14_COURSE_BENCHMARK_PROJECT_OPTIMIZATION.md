# 课程页面对标后的 VLA 项目优化方案

> 更新: 2026-05-05  
> 参考页面: https://www.zdjszx.com/p/t_pc/goods_pc_detail/goods_detail/course_30qj2axaOzEkfSQgQvR9lX5OSXD  
> 原则: 只学习公开页面暴露出的课程结构和教学方法，不复制对方课程正文、图片或付费内容作为原创材料。

---

## 1. 已抓取的本地参考文件

```text
resources/course_reference/zdjszx_embodied_course/
├── course_reference_summary.md
├── course_data_compact.json
├── image_manifest.json
├── public_page_text.txt
├── source_url.txt
└── images/
```

其中 `images/image_04.png` 和 `images/image_05.png` 是页面公开展示的课程大纲图，已用于提炼结构。二维码/咨询类图片已跳过。

---

## 2. 对方课程结构的可借鉴点

公开页面呈现出的课程不是单纯讲 VLA，而是采用“具身大脑 + 小脑”的全栈叙事：

```text
产业背景 -> 技术演进 -> 操作任务 -> 仿真系统 -> Diffusion Policy
    -> VLA -> 触觉/力融合 -> VLA + RL -> 世界模型 -> 大作业
```

这个结构对我们有价值，因为它更接近面试官希望听到的项目闭环：

```text
任务是什么 -> 为什么难 -> 用什么仿真/数据 -> 用什么策略模型
    -> 如何推理/评估 -> 如何可视化 -> 如何扩展到真实机器人
```

---

## 3. 课程模块抽象

### 3.1 具身基础

页面大纲强调先讲“任务定义、评估指标、主流任务类型、技术演进和数据集”。这对应我们当前项目的第一层地基。

当前已有：

```text
FK / IK / Jacobian
RRT / RRT*
PID / 阻抗控制
MuJoCo / PushT
LeRobot 权重和数据接口
```

需要补强：

```text
6-DoF 抓取检测
灵巧操作任务分类
移动操作任务分类
主流机器人数据集表格
任务指标表格：success rate、trajectory error、latency、generalization、sim2real gap
```

### 3.2 仿真体系

页面把 MuJoCo、Isaac Gym、PyBullet、Sim2Real 放在一组，并强调代码实战和可视化。

当前已有：

```text
MuJoCo 3.8
PushT
robosuite
LIBERO
ManiSkill 仓库就绪但主环境未装 sapien
```

需要补强：

```text
PyBullet 快速 demo
Isaac Gym / Isaac Lab 路线说明
Sim2Real 知识卡：domain randomization、system identification、policy distillation、latency compensation
仿真软件对比表：MuJoCo / Isaac Lab / PyBullet / robosuite / LIBERO / ManiSkill
```

### 3.3 Diffusion Policy 系列

页面把 DP 当成 VLA 前的重要策略模型，包含 BC 对比、3D DP、ScaleDP、DP3 代码实战。

当前已有：

```text
本地轻量 Diffusion Policy 训练 smoke
LeRobot diffusion_pusht 官方权重已下载并 load policy
official_assets 中有官方 replay 和 training curves
third_party/diffusion_policy 官方仓库已下载
```

需要补强：

```text
3D Diffusion Policy / DP3 论文和官方仓库调研
点云 observation pipeline
DP vs ACT vs BC 的统一 benchmark 表
PushT replay 视频讲解稿
```

### 3.4 VLA 系列

页面覆盖 OpenVLA、pi0、SmolVLA，并强调“研究动机、主体结构、性能对比、代码实战”。

当前已有：

```text
OpenVLA 仓库
OpenPI 仓库
LeRobot SmolVLA base/libero 权重
SmolVLA policy schema load
Tiny VLA 统一接口
```

需要补强：

```text
OpenVLA / pi0 / SmolVLA 三列结构对比图
动作表示对比：离散 action token、连续 action chunk、flow matching
VLA 推理视频录制流程
LIBERO + SmolVLA rollout 路线
```

### 3.5 触觉/力融合 VLA

这是当前项目最明显的缺口。页面把触觉/力融合单独作为一个大模块：传感器、数据融合、VTLA/TLA/Tactile-VLA/ForceVLA、TACTO 仿真。

当前已有：

```text
阻抗控制
力位控制概念入口
```

需要新增：

```text
docs/15_TACTILE_FORCE_VLA_PRIMER.md
TACTO / tactile simulation 调研
GelSight / DIGIT / force-torque sensor 数据格式说明
触觉 + RGB + language + action 的统一 schema 草案
ForceVLA 面试知识卡：为什么视觉不够，触觉如何补全接触状态
```

### 3.6 VLA + 强化学习

页面把 VLA 后训练和 RL 单独成章，关注反馈微调和奖励设计。

当前已有：

```text
PPO / SAC 网络接口 smoke
MPC-CEM baseline
```

需要补强：

```text
VLA-RL 后训练知识卡
RL reward design for manipulation
离线 RL / preference / human feedback 与 VLA 的关系
用 PushT 做一个奖励曲线 smoke
```

### 3.7 世界模型

页面把具身世界模型放在后段，强调从预测到策略学习和物理执行。

当前项目缺口：

```text
没有世界模型模块
没有视频/状态预测 demo
没有 CoT-VLA / 3D-VLA / WorldVLA 对比卡
```

建议新增：

```text
06_vla/world_model_stub.py
docs/16_ROBOT_WORLD_MODEL_PRIMER.md
outputs/world_model/trajectory_prediction_demo.mp4
```

先做小目标：用二维轨迹或 PushT 状态预测未来 10 步，讲清楚“预测未来状态如何辅助策略/规划”。

---

## 4. 对当前项目的重规划

### P0: 立即调整，不增加重依赖

| 任务 | 文件/产物 |
|------|-----------|
| 把学习路线改成“具身大脑 + 小脑”叙事 | `LEARNING_ROADMAP.md` |
| 把权重推理作为展示主线 | `docs/13_WEIGHTS_FIRST_INFERENCE_GUIDE.md` |
| 补一个仿真软件对比表 | `docs/01_SIMULATION_PRIMER.md` |
| 用 ACT/DP/SmolVLA 的 schema 生成 PPT 表格 | `outputs/model_weights/*policy_load.json` |
| 用官方素材先做第一版录屏材料 | `outputs/model_weights/official_assets/` |

### P1: 1-3 天内补齐课程缺口

| 任务 | 目标 |
|------|------|
| PyBullet demo | 快速补齐 “MuJoCo / Isaac / PyBullet” 对比 |
| 3D DP/DP3 调研 | 明确点云策略路线 |
| TACTO / tactile primer | 补触觉/力融合模块 |
| VLA-RL primer | 补后训练和反馈微调模块 |
| 世界模型 smoke | 生成一个状态预测小视频 |

### P2: 面试展示增强

| 任务 | 目标 |
|------|------|
| OpenVLA 独立环境 | 经典 7B VLA server/client |
| OpenPI uv 环境 | pi0/pi0.5 前沿路线 |
| LIBERO + SmolVLA rollout | 真实 VLA 仿真视频 |
| SpaceMouse / teleop 数据采集 | 对齐大作业里的遥操作数据流程 |
| 触觉/力融合创新点 | 作为简历亮点和追问答案 |

---

## 5. 新的面试项目讲法

可以把项目讲成三层：

```text
第一层：小脑执行
运动学、规划、控制、仿真环境、轨迹可视化。

第二层：策略学习
BC / ACT / Diffusion Policy / MPC，对比动作表示和误差累积。

第三层：具身大脑
SmolVLA / OpenVLA / OpenPI，把视觉和语言指令映射到动作 chunk，并讨论触觉、RL 后训练、世界模型扩展。
```

这比单独说“我复现了 VLA”更完整，也更像机器人算法岗的系统项目。

---

## 6. 已补进项目的具体文件

2026-05-05 已落地：

```text
docs/15_TACTILE_FORCE_VLA_PRIMER.md
docs/16_ROBOT_WORLD_MODEL_PRIMER.md
docs/17_SIM2REAL_AND_DATA_COLLECTION.md
scripts/world_model_smoke.py
scripts/make_project_dashboard.py
03_simulation/pybullet_quickstart.py
06_vla/vla_model_comparison.md
09_visualization/ppt_asset_index.md
```

建议后续扩展：

```text
05_rl_il/vla_rl_smoke.py
TACTO 独立环境验证和 tactile image 录制
LIBERO + SmolVLA rollout 视频
OpenPI pi0.5 隔离环境推理
DP3 点云 observation pipeline
```

本轮升级后的验证命令：

```bash
cd /home/ubuntu2204/projects/vla
conda run --no-capture-output -n vla python 03_simulation/pybullet_quickstart.py
conda run --no-capture-output -n vla python scripts/world_model_smoke.py --epochs 12 --sequences 512 --steps 40
conda run --no-capture-output -n vla python scripts/make_project_dashboard.py
```

---

## 7. 一句话结论

对方公开页面最值得学习的不是某个单点算法，而是“全栈课程编排方式”：从任务和仿真起步，经 DP/VLA 到触觉、RL、世界模型，最后用大作业闭环。我们的项目已经有较好的运动学、仿真、ACT/DP/SmolVLA 权重基础；本轮已补齐触觉/力融合、世界模型、Sim2Real/数据采集、PyBullet 可视化、VLA 模型对比和 dashboard。下一步重点是录制素材、交互式运行、以及把讲稿整理成可背诵版本。
