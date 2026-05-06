# 面试 PPT 与知识体系整理

> 更新: 2026-05-05  
> 目标: 把复现项目转化为“能讲、能展示、能答追问”的面试材料。

---

## 1. PPT 主线

建议标题：

```text
面向机器人操作的 VLA 复现与仿真学习工作台
```

一页话术：

```text
我不是直接调用一个大模型 API，而是先搭了机器人算法闭环：
运动学、仿真、规划、控制、数据集和可视化都能自检；
然后把策略层从 BC/ACT/Diffusion 逐步升级到 SmolVLA/OpenVLA/OpenPI。
这样既能解释传统机器人算法，也能讲清楚 VLA 的工程落地难点。
```

---

## 2. PPT 页结构

| 页 | 标题 | 内容 | 本地素材 |
|----|------|------|----------|
| 1 | 项目总览 | 机器人基础到 VLA 的端到端链路 | `docs/06_MASTER_EXECUTION_PLAN.md` |
| 2 | 工程架构 | 01 到 09 模块数据流 | `LEARNING_ROADMAP.md` |
| 3 | 运动学 | FK、Jacobian、IK DLS | `outputs/ik_trajectory.png` |
| 4 | 规划 | RRT vs RRT* | `outputs/rrt_planning.png` |
| 5 | 仿真 | MuJoCo/PushT/UR5e | `assets/ur5e_figure8_tracking.mp4` |
| 6 | 控制 | PID 与阻抗控制 | `04_control/*.py` |
| 7 | IL/RL | BC、ACT、Diffusion、MPC 对比 | `outputs/classic_models/trajectory_comparison.png` |
| 8 | VLA | SmolVLA、OpenVLA、OpenPI 对比 | `06_vla/vla_model_comparison.md` |
| 9 | 触觉/力融合 | 为什么视觉不够、TACTO、力控安全 | `docs/15_TACTILE_FORCE_VLA_PRIMER.md` |
| 10 | 世界模型 | 状态预测、未来轨迹、VLA+planning | `outputs/world_model/trajectory_prediction.png` |
| 11 | Sim2Real/数据采集 | 仿真对比、遥操作、LeRobot schema | `docs/17_SIM2REAL_AND_DATA_COLLECTION.md` |
| 12 | 工程坑点 | 显存、依赖、数据格式、动作归一化 | `outputs/project_dashboard.md` |
| 13 | 总结 | 我的贡献、下一步、岗位匹配 | `TASK_HANDOFF_BOARD.md` |

---

## 3. 视频素材清单

| 文件 | 用途 | 讲法 |
|------|------|------|
| `assets/ur5e_figure8_tracking.mp4` | 机械臂轨迹跟踪 | “我用 MuJoCo 做了 UR5e 数字孪生和末端轨迹跟踪演示” |
| `assets/pusht_eval_050000/eval_episode_0.mp4` | PushT 策略演示 | “PushT 是验证 IL/RL/VLA policy 的轻量操作任务” |
| `outputs/verify_all/tiny_rollout.mp4` | 自检可视化 | “每次改代码都用轻量视频检查可视化链路” |
| `outputs/classic_models/classic_model_rollouts.mp4` | BC/ACT/DP/MPC 对比 | “我把经典 imitation learning 和 MPC 放到同一任务下对比” |
| `outputs/model_weights/official_assets/diffusion_pusht_replay.mp4` | 官方 Diffusion Policy | “我优先加载官方权重，再用本地视频素材讲推理结果” |
| `outputs/model_weights/official_assets/act_aloha_demo.gif` | 官方 ACT | “ACT 的 action chunk 思想是 VLA action head 的重要前置知识” |
| `outputs/pybullet/pybullet_quickstart.mp4` | PyBullet 仿真补充 | “项目不只绑定 MuJoCo，PyBullet 可用于轻量仿真和 TACTO 触觉入口” |
| `outputs/world_model/world_model_prediction.mp4` | 世界模型 | “世界模型根据动作预测未来轨迹，后续可服务于 VLA 动作筛选” |

重新生成：

```bash
conda run --no-capture-output -n vla python scripts/verify_all.py
conda run --no-capture-output -n vla python 03_simulation/ur5e_interview_video_generator.py
conda run --no-capture-output -n vla python 03_simulation/pybullet_quickstart.py
conda run --no-capture-output -n vla python scripts/world_model_smoke.py --epochs 12 --sequences 512 --steps 40
conda run --no-capture-output -n vla python scripts/make_project_dashboard.py
```

---

## 4. 必背知识点

### 4.1 传统机器人

| 知识点 | 面试回答骨架 |
|--------|--------------|
| DH 参数 | 用 4 个参数描述相邻连杆坐标系，连乘得到末端位姿 |
| Jacobian | 把关节速度映射到末端速度，也用于 IK 和奇异性分析 |
| DLS IK | `dq = J^T (J J^T + lambda^2 I)^-1 e`，阻尼项提升奇异点稳定性 |
| RRT* | 在 RRT 基础上通过选择更优父节点和 rewiring 实现渐进最优 |
| PID | P 看当前误差，I 消除稳态误差，D 抑制变化趋势 |
| 阻抗控制 | 把末端交互建模成虚拟弹簧阻尼，适合接触任务 |

### 4.2 IL/RL

| 算法 | 一句话 |
|------|--------|
| BC | 把示教数据当监督学习，问题是 covariate shift |
| ACT | 一次预测动作块，用 CVAE/Transformer 缓解逐步误差积累 |
| Diffusion Policy | 把动作序列当生成目标，通过去噪采样表达多模态动作 |
| PPO | 用 clip objective 限制策略更新幅度 |
| SAC | 最大熵强化学习，鼓励探索并提升鲁棒性 |

### 4.3 VLA

| 模型 | 面试抓手 |
|------|----------|
| OpenVLA | 经典开源 7B VLA，把 VLM 能力接到机器人动作空间 |
| SmolVLA | 轻量 450M VLA，强调消费级硬件和 LeRobot 数据生态 |
| OpenPI pi0 | flow matching VLA，动作生成更偏连续轨迹建模 |
| pi0-FAST | 用 FAST action tokenizer 做自回归动作生成 |
| pi0.5 | 更新的 open-world generalization 路线 |

### 4.4 高级扩展

| 模块 | 面试抓手 |
|------|----------|
| 触觉/力融合 | 视觉负责识别，触觉/力负责接触状态和安全闭环 |
| 世界模型 | 用学习到的动力学预测未来，辅助 MPC/RL/VLA 动作筛选 |
| Sim2Real | 用标定、随机化、真实小数据微调和延迟补偿缩小仿真到真实的差距 |

---

## 5. 三分钟项目讲稿

```text
我的项目目标是复现机器人操作中的 VLA 算法，但我没有一开始就堆大模型，
而是先把机器人系统拆成可验证模块：运动学、MuJoCo 仿真、RRT* 规划、
PID/阻抗控制、数据集、IL/RL 和可视化。

目前本地已经能一键自检 11 个模块，IK、RRT、PushT 和 UR5e 视频都有稳定产物。
在策略层，我先用 BC/ACT/Diffusion 作为传统模仿学习基线，
再接入 SmolVLA、OpenVLA 和 OpenPI 三条 VLA 路线。

工程上我重点处理了环境隔离和显存约束：
主环境跑 LeRobot/SmolVLA 和经典算法；
OpenVLA 因为依赖 transformers 4.40.1 和 7B 显存要求，单独建环境或远端推理；
OpenPI 用官方 uv/Docker，避免 patch transformers 影响主环境。

这个项目的价值是我能从底层控制讲到大模型策略，
也能解释数据格式、动作归一化、异步推理、部署显存和 sim-to-real 这些真实工程问题。
```

---

## 6. 高频追问

| 问题 | 简答 |
|------|------|
| 你为什么先做传统算法？ | VLA 输出仍然要落到动作空间，运动学/控制/仿真是检查动作是否合理的地基 |
| OpenVLA 为什么本机不直接跑？ | 7B 权重和官方依赖对显存/版本要求高，8GB 本机更适合 SmolVLA 或远端 OpenVLA |
| SmolVLA 的优势是什么？ | 小模型、LeRobot 生态、容易微调、适合低成本机械臂 |
| 数据最关键的坑是什么？ | 相机视角、状态/action 维度、动作归一化和任务语言描述必须和训练配置一致 |
| 如何证明不是只会调包？ | 我能展示 FK/IK/RRT/PID 的代码和产物，再说明如何替换策略层为 VLA |

---

## 7. 每次复现后补充记录

复现一个模型或算法后，在本文件追加：

```text
日期:
模型/算法:
运行命令:
输入:
输出:
截图/视频:
遇到的问题:
解决方案:
面试讲法:
```
