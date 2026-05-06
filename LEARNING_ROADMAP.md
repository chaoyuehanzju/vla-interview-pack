# 🗺️ VLA 仿真学习总路线图

> **你的位置**: 环境已就绪 (RTX 4070 8GB, MuJoCo 3.8, PyTorch 2.10, LeRobot 0.4.4)
> **目标**: 3 周内完成仿真全栈打通 → 生成面试展示材料 → 达到 VLA 算法岗面试水准

---

## ✅ 2026-05-05 Codex 重规划后的执行入口

当前项目已从“散落模块”整理为一条主线，并在 2026-05-05 再次调整为 **开源权重推理优先**：

```text
经典机器人基础 -> 官方权重下载 -> 本地 policy load -> 仿真/可视化推理 -> 视频/PPT/面试
```

训练的定位已经降级为 smoke test：只用来理解 BC/ACT/Diffusion/MPC 的输入输出和训练曲线。真正用于展示和复现的主线是下载开源 checkpoint、加载官方 policy、做本地或隔离环境推理。

每次开工先执行：

```bash
cd /home/ubuntu2204/projects/vla
conda run -n vla python scripts/verify_all.py
```

当前验证状态：

| 模块 | 状态 | 产物/备注 |
|------|------|-----------|
| 全局验证 | ✅ 11 pass | `scripts/verify_all.py` |
| MuJoCo 基础 | ✅ 通过 | `03_simulation/test_mujoco.py` |
| PushT | ✅ 通过 | `03_simulation/test_pusht.py` |
| FK/Jacobian | ✅ 通过 | `scripts/simulate_kinematics.py` |
| IK | ✅ 通过 | `outputs/ik_trajectory.png` |
| RRT/RRT* | ✅ 通过 | `outputs/rrt_planning.png` |
| PID/阻抗 | ✅ 通过 | 支持 `kp/ki/kd`、`K/D compute()` 教学接口 |
| 可视化 | ✅ 通过 | `outputs/verify_all/*.png/mp4` |
| 感知/VLA | ✅ 接口通过 | 权重已下载，SmolVLA load 通过 |
| 完整 Diffusion PushT rollout | ✅ 成功 | `outputs/full_rollouts/diffusion_pusht_migrated_cuda/videos/pusht_0/eval_episode_0.mp4` |
| 完整 ACT ALOHA rollout | ✅ 成功 | `outputs/full_rollouts/act_aloha_transfer_cube_cuda_seed1001/videos/aloha_0/eval_episode_0.mp4` |
| 完整 SmolVLA LIBERO rollout | ✅ 成功 | `outputs/full_rollouts/smolvla_libero_spatial_task0_cuda/videos/libero_spatial_0/eval_episode_0.mp4` |
| 录屏慢放素材 | ✅ 已生成 | ALOHA `*_slow2x.mp4`，SmolVLA `*_slow8x.mp4` |
| ROS2/RViz2 软件栈 | ✅ 已验证 | `ros2_ws/src/vla_ros2_demo`，`outputs/ros2_stack/ros2_stack_status.md` |
| Gazebo Classic | ✅ server 已验证 | `ros2_ws/src/vla_ros2_demo/worlds/vla_algorithm_lab.world` |
| Gazebo 机器人运动闭环 | ✅ 已验证 | `scripts/ros2_gazebo_demo_runner.py --mode all`，TB3 odom 位移约 0.78m |
| MoveIt2/OMPL UR5 规划 | ✅ 已验证 | `scripts/moveit2_ur5_demo_runner.py`，RRTConnect 成功规划 18 点轨迹 |
| Nav2/ros2_control 包 | ✅ 已安装 | 下一步接 Nav2 goal 和 UR5 ros2_control controller |

详细操作手册请从这里开始：

```text
docs/05_REPRODUCTION_AND_VISUALIZATION_PLAYBOOK.md
docs/06_MASTER_EXECUTION_PLAN.md
docs/07_VLA_MODEL_REPRODUCTION_GUIDE.md
docs/08_BROWSER_USE_AGENT_REACH_GUIDE.md
docs/09_INTERVIEW_PPT_KNOWLEDGE_SYSTEM.md
docs/10_CLASSIC_MODEL_REPRODUCTION_TUTORIAL.md
docs/11_OFFICIAL_REPOS_FIRST_POLICY.md
docs/12_OFFICIAL_CODE_REPRODUCTION_RUNBOOK.md
docs/13_WEIGHTS_FIRST_INFERENCE_GUIDE.md
docs/14_COURSE_BENCHMARK_PROJECT_OPTIMIZATION.md
docs/15_TACTILE_FORCE_VLA_PRIMER.md
docs/16_ROBOT_WORLD_MODEL_PRIMER.md
docs/17_SIM2REAL_AND_DATA_COLLECTION.md
docs/18_FULL_ROLLOUT_REPRODUCTION_GUIDE.md
docs/19_SIMULATION_SOFTWARE_ROS2_ISAAC_RUNBOOK.md
06_vla/vla_model_comparison.md
09_visualization/ppt_asset_index.md
```

后续复现原则：

```text
优先下载和运行官方开源仓库；本项目自写代码只做胶水、统一入口、自检和可视化。
```

三周路线重新压缩成三个目标：

| 周 | 目标 | 必做产物 |
|----|------|----------|
| 第 1 周 | 经典机器人基础和 MuJoCo | FK/IK/RRT/PID 图表 + UR5e 视频 |
| 第 2 周 | IL/RL 算法复现 | BC/ACT/Diffusion/PPO/SAC 至少跑通 mock/小数据，生成 loss/reward 曲线 |
| 第 3 周 | VLA + 面试包装 | SmolVLA/LIBERO 完整视频、OpenVLA 接口说明、PPT 和 3 分钟讲稿 |
| 第 4 周 | ROS2/Gazebo/Isaac 软件栈 | RViz2/TF、Gazebo、MoveIt2、IsaacLab 实验视频 |

新增可执行入口：

```bash
conda run -n vla python scripts/vla_repro_manager.py inventory
conda run -n vla python 06_vla/unified_vla_inference.py --backend tiny
conda run -n vla python scripts/model_weight_manager.py catalog --live
conda run -n vla python 03_simulation/pybullet_quickstart.py
conda run -n vla python scripts/world_model_smoke.py --epochs 12 --sequences 512 --steps 40
conda run -n vla python scripts/make_project_dashboard.py
python3 scripts/ros2_stack_doctor.py
python3 scripts/ros2_gazebo_demo_runner.py --mode all
python3 scripts/moveit2_ur5_demo_runner.py
```

权重优先入口：

```bash
conda run -n vla python scripts/model_weight_manager.py load-policy --model diffusion-pusht --device cpu
conda run -n vla python scripts/model_weight_manager.py load-policy --model smolvla-libero --device cpu
conda run -n vla python scripts/model_weight_manager.py visualize-demo
```

当前 VLA 策略：

| 路线 | 用途 | 状态 |
|------|------|------|
| Tiny backend | 本地图像+语言到动作 JSON 接口验证 | ✅ 已跑通，输出 `outputs/vla/tiny_action.json` |
| SmolVLA | 本机真实 VLA 主路线 | ✅ LIBERO 完整机器人 rollout 成功 |
| OpenVLA | 经典 7B VLA 复现 | 🟡 仓库已下载，建议独立 env/远端 GPU |
| OpenPI | pi0/pi0.5 前沿路线 | 🟡 仓库已下载，建议 uv/Docker 隔离 |
| VLA 模型对比 | SmolVLA/OpenVLA/OpenPI/ACT/DP 横向讲解 | ✅ `06_vla/vla_model_comparison.md` |

当前经典模型复现：

| 模型 | 状态 | 产物 |
|------|------|------|
| BC | ✅ 已完成本地轻量训练和 rollout | `outputs/classic_models/loss_curves.png` |
| ACT | ✅ 已完成 action chunk 训练和 rollout | `outputs/classic_models/trajectory_comparison.png` |
| Diffusion Policy | ✅ 已完成条件去噪训练和 rollout | `outputs/classic_models/classic_model_rollouts.mp4` |
| MPC-CEM | ✅ 已完成模型预测控制 baseline | `04_control/mpc_controller.py` |
| PPO/SAC | 🟡 网络接口通过，长训练待做 | `scripts/verify_all.py` |

当前已下载的官方权重、完整 rollout 与素材：

| 权重/素材 | 状态 | 目录 |
|-----------|------|------|
| `lerobot/smolvla_base` | ✅ 已下载，已 load policy | `checkpoints/hf/lerobot__smolvla_base` |
| `lerobot/smolvla_libero` | ✅ 已下载，已 load policy | `checkpoints/hf/lerobot__smolvla_libero` |
| `lerobot/act_aloha_sim_transfer_cube_human` | ✅ 已下载，已 load policy | `checkpoints/hf/lerobot__act_aloha_sim_transfer_cube_human` |
| `lerobot/diffusion_pusht` | ✅ 已下载，已 load policy | `checkpoints/hf/lerobot__diffusion_pusht` |
| 官方 demo/曲线素材 | ✅ 已整理 | `outputs/model_weights/official_assets/` |
| Diffusion PushT 完整 rollout | ✅ 官方权重 + LeRobot eval 成功 | `outputs/full_rollouts/diffusion_pusht_migrated_cuda/` |
| ACT ALOHA 完整 rollout | ✅ 官方权重 + 双臂 MuJoCo 任务成功 | `outputs/full_rollouts/act_aloha_transfer_cube_cuda_seed1001/` |
| SmolVLA LIBERO 完整 rollout | ✅ 官方权重 + LIBERO 语言任务成功 | `outputs/full_rollouts/smolvla_libero_spatial_task0_cuda/` |
| ROS2/RViz2 UR5 TF 演示 | ✅ 已构建并实测话题 | `ros2_ws/src/vla_ros2_demo/` |
| Gazebo Classic 实验 world | ✅ server 已启动验证 | `ros2_ws/src/vla_ros2_demo/worlds/vla_algorithm_lab.world` |
| TurtleBot3 Gazebo 运动闭环 | ✅ factory spawn + `/cmd_vel -> /odom` 已通过 | `outputs/ros2_stack/ros2_gazebo_demo_results.md` |
| UR5 MoveIt2/OMPL 规划 | ✅ move_group + RRTConnect 已通过 | `outputs/moveit2/ur5_moveit_plan_result.md` |
| PyBullet quickstart | ✅ 新增脚本，待本地生成视频 | `03_simulation/pybullet_quickstart.py` |
| 世界模型 smoke | ✅ 新增脚本，待本地生成图/视频 | `scripts/world_model_smoke.py` |
| 项目 dashboard | ✅ 新增自动索引脚本 | `scripts/make_project_dashboard.py` |

课程页面对标后的新方向：

```text
具身大脑 + 小脑叙事
仿真体系对比
Diffusion Policy / 3D DP
VLA / SmolVLA / OpenVLA / pi0
触觉/力融合 VLA
VLA + RL 后训练
具身世界模型
大作业式项目交付
```

本地参考资料：

```text
resources/course_reference/zdjszx_embodied_course/
docs/14_COURSE_BENCHMARK_PROJECT_OPTIMIZATION.md
docs/15_TACTILE_FORCE_VLA_PRIMER.md
docs/16_ROBOT_WORLD_MODEL_PRIMER.md
docs/17_SIM2REAL_AND_DATA_COLLECTION.md
docs/18_FULL_ROLLOUT_REPRODUCTION_GUIDE.md
docs/19_SIMULATION_SOFTWARE_ROS2_ISAAC_RUNBOOK.md
outputs/project_dashboard.md
```

---

## 📊 项目模块全景图

```
┌─────────────────────────────────────────────────────────────┐
│                    VLA 全栈仿真学习体系                        │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  01_kinematics   02_perception   08_datasets                 │
│  正逆运动学        视觉感知         数据集管理                 │
│      │               │               │                      │
│      ▼               ▼               ▼                      │
│  03_simulation ── 03_planning ── 04_control                 │
│  仿真环境          运动规划         控制算法                   │
│      │                                                      │
│      ▼                                                      │
│  04_data_collection ── 05_rl_il ── 06_vla                   │
│  示教数据采集          RL/IL训练    VLA推理                   │
│      │                    │            │                     │
│      └────────────────────┴────────────┘                     │
│                         │                                    │
│                         ▼                                    │
│              09_visualization ── 07_interview                │
│              可视化与录像        面试准备                      │
└─────────────────────────────────────────────────────────────┘
```

---

## 🎯 三周学习路径

### 第零周：MuJoCo 官方教程全复现（前置必修）✅

| 天数 | 模块 | 内容 | 产出 |
|------|------|------|------|
| Day 0 | `04_mujoco_tutorial` | **MuJoCo 8 课时**: mjModel 静态属性、mjData 动态状态、Renderer 渲染管线、物理步进 mj_step、关节驱动 PID、多相机视角、加速度/陀螺/触力传感器 | 12 个文件：5 张图 + 7 个视频，涵盖全部官方 Python 教程知识点 |

### 第一周：仿真基础 + 经典控制（地基）

| 天数 | 模块 | 内容 | 产出 |
|------|------|------|------|
| Day 1 | `03_simulation` | **仿真入门**: MuJoCo 物理引擎原理、gymnasium 接口标准、PushT 环境解剖 | 跑通 `test_pusht.py`，理解 9维状态/2维动作 |
| Day 2 | `01_kinematics` | **运动学**: DH参数表→正运动学矩阵、Newton-Raphson 数值 IK、Jacobian 奇异性 | 手写 FK/IK 求解器，可视化 UR5 工作空间 |
| Day 3 | `03_planning` | **规划**: RRT* 算法原理（随机采样→最近邻→Steer→碰撞检测→重连）、路径 vs 轨迹 | 在 2D/3D 空间跑 RRT*，生成避障路径 |
| Day 4 | `04_control` | **控制**: PID 三参数整定（Ziegler-Nichols）、阻抗控制 M_d(ẍ-ẍ_d)+D_d(ẋ-ẋ_d)+K_d(x-x_d)=F_ext | 调参对比 PID vs 阻抗控制跟踪误差 |
| Day 5 | `02_perception` | **视觉**: YOLOv8 实时检测、相机内参与手眼标定 AX=XB、DepthAnything 单目深度 | 标定相机，检测物体并估计深度 |
| Day 6-7 | 复盘 | 整理学习笔记，画出各模块数据流图 | 产出第一周学习总结 MD |

**面试检查点**: 能讲清楚 DH 参数、RRT* vs A*、PID vs 阻抗控制、手眼标定 AX=XB

---

### 第二周：学习算法（核心）

| 天数 | 模块 | 内容 | 产出 |
|------|------|------|------|
| Day 8 | `04_data_collection` | **数据采集**: 键盘遥操作录制、LeRobot 格式（episode_index + action + observation.state）、数据增强 | 采集 50+ 条 PushT 示教轨迹 |
| Day 9 | `05_rl_il` - BC | **行为克隆**: 监督学习 π(a|s)、分布偏移(covariate shift) 原因、DAgger 数据集聚合 | 训练 BC，观察 compounding error |
| Day 10 | `05_rl_il` - ACT | **Action Chunking Transformer**: CVAE 编码器-解码器、预测未来 k 步动作、KL 正则化 | 训练 ACT，对比 BC 的成功率提升 |
| Day 11 | `05_rl_il` - Diffusion | **扩散策略**: DDPM 前向加噪 q(x_t|x_{t-1})、反向去噪 p_θ(x_{t-1}|x_t)、DDIM 加速采样 | 训练 Diffusion Policy，可视化去噪过程 |
| Day 12 | `05_rl_il` - PPO/SAC | **强化学习**: PPO clipped objective L^CLIP(θ)、GAE 优势估计、SAC 最大熵 αH(π) | 训练 PPO/SAC，对比 IL vs RL 效果 |
| Day 13 | `08_datasets` | **数据引擎**: LeRobot/OXE 格式互转、数据集统计分析、多源数据混合训练 | 加载真实 OXE 子集，分析数据分布 |
| Day 14 | 复盘 | 四算法对比表格 + 训练曲线可视化 | 产出第二周学习总结 + wandb 截图 |

**面试检查点**: 能解释 covariate shift、ACT 的 CVAE 结构、DDPM 反向过程、PPO clip 机制

---

### 第三周：VLA + 面试冲刺（变现）

| 天数 | 模块 | 内容 | 产出 |
|------|------|------|------|
| Day 15 | `06_vla` | **VLA 模型**: OpenVLA 架构解剖（SigLIP+DinoV2→LLM→Action Head）、Prismatic-7B 结构 | 跑通 OpenVLA 推理，理解 VLM→Action 映射 |
| Day 16 | `09_visualization` | **可视化展示**: 训练曲线、3D 轨迹、点云配准、仿真录像 → 生成面试作品集 | 产出 3 个仿真录像 + 可视化图表 |
| Day 17 | `07_interview` | **算法八股**: 27 道经典题逐题口述、推导板书写法 | 每道题能 2 分钟内讲清楚 |
| Day 18 | `07_interview` | **行为面试**: 项目经历 STAR 法则包装、系统设计题 | 准备 3 个 STAR 故事 |
| Day 19 | 综合 | **端到端 Demo**: 感知→规划→控制→VLA 全链路 | 录制完整 Demo 视频 |
| Day 20-21 | 冲刺 | 模拟面试、整理 GitHub/简历 | 最终面试材料完备 |

**面试检查点**: 算法题 PASS、项目 STAR 清晰、Demo 视频可展示

---

## 🔑 每个模块的"一句话核心"

| 模块 | 一句话 | 面试怎么考 |
|------|--------|-----------|
| 01_kinematics | DH参数表→4x4齐次变换矩阵连乘 | "推导 UR5 的正运动学" |
| 02_perception | 相机内参K + 外参[R|t] + 畸变矫正 | "手眼标定 AX=XB 怎么解" |这个
| 03_simulation | MuJoCo 物理引擎 + gymnasium 标准接口 | "PushT 环境的状态/动作空间" |
| 03_planning | 随机采样 + 树扩展 + 路径平滑 | "RRT* 和 A* 的区别" |
| 04_control | PID 误差反馈 + 阻抗控制力位耦合 | "阻抗控制和导纳控制的区别" |
| 04_data_collection | 遥操作录制 + LeRobot 格式标准化 | "如何设计示教数据采集流程" |
| 05_rl_il/BC | 监督学习 π(a|s) → covariate shift | "BC 为什么会有 compounding error" |
| 05_rl_il/ACT | CVAE + 预测动作序列 + KL 正则 | "ACT 如何缓解 covariate shift" |
| 05_rl_il/Diffusion | 前向加噪 + 反向去噪 + 条件生成 | "DDPM 的训练和采样过程" |
| 05_rl_il/PPO | Clip 目标函数 + GAE 优势估计 | "PPO 的 clip 参数怎么选" |
| 05_rl_il/SAC | 最大熵 + 双 Q 网络 + 自动 α 调节 | "SAC 为什么用最大熵" |
| 06_vla | VLM → Action Head → 7-DoF 动作 | "OpenVLA 和传统 Policy 的区别" |
| 08_datasets | RLDS/TFRecord + HuggingFace streaming | "OXE 数据集的格式和组织" |
| 09_visualization | matplotlib 曲线 + open3d 点云 + cv2 录像 | "如何可视化训练过程" |

---

## 📖 详细讲义索引

本项目的**深度学习讲义**分布在以下文件中：

| 文档 | 内容 |
|------|------|
| `docs/01_SIMULATION_PRIMER.md` | 仿真软件深度指南（MuJoCo 物理引擎、gymnasium 接口、Isaac Lab 入门） |
| `docs/02_ALGORITHM_LECTURES.md` | 全算法逐讲（BC→ACT→Diffusion→PPO→SAC→OpenVLA 数学推导与代码对应） |
| `docs/03_DEPLOYMENT_GUIDE.md` | 模型部署详解（ONNX 导出、TensorRT 量化、边缘设备部署） |
| `docs/04_INTERVIEW_SCRIPTS.md` | 面试讲稿合集（STAR 项目描述 + 算法推导板书写法） |
| `docs/05_REPRODUCTION_AND_VISUALIZATION_PLAYBOOK.md` | 当前项目复现与可视化操作手册 |
| `docs/06_MASTER_EXECUTION_PLAN.md` | 总执行计划、里程碑、自检清单 |
| `docs/07_VLA_MODEL_REPRODUCTION_GUIDE.md` | OpenVLA、SmolVLA、OpenPI 复现路线 |
| `docs/08_BROWSER_USE_AGENT_REACH_GUIDE.md` | browser-use、cookie/profile、Agent Reach、GitHub CLI |
| `docs/09_INTERVIEW_PPT_KNOWLEDGE_SYSTEM.md` | PPT 页面结构、素材清单、三分钟讲稿 |
| `docs/10_CLASSIC_MODEL_REPRODUCTION_TUTORIAL.md` | BC/ACT/Diffusion/MPC 本地复现和可视化教程 |
| `05_rl_il/rl_il_basics.md` | RL/IL 基础知识点速查 |
| `07_interview/algorithm_qa.md` | 27 道算法八股文 |
| `07_interview/algorithm_cheatsheet.md` | 速记表 |
| `07_interview/hr_behavioral_questions.md` | 行为面试题库 |

---

## 🚀 现在是 Day 1：从仿真开始

```bash
# 第一步：验证环境
conda activate vla
python scripts/env_smoke_test.py

# 第二步：跑通第一个仿真
python 03_simulation/test_pusht.py

# 第三步：阅读仿真入门讲义
cat docs/01_SIMULATION_PRIMER.md

# 第四步：开始写学习笔记
mkdir -p notes/week1
echo "# Day 1: 仿真入门" > notes/week1/day1.md
```

**接下来：打开 `docs/01_SIMULATION_PRIMER.md` 开始第一课！**

---

## 💡 高效学习原则

1. **先跑通，再理解**：每个模块先 `python xxx.py` 看效果，再读代码和讲义
2. **每天产出**：哪怕只是一段学习笔记，写下来就是记忆
3. **面试导向**：学每个算法时都要问自己"如果面试官问我这个，我怎么说"
4. **可视化优先**：用 `09_visualization` 生成图表，面试时直接展示
5. **对标论文**：每个算法至少读一遍原论文的 Abstract + Method 部分
