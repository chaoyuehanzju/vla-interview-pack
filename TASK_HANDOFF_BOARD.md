# 🤖 VLA 项目 Agent 交接协议 & 当前状态快照

> **最后更新**: 2026-05-05 23:10 CST
> **交接方**: Codex 本轮执行 → 下一个 Codex/Copilot Agent
> **角色**: 已完成 P0 修复、环境复核、VLA 路线重规划、工具安装验证与轻量推理入口搭建

---

## 0. Codex 接续执行结果（2026-05-05）

本轮已完成从交接状态到可学习复现状态的第二轮整理：

| 项 | 状态 | 备注 |
|----|------|------|
| RRT* 初始化阻塞 | ✅ 已修复 | `RRTStarPlanner()` 支持默认 6-DOF 边界、默认无碰撞检查器，也兼容 JSON 配置路径 |
| PID 参数名阻塞 | ✅ 已修复 | `PIDController(kp, ki, kd, dt)` 和原 `PIDGains` 写法均可用，`compute()` 支持向量 |
| 阻抗控制教学接口 | ✅ 已补齐 | `ImpedanceController(K=..., D=...).compute(...)` 可用于教学验证 |
| 全局验证脚本 | ✅ 已创建 | `scripts/verify_all.py` 当前 11 pass / 0 fail |
| MuJoCo 基础测试 | ✅ 已修复 | `worlddir` 更正为 `worldbody` |
| 手写 FK/Jacobian | ✅ 已修复 | Jacobian 轴/原点改为标准 revolute joint 取法 |
| IK 轨迹演示 | ✅ 已修复 | 位置 IK 稳定收敛，圆轨迹 50/50 成功 |
| RRT/RRT* 演示 | ✅ 已验证 | 生成 `outputs/rrt_planning.png` |
| 可视化操作文档 | ✅ 已新增 | `docs/05_REPRODUCTION_AND_VISUALIZATION_PLAYBOOK.md` |
| 总执行计划 | ✅ 已新增 | `docs/06_MASTER_EXECUTION_PLAN.md` |
| VLA 复现指南 | ✅ 已新增 | `docs/07_VLA_MODEL_REPRODUCTION_GUIDE.md` |
| browser-use/Agent Reach 指南 | ✅ 已新增 | `docs/08_BROWSER_USE_AGENT_REACH_GUIDE.md` |
| 面试 PPT 知识体系 | ✅ 已新增 | `docs/09_INTERVIEW_PPT_KNOWLEDGE_SYSTEM.md` |
| 经典模型复现教程 | ✅ 已新增 | `docs/10_CLASSIC_MODEL_REPRODUCTION_TUTORIAL.md` |
| 官方仓库优先策略 | ✅ 已新增 | `docs/11_OFFICIAL_REPOS_FIRST_POLICY.md` |
| 官方代码复现运行手册 | ✅ 已新增 | `docs/12_OFFICIAL_CODE_REPRODUCTION_RUNBOOK.md` |
| 官方仓库 doctor | ✅ 已新增并验证 | `scripts/official_repo_doctor.py`，输出 `outputs/official_repos/official_repo_status.md` |
| BC/ACT/Diffusion/MPC 轻量复现 | ✅ 已跑通 | `scripts/reproduce_classic_models.py`，输出 `outputs/classic_models/` |
| MPC 控制器 | ✅ 已新增 | `04_control/mpc_controller.py`，CEM-MPC baseline |
| 统一 VLA 推理入口 | ✅ 已新增并验证 | `06_vla/unified_vla_inference.py --backend tiny` 生成 `outputs/vla/tiny_action.json` |
| VLA 复现管理脚本 | ✅ 已新增并验证 | `scripts/vla_repro_manager.py inventory/model-matrix/check-env` |
| 开源权重优先管理脚本 | ✅ 已新增并验证 | `scripts/model_weight_manager.py catalog/inspect/download/load-policy/visualize-demo` |
| SmolVLA 权重 | ✅ 已下载并加载 | `lerobot/smolvla_base`, `lerobot/smolvla_libero`，输出 `outputs/model_weights/*smolvla*_load.json` |
| 经典官方权重 | ✅ 已下载并加载 | `lerobot/act_aloha_sim_transfer_cube_human`, `lerobot/diffusion_pusht` |
| Diffusion Policy PushT 完整 rollout | ✅ 成功 | `outputs/full_rollouts/diffusion_pusht_migrated_cuda/videos/pusht_0/eval_episode_0.mp4`，100% success |
| ACT ALOHA 完整 rollout | ✅ 成功 | `outputs/full_rollouts/act_aloha_transfer_cube_cuda_seed1001/videos/aloha_0/eval_episode_0.mp4`，100% success |
| SmolVLA LIBERO 完整 rollout | ✅ 成功 | `outputs/full_rollouts/smolvla_libero_spatial_task0_cuda/videos/libero_spatial_0/eval_episode_0.mp4`，100% success |
| 官方可视化素材 | ✅ 已整理 | `outputs/model_weights/official_assets/` |
| 第三方 VLA 仓库 | ✅ 已下载 | `third_party/openvla`, `third_party/openpi`, `third_party/lerobot`, `third_party/vlagents` |
| 第三方经典仓库 | ✅ 已确认/补充 | ACT、Diffusion Policy、robomimic、robosuite、LIBERO、ManiSkill、PythonRobotics、OMPL |
| browser-use | ✅ 4/5 doctor | 仅缺可选 `cloudflared` tunnel |
| Agent Reach | ✅ 4/16 channel | GitHub/Web/RSS/V2EX 可用，视频/社媒为可选增强 |

推荐下一步不再从 P0 修复开始，而是按新手册推进：

```bash
cd /home/ubuntu2204/projects/vla
conda run -n vla python scripts/verify_all.py
conda run -n vla python scripts/official_repo_doctor.py
conda run -n vla python scripts/reproduce_classic_models.py
conda run -n vla python scripts/vla_repro_manager.py inventory
conda run -n vla python 06_vla/unified_vla_inference.py --backend tiny
conda run -n vla python scripts/model_weight_manager.py catalog --live
conda run -n vla python scripts/make_project_dashboard.py
xdg-open docs/18_FULL_ROLLOUT_REPRODUCTION_GUIDE.md
xdg-open outputs/full_rollouts/smolvla_libero_spatial_task0_cuda/videos/libero_spatial_0/eval_episode_0.mp4
```

---

## 1. 核心需求与系统规则 (Core Requirements & Immutable Rules)

### 1.1 项目目标
打造从入门到面试级的 **VLA/机器人学习全栈工作台**，覆盖：
- 传统控制（运动学/PID/阻抗）
- 感知（YOLO/FoundationPose/DepthAnything）
- 路径规划（RRT*）
- 模仿学习（BC/ACT/Diffusion Policy）
- 强化学习（PPO/SAC）
- VLA（视觉-语言-动作）模型推理
- 面试准备材料

### 1.2 环境隔离规则（强制）
- Conda 环境: `vla`，激活: `conda activate vla`
- Python 3.10, PyTorch 2.10 CUDA 12.8, GPU: RTX 4070 8GB
- 项目根: `/home/ubuntu2204/projects/vla`
- 运行命令前缀: `conda run -n vla python <script>`
- 三方仓库在 `third_party/`

### 1.3 网络代理前缀（强制）
```bash
http_proxy=http://127.0.0.1:7897 https_proxy=http://127.0.0.1:7897 <命令>
```

---

## 2. 当前已验证状态（本次探测结果）

### ✅ 已跑通（绿色）
| 模块 | 文件 | 验证方式 | 结果 |
|------|------|----------|------|
| 环境 | `scripts/env_smoke_test.py` | 全量依赖检测 | ✅ 全部通过 (numpy/torch/mujoco/lerobot等) |
| 仿真 | `03_simulation/test_pusht.py` | PushT-v0 step() | ✅ 通过 |
| 运动学 | `01_kinematics/ur5e_official_kinematics.py` | FK 计算末端位姿 | ✅ (-0.578, -0.134, 0.045) |
| MuJoCo教程 | `04_mujoco_tutorial/01_mujoco_basics.py` | 已生成视频/图片 | ✅ 已跑过 |

### 🟡 历史问题与当前状态
| 模块 | 文件 | 当前状态 | 说明 |
|------|------|------|------|
| 规划 | `03_planning/rrt_planner.py` | ✅ 已修复 | `RRTStarPlanner()` 可无参构造，也可读取 JSON 配置路径 |
| 控制 | `04_control/pid_controller.py` | ✅ 已修复 | 支持 `kp/ki/kd/dt` 和 `PIDGains`，`compute()` 支持向量 |
| 控制 | `04_control/impedance_controller.py` | ✅ 已补齐 | 支持 `K/D compute()` 教学接口，同时保留 `step(F_ext)` |
| 感知 | `02_perception/yolo_detector.py` | 🟡 接口通过 | `lazy=True` 可不下载权重导入，YOLOv8 权重仍待下载 |
| 感知 | `02_perception/foundation_pose.py` | 🟡 接口通过 | Pose6D/CameraIntrinsic 可用，FoundationPose 权重未下载 |
| 感知 | `02_perception/depth_anything.py` | 🟡 接口通过 | `DepthAnythingEstimator` 别名可用，权重未下载 |
| 数据 | `05_rl_il/lerobot_dataset.py` | ✅ mock 通过 / 🟡 真实数据待拉取 | `mock=True` 离线可测，真实 LeRobot 数据需联网 |
| VLA | `06_vla/openvla_inference.py` | ✅ stub 通过 / 🟡 权重待下载 | OpenVLA 7B 权重未下载 |

### 🔧 脚本实测状态
| 模块 | 文件 | 状态 |
|------|------|------|
| IK | `scripts/simulate_ik.py` | ✅ 通过，圆轨迹 50/50，生成 `outputs/ik_trajectory.png` |
| 运动学 | `scripts/simulate_kinematics.py` | ✅ 通过，FK/Jacobian 输出可信 |
| 规划 | `scripts/simulate_rrt.py` | ✅ 通过，生成 `outputs/rrt_planning.png` |
| 仿真 | `03_simulation/test_mujoco.py` | ✅ 通过，XML `worldbody` 已修复 |
| 仿真 | `03_simulation/test_pusht.py` | ✅ 通过 |
| 仿真 | `03_simulation/ur5e_interview_video_generator.py` | 🟡 脚本存在，已有 `assets/ur5e_figure8_tracking.mp4` |
| 数据集 | `scripts/test_lerobot_dataset.py` | 🟡 待真实联网数据验证 |
| 验证 | `scripts/verify_all.py` | ✅ 11 pass / 0 fail |
| 经典模型 | `scripts/reproduce_classic_models.py` | ✅ BC/ACT/Diffusion/MPC 全成功，输出图表/视频/JSON |
| 集成 | `scripts/run_all_tests.sh` | 🟡 已被 `scripts/verify_all.py` 取代为首选入口 |

---

## 3. 历史修复指令（已完成，仅留档）

### ✅ P0 - 已完成的阻塞性 Bug

#### Bug 1: `03_planning/rrt_planner.py` — RRTStarPlanner 初始化缺少 collision_checker
**文件**: `/home/ubuntu2204/projects/vla/03_planning/rrt_planner.py`
**错误**:
```
TypeError: RRTPlanner.__init__() missing 1 required positional argument: 'collision_checker'
```
**历史根因**: 第156行 `RRTStarPlanner.__init__` 用 `*args, **kwargs` 透传到 `super().__init__()`，但 `RRTPlanner.__init__` 签名是:
```python
def __init__(self, state_bounds, collision_checker, step_size=0.1, max_iterations=5000, goal_threshold=0.05, seed=None):
```
`collision_checker` 是第2个必选位置参数，无法通过 `**kwargs` 传递。

**已采用修复**:
- **方案A（推荐）**: 给 `RRTStarPlanner.__init__` 增加显式参数，并提供默认无碰撞检查器:
  ```python
  def __init__(self, state_bounds=None, collision_checker=None, neighbor_radius=0.5,
               step_size=0.1, max_iterations=5000, goal_threshold=0.05, seed=None):
      if collision_checker is None:
          collision_checker = lambda config: False  # 默认无碰撞
      if state_bounds is None:
          state_bounds = np.array([[-np.pi, np.pi]] * 6)
      super().__init__(state_bounds, collision_checker, step_size, max_iterations, goal_threshold, seed)
      self.neighbor_radius = neighbor_radius
  ```
- **方案B**: 修改父类 `RRTPlanner.__init__` 让 `collision_checker` 有默认值 `None`，内部替换为 `lambda x: False`

**验证命令**:
```bash
cd /home/ubuntu2204/projects/vla && conda run -n vla python -c "
import sys; sys.path.insert(0, '03_planning')
from rrt_planner import RRTStarPlanner
import numpy as np
planner = RRTStarPlanner()
start = np.zeros(6)
goal = np.array([0.5, 0.3, 0.0, 0.0, 0.0, 0.0])
path = planner.plan(start, goal)
print(f'RRT* path: {len(path)} waypoints')
"
```

#### Bug 2: `04_control/pid_controller.py` — PIDController 参数名不对
**文件**: `/home/ubuntu2204/projects/vla/04_control/pid_controller.py`
**错误**:
```
TypeError: PIDController.__init__() got unexpected keyword argument 'kp'
```
**历史操作**: 已读取并修复 `04_control/pid_controller.py`，统一兼容教学参数名和原结构化参数。

**当前状态**: `PIDController(kp, ki, kd, dt)` 可用，`compute()` 支持向量。

**验证命令**:
```bash
cd /home/ubuntu2204/projects/vla && conda run -n vla python -c "
import sys; sys.path.insert(0, '04_control')
from pid_controller import PIDController
import numpy as np
pid = PIDController(kp=10.0, ki=0.1, kd=0.5, dt=0.01)
u = pid.compute(np.array([0.5, 0.0, 0.3]), np.array([0.0, 0.0, 0.0]))
print(f'PID: {u}')
"
```

---

### 🟡 P1 - 框架完善（不阻塞但重要）

#### 3. 创建全局验证脚本
**目标**: 一个脚本 `scripts/verify_all.py` 跑通所有模块的导入和基础功能。
**参考起点**: `/tmp/verify_all_modules.py`（已写但未调通，可直接读来参考）
**必须设置 PYTHONPATH**:
```bash
cd /home/ubuntu2204/projects/vla
export PYTHONPATH="/home/ubuntu2204/projects/vla:/home/ubuntu2204/projects/vla/01_kinematics:/home/ubuntu2204/projects/vla/02_perception:/home/ubuntu2204/projects/vla/03_planning:/home/ubuntu2204/projects/vla/04_control:/home/ubuntu2204/projects/vla/04_data_collection:/home/ubuntu2204/projects/vla/05_rl_il:/home/ubuntu2204/projects/vla/06_vla:/home/ubuntu2204/projects/vla/08_datasets:/home/ubuntu2204/projects/vla/09_visualization"
```

#### 4. 下载感知模型权重
**操作**:
```bash
# YOLOv8n (检测)
http_proxy=http://127.0.0.1:7897 https_proxy=http://127.0.0.1:7897 pip install ultralytics

# DepthAnything (深度估计) - 需要在 02_perception/depth_anything.py 中添加下载逻辑
# FoundationPose (6D位姿) - 需要从官方 git clone 权重
```

#### 5. 跑通 `scripts/` 下的现有脚本
```bash
conda run -n vla python scripts/simulate_kinematics.py   # FK 可视化
conda run -n vla python scripts/simulate_ik.py           # IK 求解
# simulate_rrt.py 依赖 Bug 1 修复
conda run -n vla python scripts/verify_env.py            # 环境验证
conda run -n vla python 03_simulation/test_mujoco.py     # MuJoCo 基础测试
```

#### 6. 下载 LeRobot 真实数据
```bash
cd /home/ubuntu2204/projects/vla
conda run -n vla python scripts/test_lerobot_dataset.py
```
如果报 403/代理错误，检查代理端口 `7897` 是否正常。

---

### 🟢 P2 - 面试展示材料

#### 7. 生成 UR5e 面试展示视频
```bash
conda run -n vla python 03_simulation/ur5e_interview_video_generator.py
```

#### 8. 更新 `LEARNING_ROADMAP.md`
将已验证状态同步到学习路线图中。

---

## 4. 模块真实 API 速查表（已验证）

```
01_kinematics/ur5e_official_kinematics.py:
  类: UR5eOfficialDigitalTwin()
  方法: .set_joint_angles(q) → None
        .get_end_effector_pose() → {"pos": (3,), "rot": (3,3), "quat": (4,)}
        .get_all_link_poses() → list of {"name": str, "pos": (3,), "rot": (3,3)}

03_planning/rrt_planner.py:
  类: RRTPlanner(state_bounds=None, collision_checker=None, step_size=0.1, max_iterations=5000, goal_threshold=0.05, seed=None)
  类: RRTStarPlanner(state_bounds=None, collision_checker=None, neighbor_radius=0.5, ...)

04_control/pid_controller.py:
  类: PIDController(kp=..., ki=..., kd=..., dt=...)
  方法: .compute(setpoint, measurement)

04_control/impedance_controller.py:
  类: ImpedanceController(K=100.0, D=20.0)
  方法: .compute(pos_actual, pos_desired, vel_actual, vel_desired)

05_rl_il/bc_trainer.py:
  类: BCPolicy(input_dim, output_dim)

05_rl_il/lerobot_dataset.py:
  类: LeRobotDataset(repo_id='lerobot/pusht')

06_vla/openvla_inference.py:
  类: OpenVLAInference()
```

---

## 5. 执行顺序（建议）

```
1. 读本文件 + README.md + LEARNING_ROADMAP.md
2. 修复 Bug 1 (rrt_planner.py) — 15分钟
3. 修复 Bug 2 (pid_controller.py) — 10分钟
4. 创建 scripts/verify_all.py，跑通全模块验证 — 20分钟
5. 下载 YOLOv8n 权重，跑通 02_perception — 15分钟
6. 跑通 scripts/ 下所有已有脚本 — 20分钟
7. 生成面试视频素材 — 10分钟
8. 更新本文件的完成状态
```

---

## 6. 环境速查

```bash
conda activate vla                          # 激活环境
conda run -n vla python <script>            # 安全执行（不依赖 shell 状态）
cd /home/ubuntu2204/projects/vla            # 始终在此目录操作
http_proxy=http://127.0.0.1:7897 https_proxy=http://127.0.0.1:7897  # 所有网络操作前缀

# Python 路径（跨模块导入时使用）
export PYTHONPATH="/home/ubuntu2204/projects/vla:/home/ubuntu2204/projects/vla/01_kinematics:/home/ubuntu2204/projects/vla/02_perception:/home/ubuntu2204/projects/vla/03_planning:/home/ubuntu2204/projects/vla/04_control:/home/ubuntu2204/projects/vla/04_data_collection:/home/ubuntu2204/projects/vla/05_rl_il:/home/ubuntu2204/projects/vla/06_vla:/home/ubuntu2204/projects/vla/08_datasets:/home/ubuntu2204/projects/vla/09_visualization"
```

---
*文档结束。下一 Agent 请先完整阅读后，从第 3 节 P0 修复开始执行。每完成一项，请在下方记录。*

### 📝 下一 Agent 执行日志
| 时间 | 完成项 | 备注 |
|------|--------|------|
| 2026-05-05 | P0 修复 + 全局验证 + 文档重规划 | `scripts/verify_all.py` 11 pass；新增 `docs/05_REPRODUCTION_AND_VISUALIZATION_PLAYBOOK.md` |
