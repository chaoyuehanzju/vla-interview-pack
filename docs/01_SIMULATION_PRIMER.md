# 📘 01 仿真软件深度指南

> **目标**: 深刻理解 MuJoCo 物理引擎 + gymnasium 接口 + Isaac Lab 入门
> **前置**: Python 基础、NumPy
> **本讲时长**: 2-3 小时

---

## 1. 为什么需要仿真？

在真实机器人上做实验面临三大痛点：
1. **成本高**: UR5 机械臂 ~$35K，损坏一次维修 $$$
2. **速度慢**: 真实 world 1秒 = 1秒，仿真可以加速 10-100x
3. **不安全**: RL 探索阶段的 random action 可能直接撞墙

仿真的核心价值：**Sim2Real 研究的基础设施**，先在仿真里验证算法，再迁移到真实世界。

---

## 2. MuJoCo 物理引擎深度解析

### 2.1 什么是 MuJoCo？

```
MuJoCo = Multi-Joint dynamics with Contact
```

- **开发者**: DeepMind (原 Roboti LLC)
- **开源**: 2021 年 Apache 2.0 协议
- **特点**: 速度快、接触物理准确、支持软体/肌腱/流体阻力
- **核心场景**: 机器人操作 (manipulation) + 运动 (locomotion)

### 2.2 MuJoCo 的物理模型

MuJoCo 用三个文件描述世界：

```
robot.xml          ←  机器人运动学链 (body + joint + geom)
scene.xml          ←  场景物体 (地板、桌子、方块)
config.yaml        ←  仿真参数 (timestep、solver、renderer)
```

**关键概念**：

| 概念 | MuJoCo 术语 | 含义 |
|------|------------|------|
| 刚体 | `body` | 具有质量/惯量的物理实体 |
| 关节 | `joint` | 连接两个 body 的可动约束 (hinge/slide/ball/free) |
| 碰撞体 | `geom` | 用于碰撞检测的几何形状 (box/sphere/capsule/mesh) |
| 执行器 | `actuator` | 施加力/力矩/位置控制的驱动器 (motor/position/velocity) |
| 传感器 | `sensor` | 读取状态 (jointpos/touch/force/camera) |
| 等式约束 | `equality` | 运动学约束 (weld/joint/connect) |

### 2.3 MuJoCo 的数学引擎

**运动方程** (连续时间):

```
M(q) q̈ + C(q, q̇) q̇ = τ + Jᵀ f_ext
```

其中：
- `M(q)`: 质量矩阵 (mass matrix)
- `C(q, q̇)`: 科里奥利力 + 离心力矩阵
- `τ`: 关节力矩 (由 actuator 产生)
- `Jᵀ f_ext`: 外力（接触力等）

**接触模型** (MuJoCo 的招牌):

```
f_contact = K * penetration^d + D * velocity * penetration^d
```

- `K`: 接触刚度 (stiffness)
- `D`: 阻尼系数 (damping)
- `d`: 非线性指数 (默认 1，可调 2-5 模拟 Hertz 接触)
- **关键参数**: `solref` (timeconst, dampratio) 控制求解器稳定性

**积分器**: 默认 Euler（快），可选 RK4（准），可选 implicit（稳）

### 2.4 MuJoCo XML 示例（UR5 机械臂片段）

```xml
<mujoco model="ur5_scene">
  <compiler angle="radian" meshdir="meshes"/>

  <option timestep="0.002" gravity="0 0 -9.81">
    <flag contact="enable"/>
  </option>

  <!-- 默认求解器参数 -->
  <default>
    <geom solref="0.02 1" friction="1 0.005 0.0001"/>
    <joint limited="true" armature="0.1" damping="0.1"/>
    <position kp="100" forcerange="-100 100"/>  <!-- 位置控制增益 -->
  </default>

  <worldbody>
    <!-- 地板 -->
    <geom name="floor" type="plane" size="1 1 0.1" rgba="0.8 0.8 0.8 1"/>

    <!-- UR5 base -->
    <body name="base" pos="0 0 0">
      <geom type="cylinder" size="0.08 0.02" rgba="0.5 0.5 0.5 1"/>
    </body>

    <!-- UR5 关节链 (6 个 revolute joint) -->
    <!-- Joint 1: 肩部旋转 -->
    <body name="shoulder_pan" pos="0 0 0.089">
      <joint name="shoulder_pan_joint" type="hinge" axis="0 0 1" range="-6.28 6.28"/>
      <geom type="cylinder" fromto="0 0 0 0 0 0.1" size="0.06"/>
      <!-- ... 后续关节省略 ... -->
    </body>
  </worldbody>

  <!-- 执行器: 6 个位置控制 motor -->
  <actuator>
    <position name="shoulder_pan" joint="shoulder_pan_joint" kp="100" kv="20"/>
    <!-- ... -->
  </actuator>

  <!-- 传感器 -->
  <sensor>
    <jointpos name="joint_positions"/>
    <jointvel name="joint_velocities"/>
    <touch name="touch_sensor" site="gripper_tip"/>
  </sensor>
</mujoco>
```

### 2.5 MuJoCo Python API 核心操作

```python
import mujoco
import numpy as np

# 1. 加载模型
model = mujoco.MjModel.from_xml_path("scene.xml")
data = mujoco.MjData(model)

# 2. 设置控制信号
data.ctrl[:] = np.array([0.1, -0.2, 0.3, 0.0, 0.5, 0.0])  # 6个关节目标

# 3. 单步仿真
mujoco.mj_step(model, data)
# 等价于:
#   mujoco.mj_step1(model, data)  # 计算加速度
#   mujoco.mj_step2(model, data)  # 积分更新状态

# 4. 读取状态
qpos = data.qpos.copy()   # 关节位置 (7 维: [base_quat(4), joint_angles(3)] 或 [joint_angles(6)])
qvel = data.qvel.copy()   # 关节速度
xpos = data.xpos.copy()   # 各 body 的世界坐标位置

# 5. 读取传感器
joint_pos = data.sensordata[model.sensor("joint_positions").id]  # 实测关节位置
touch = data.sensordata[model.sensor("touch_sensor").id]         # 触觉力

# 6. 渲染
renderer = mujoco.Renderer(model, height=480, width=640)
renderer.update_scene(data, camera="front")
pixels = renderer.render()  # (480, 640, 3) RGB array

# 7. 重置仿真
mujoco.mj_resetData(model, data)
```

### 2.6 仿真参数调优（面试用）

| 参数 | 典型值 | 含义 | 调大后果 |
|------|--------|------|----------|
| `timestep` | 0.002-0.005s | 仿真步长 | 不稳定（数值爆炸） |
| `solref` | `0.02 1` | (timeconst, dampratio) 求解器参考 | 过阻尼，穿透 |
| `kp` (position actuator) | 50-200 | 位置控制比例增益 | 震荡、超调 |
| `kv` (position actuator) | 10-50 | 位置控制微分增益 | 响应变慢 |
| `armature` | 0.1 | 关节电枢惯性 | 响应变慢 |
| `friction` | `1 0.005 0.0001` | (滑动, 扭转, 滚动) 摩擦系数 | 物体粘滞 |

---

## 3. Gymnasium 接口标准

### 3.1 为什么需要 Gymnasium？

Gymnasium (原 OpenAI Gym) 定义了 RL 环境的**标准接口**，让算法和环境解耦：

```python
# 任何 gymnasium 环境的核心 5 个方法
env = gym.make("EnvName-v0")
obs, info = env.reset()                     # 1. 重置
obs, reward, terminated, truncated, info = env.step(action)  # 2. 执行动作
env.render()                                # 3. 渲染
env.observation_space                       # 4. 观测空间定义
env.action_space                            # 5. 动作空间定义
```

### 3.2 核心概念

| 概念 | 含义 | 示例 |
|------|------|------|
| `observation_space` | 观测的数值范围和类型 | `Box(-inf, inf, (9,), float32)` |
| `action_space` | 动作的数值范围和类型 | `Box(-1, 1, (2,), float32)` |
| `terminated` | 任务成功/失败（自然结束） | 到达目标 → True |
| `truncated` | 时间步超限（人为截断） | step > max_steps → True |
| `reward` | 即时奖励信号 | 距离目标越近奖励越高 |
| `info` | 额外诊断信息（不影响训练） | `{"success": True, "distance": 0.03}` |

### 3.3 注册自定义环境

```python
import gymnasium as gym

# 方式1: 直接注册
gym.register(
    id="MyCustomEnv-v0",
    entry_point="my_module:MyEnv",
    max_episode_steps=200,
)

# 方式2: 使用 gymnasium.envs.registration.register
env = gym.make("MyCustomEnv-v0")
```

### 3.4 包装器 (Wrapper) 模式

```python
from gymnasium.wrappers import (
    RescaleAction,      # 动作缩放
    TimeLimit,          # 时间限制
    RecordEpisodeStatistics,  # 记录 episode 统计
    RecordVideo,         # 录制视频
)

env = gym.make("Pusht-v1")
env = RescaleAction(env, min_action=-1.0, max_action=1.0)
env = TimeLimit(env, max_episode_steps=200)
```

---

## 4. PushT 环境深度解剖 🎯

### 4.1 任务描述

PushT 是 Diffusion Policy 论文的经典验证环境：

- **目标**: 控制圆形推杆，将 T 形块推到目标位姿（位置+角度）
- **状态**: 9 维 `[agent_pos(2), block_pos(2), block_angle(1), goal_pos(2), block_vel(2)]`
- **动作**: 2 维 `[dx, dy]` — 推杆的目标位移
- **观测**: 96×96 RGB 图像（实际策略输入）
- **奖励**: 覆盖面积 IoU T 块 vs 目标

### 4.2 PushT 的物理设置

```
世界坐标 (0,0) 在画面中心，范围 [-1, 1] x [-1, 1]

┌─────────────────────┐  (1, 1)
│                     │
│       ┌───┐         │  ← 目标 T 形 (绿色)
│       │ T │         │
│       └───┘         │
│                     │
│    ●                │  ← 推杆 (蓝色圆点，直径 ~0.1)
│   /                 │
│  /                  │
│ T                   │  ← 当前 T 形 (红色，需要推动)
│                     │
└─────────────────────┘
(-1, -1)
```

### 4.3 项目中的 PushT 封装

```python
from 03_simulation.pusht_env import PushTEnv, PushTConfig

# 配置
config = PushTConfig(
    max_steps=200,            # 最大步数
    success_threshold=0.05,   # 成功距离阈值（归一化坐标）
    render_mode="rgb_array",  # 返回 RGB 数组用于录像
    seed=42,
)

# 使用
env = PushTEnv(config)
obs, info = env.reset()

for _ in range(200):
    action = policy(obs)      # 你的策略
    obs, reward, terminated, truncated, info = env.step(action)
    if terminated or truncated:
        break

print(f"Success: {env.is_success()}")
```

### 4.4 运行 PushT 验证

```bash
# 测试随机策略
python 03_simulation/test_pusht.py

# 预期输出:
# PushT 随机策略: 200 步, 总奖励=0.12  (很低，说明需要学习)
# 成功率: ~0% (随机策略几乎不可能成功)
```

---

## 5. Isaac Lab / Isaac Sim 入门（进阶）

### 5.1 Isaac Lab 是什么？

```
Isaac Sim (NVIDIA Omniverse) → 3D 渲染 + 物理仿真
    └── Isaac Lab → RL 训练框架 (基于 Isaac Sim)
        ├── Manager-based RL (类似 gymnasium)
        └── Direct RL (更底层，更高性能)
```

**关键区别**:

| 特性 | MuJoCo | Isaac Sim/Lab |
|------|--------|--------------|
| 渲染质量 | 简单 OpenGL | RTX 光追 (USD Composer) |
| 物理引擎 | MuJoCo (自定义) | PhysX 5 (NVIDIA) |
| GPU 并行 | 有限 | 大规模并行 (1000+ envs) |
| 传感器模拟 | 基础 camera/touch | RGB-D/LiDAR/IMU/语义分割 |
| 使用场景 | 学术研究 | 工业级 Sim2Real |
| 门槛 | 低 (pip install mujoco) | 高 (需要 NVIDIA GPU + 安装 Isaac Sim) |

### 5.2 Isaac Lab 安装（当你有更多磁盘空间和显存时）

```bash
# Isaac Sim (基础)
# 下载: https://developer.nvidia.com/isaac-sim
# pip install isaacsim

# Isaac Lab (RL 框架)
git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
./isaaclab.sh --install  # 创建 conda 环境
./isaaclab.sh -p          # 运行测试
```

### 5.3 Isaac Lab 场景结构

```
Isaac Lab 项目结构:
  source/extensions/omni.isaac.lab_tasks/
    ├── manager_based/
    │   ├── classic/        # 经典控制 (Cartpole, Ant)
    │   └── manipulation/   # 操作任务 (Franka, UR5)
    └── direct/
        └── ...

典型任务配置:
  - FrankaCabinet: 打开柜门
  - FrankaLift: 抓取方块
  - UR5Reach: 到达指定点
  - ShadowHand: 五指灵巧手操作
```

### 5.4 Isaac Lab vs MuJoCo 的选择建议

```
你当前阶段:
  ✅ MuJoCo (已安装): 学习 RL/IL 算法 → 验证概念
  ⏳ Isaac Lab (后续): Sim2Real 迁移 → 工业级验证 → 论文发表

选择逻辑:
  - 学算法 → MuJoCo (快、轻量、论文复现必备)
  - 做 Sim2Real → Isaac Lab (域随机化、高保真传感器)
  - GPU 集群训练 → Isaac Lab (支持 4096 并行环境)
```

---

## 6. 仿真实验的"黄金流程"

每个仿真实验都应该遵循以下步骤：

```
1. 环境定义
   ├── XML/USD 建模 (机器人 + 场景)
   ├── 观测空间/动作空间
   └── 奖励函数设计

2. 基准测试
   ├── 随机策略 (random agent baseline)
   ├── 专家策略 (oracle / PID)
   └── 记录 baseline 性能

3. 算法训练
   ├── 超参数搜索 (learning rate, batch size, ...)
   ├── 训练曲线监控 (wandb / tensorboard)
   └── checkpoint 保存

4. 评估
   ├── 成功率 (success rate over N episodes)
   ├── 完成时间 (time-to-completion)
   └── 平滑度 (jerk / trajectory smoothness)

5. 可视化
   ├── 录制仿真视频
   ├── 绘制训练曲线
   └── 3D 轨迹可视化
```

---

## 7. 动手练习 ✅

```bash
# 练习 1: 跑通 PushT 随机策略
python 03_simulation/test_pusht.py

# 练习 2: 修改 PushT 配置 (max_steps, success_threshold)
# 编辑 03_simulation/pusht_env.py → PushTConfig

# 练习 3: 记录一个 episode 的数据
python -c "
from 03_simulation.pusht_env import PushTEnv
import numpy as np
env = PushTEnv()
data = env.collect_episode(lambda obs: env.action_space.sample())
print(f'Steps: {data[\"episode_length\"]}, Success: {data[\"success\"]}')
"
```

---

## 📚 参考资料

| 资源 | 链接 |
|------|------|
| MuJoCo 官方文档 | https://mujoco.readthedocs.io/ |
| Gymnasium 文档 | https://gymnasium.farama.org/ |
| PushT 论文 | https://diffusion-policy.cs.columbia.edu/ |
| Isaac Lab 文档 | https://isaac-sim.github.io/IsaacLab/ |
| MuJoCo XML 参考 | https://mujoco.readthedocs.io/en/stable/XMLreference.html |

---

**下一讲**: `docs/02_ALGORITHM_LECTURES.md` — BC → ACT → Diffusion Policy → PPO → SAC 逐层深入