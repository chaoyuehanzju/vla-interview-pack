# VLA 复现与可视化操作手册

> 更新: 2026-05-05  
> 目标: 把当前项目整理成可学习、可复现、可录屏、可放进面试 PPT 的机器人/VLA 工作台。

---

## 0. 项目定位

当前仓库分成两类内容：

| 区域 | 用途 | 处理方式 |
|------|------|----------|
| `01_kinematics` 到 `09_visualization` | 当前主线代码：运动学、感知、仿真、规划、控制、IL/RL、VLA、可视化 | 逐步跑通、修复、学习、录制 |
| `ubuntu_transfer_pack_slim/` | 旧项目迁移参考：机械臂 Web/MCP/面试材料/GenkiArm | 只做背景和 PPT 文案素材，不作为当前主线代码直接执行 |
| `resources/`、`07_interview/`、`_transfer/` | 面试资料、简历资料、公司定制稿 | 提炼成最终 PPT 和口述讲稿 |
| `outputs/`、`assets/` | 当前可视化产物、视频产物、模型资产 | 面试展示素材库 |

当前主线不是“一次性训练大模型”，而是先构建完整闭环：

```text
运动学/FK/IK -> MuJoCo/PushT 仿真 -> RRT* 规划 -> PID/阻抗控制
    -> 数据集/示教 -> BC/ACT/Diffusion/PPO/SAC -> OpenVLA 接口
    -> 可视化图表/视频 -> 面试 PPT 和讲稿
```

---

## 1. 每次开工先跑的命令

始终在项目根目录执行：

```bash
cd /home/ubuntu2204/projects/vla
conda run -n vla python scripts/verify_all.py
```

当前期望结果：

```text
pass=11
fail=0
skip=0
```

这个脚本只做轻量验证，不下载大模型、不下载真实数据、不训练、不弹 GUI。它会生成：

```text
outputs/verify_all/training_curves.png
outputs/verify_all/trajectory.png
outputs/verify_all/tiny_rollout.mp4
```

如果你要检查依赖环境：

```bash
conda run -n vla python scripts/env_smoke_test.py
```

---

## 2. 第一阶段：经典机器人基础

这一阶段是面试中最容易讲出“我真的做过”的部分。

### 2.1 MuJoCo 基础

```bash
conda run -n vla python 03_simulation/test_mujoco.py
```

你需要理解：

| 概念 | 你要会说 |
|------|----------|
| `MjModel` | 静态模型，来自 XML，包括 body、joint、geom、actuator |
| `MjData` | 动态状态，包括 qpos、qvel、ctrl、site_xpos |
| `mj_step` | 物理推进一步 |
| `worldbody` | MuJoCo XML 的世界节点，所有物体挂在这里 |

继续学官方教程：

```bash
conda run -n vla python 04_mujoco_tutorial/01_mujoco_basics.py
```

重点产物在：

```text
04_mujoco_tutorial/*.png
04_mujoco_tutorial/*.mp4
```

### 2.2 UR5 正运动学 FK

```bash
MPLBACKEND=Agg conda run -n vla python scripts/simulate_kinematics.py
```

可交付内容：

| 内容 | 面试讲法 |
|------|----------|
| DH 参数 | 每个连杆用 `a, alpha, d, theta` 表示 |
| 齐次变换 | 每节连杆一个 `4x4` 矩阵，连乘得到末端位姿 |
| 雅可比矩阵 | 描述关节速度到末端线速度/角速度的映射 |
| 奇异性 | 条件数很大时，微小末端运动可能需要很大关节速度 |

交互式看机械臂：

```bash
conda run -n vla python scripts/simulate_kinematics.py --view
```

### 2.3 UR5 逆运动学 IK

```bash
MPLBACKEND=Agg conda run -n vla python scripts/simulate_ik.py
```

当前脚本使用稳定的位置 IK：

```text
orientation_weight=0.0
```

这表示先保证末端位置收敛，再逐步加入姿态约束。当前验证结果：

```text
单目标 IK 收敛，末端位置误差约 1e-6 m
圆形轨迹 50/50 成功
```

输出图：

```text
outputs/ik_trajectory.png
```

你要会说：

```text
我用阻尼最小二乘 DLS 求解 IK：
Δq = J^T (J J^T + λ²I)^-1 e
其中 λ 用来缓解奇异点附近的发散，max_step 用来限制每次关节更新。
```

### 2.4 RRT / RRT* 规划

```bash
MPLBACKEND=Agg conda run -n vla python scripts/simulate_rrt.py
```

输出图：

```text
outputs/rrt_planning.png
```

你要会说：

| 算法 | 核心 |
|------|------|
| RRT | 随机采样、找最近节点、朝采样点扩展、碰撞检测 |
| RRT* | 在 RRT 基础上选择更优父节点并重连，渐进最优 |
| 关节空间规划 | 节点是 6 维关节角，不是三维末端位置 |
| 碰撞检测 | 当前用球体包围盒近似连杆和障碍物 |

### 2.5 PID 与阻抗控制

轻量验证：

```bash
conda run -n vla python -c "import sys, numpy as np; sys.path.insert(0, '04_control'); from pid_controller import PIDController; pid=PIDController(kp=10, ki=0.1, kd=0.5, dt=0.01); print(pid.compute(np.array([0.5,0,0.3]), np.zeros(3)))"
```

建议学习顺序：

| 文件 | 重点 |
|------|------|
| `04_control/pid_controller.py` | P/I/D 三项、积分饱和、微分滤波 |
| `04_control/impedance_controller.py` | 弹簧-阻尼力：`F = K(x_d-x) + D(v_d-v)` |

---

## 3. 第二阶段：仿真环境与视频素材

### 3.1 PushT

```bash
conda run -n vla python 03_simulation/test_pusht.py
```

PushT 是 IL/RL 的小型标准环境：

| 项 | 内容 |
|----|------|
| 任务 | 用推杆把 T 形块推到目标姿态 |
| 观测 | 图像或低维状态 |
| 动作 | 推杆二维目标/速度 |
| 适合算法 | BC、ACT、Diffusion Policy、PPO、SAC |

### 3.2 UR5e 面试视频

当前已有：

```text
assets/ur5e_figure8_tracking.mp4
```

重新生成：

```bash
conda run -n vla python 03_simulation/ur5e_interview_video_generator.py
```

脚本有两个模式：

| 模式 | 用途 |
|------|------|
| `TUNE_CAMERA` | 打开 MuJoCo 交互窗口，手工调相机角度 |
| `RENDER_VIDEO` | 按固定相机参数离线渲染 MP4 |

录 PPT 的推荐顺序：

1. 先展示 FK/IK/RRT 的静态图，说明算法。
2. 再放 UR5e 追踪视频，说明你能把算法放进仿真。
3. 最后放 PushT 或 VLA 接口，说明你正在往 IL/RL/VLA 延伸。

---

## 4. 第三阶段：IL/RL 算法复现

先用 mock 数据学习网络形状和训练流程：

```bash
conda run -n vla python scripts/verify_all.py
```

然后再进入真实数据。

| 算法 | 文件 | 第一目标 | 面试问题 |
|------|------|----------|----------|
| BC | `05_rl_il/bc_trainer.py` | 理解 `obs -> action` 监督学习 | 为什么会 covariate shift |
| ACT | `05_rl_il/act_trainer.py` | 一次预测未来动作块 | 为什么 action chunk 能减轻误差累积 |
| Diffusion Policy | `05_rl_il/diffusion_policy_trainer.py` | 对动作序列做条件去噪生成 | DDPM 训练目标是什么 |
| PPO | `05_rl_il/ppo_trainer.py` | on-policy clipped objective | clip 为什么稳定 |
| SAC | `05_rl_il/sac_trainer.py` | off-policy 最大熵 | 为什么引入 entropy |

真实 LeRobot 数据检查：

```bash
conda run -n vla python scripts/test_lerobot_dataset.py
```

如果遇到网络问题，再加代理：

```bash
http_proxy=http://127.0.0.1:7897 https_proxy=http://127.0.0.1:7897 conda run -n vla python scripts/test_lerobot_dataset.py
```

---

## 5. 第四阶段：感知与 VLA

当前感知/VLA 是接口层优先，权重未作为必需项下载。

| 模块 | 当前状态 | 下一步 |
|------|----------|--------|
| YOLOv8 | lazy 接口可导入 | 下载 `yolov8n.pt` 后跑图片检测 |
| FoundationPose | Pose6D 数据结构可用 | 安装官方仓库和权重后接 RGB-D |
| DepthAnything | 接口可用 | 下载 HF 权重后生成深度图/点云 |
| OpenVLA | stub 推理可用 | 需要 7B 权重和显存/量化方案 |

感知建议先做 YOLO：

```bash
http_proxy=http://127.0.0.1:7897 https_proxy=http://127.0.0.1:7897 conda run -n vla python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')"
```

然后：

```bash
conda run -n vla python 02_perception/yolo_detector.py --image your_image.jpg --output outputs/yolo_result.jpg
```

---

## 6. 可视化学习路线

可视化不是装饰，是面试表达能力。按下面顺序学。

### 6.1 Matplotlib：算法图和曲线

适用：

```text
FK/IK 轨迹、RRT 路径、训练 loss/reward、成功率曲线
```

练习：

```bash
conda run -n vla python 09_visualization/visualizer.py
```

输出：

```text
outputs/training_curves.png
outputs/trajectory.png
outputs/poses.png
```

你要掌握：

| 技能 | 文件 |
|------|------|
| 多曲线平滑 | `TrainingCurvePlotter` |
| 3D 轨迹 | `TrajectoryVisualizer` |
| 位姿坐标系 | `PoseVisualizer` |

### 6.2 MuJoCo Viewer：交互式理解机器人

适用：

```text
看关节、看相机、看物理接触、调录屏构图
```

命令：

```bash
conda run -n vla python scripts/simulate_kinematics.py --view
conda run -n vla python scripts/simulate_ik.py --view
conda run -n vla python 03_simulation/ur5e_interview_video_generator.py
```

要会操作：

| 操作 | 用途 |
|------|------|
| 鼠标左键拖动 | 旋转视角 |
| 鼠标右键拖动 | 平移视角 |
| 滚轮 | 缩放 |
| `TUNE_CAMERA` 模式 | 获取适合 PPT 的相机参数 |

### 6.3 OpenCV：视频写入和录屏素材

适用：

```text
仿真 rollout、检测框视频、PPT 循环动图素材
```

核心类：

```text
09_visualization/visualizer.py -> SimulationRecorder
```

输出路径建议统一：

```text
assets/                面试最终视频
outputs/               实验中间图表
outputs/verify_all/    自动验证产物
```

### 6.4 Open3D：点云和位姿

适用：

```text
DepthAnything 深度图 -> 点云
FoundationPose 6D 位姿 -> 坐标系显示
```

学习顺序：

1. 先用随机点云跑 `PointCloudVisualizer`。
2. 再用 DepthAnything 输出深度。
3. 最后把 RGB-D 反投影成点云，并叠加物体/末端坐标系。

---

## 7. 每个代码文件的学习方法

每学一个文件，按这个固定流程：

```text
1. 跑命令：先看能不能运行。
2. 看输入输出：打印 shape、单位、坐标系。
3. 找核心公式：例如 DH、DLS、RRT* rewire、PID。
4. 改一个参数：观察图或视频如何变化。
5. 写一句面试话术：把代码变成可讲的项目经验。
```

学习笔记模板：

```markdown
# Day X: 模块名

## 我跑了什么
命令：

产物：

## 我理解的核心公式/流程

## 我改了什么参数

## 面试 2 分钟讲法

## 还没解决的问题
```

---

## 8. 当前已确认状态

| 项 | 状态 |
|----|------|
| 全局验证 `scripts/verify_all.py` | 11 pass |
| 环境烟测 | 通过，CUDA 可用 |
| MuJoCo 基础 XML step | 通过 |
| PushT step | 通过 |
| UR5e 官方 MuJoCo FK | 通过 |
| 手写 FK/Jacobian | 通过，已修正雅可比轴取法 |
| 数值 IK | 通过，圆轨迹 50/50 |
| RRT/RRT* | 通过，生成 `outputs/rrt_planning.png` |
| PID/阻抗控制 | 通过，支持教学脚本接口 |
| 感知/VLA | 接口通过，权重待下载 |

---

## 9. 下一轮最值得做的 5 件事

1. 把 `outputs/ik_trajectory.png`、`outputs/rrt_planning.png`、`assets/ur5e_figure8_tracking.mp4` 放进 PPT 草稿。
2. 下载 YOLOv8n 权重，做一张真实图片检测结果。
3. 用 LeRobot PushT 数据跑一次 BC 小训练，生成 loss 曲线。
4. 对比 BC 和 ACT 的 action 输出形状，画一张“单步 vs 动作块”的示意图。
5. 整理 3 分钟项目讲稿：经典机器人基础 -> IL/RL -> VLA 接口 -> 可视化 Demo。
