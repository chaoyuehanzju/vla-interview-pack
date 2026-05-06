# 具身智能面试常考知识点 速查表 (Cheat Sheet)

本文档整理了针对 **诺因智能、极佳视界、纬钛科技** 等具身智能岗位的核心考核点的话术。

## 📌 第一部分：控制与运动学 (01_kinematics & 04_control)

### 1. 正逆运动学 (Forward / Inverse Kinematics)
**话术框架**：
- **正运动学(FK)** 解决：给定关节角，求末端位姿（通常用标准 DH 或修正 MDH 参数法矩阵连乘）。
- **逆运动学(IK)** 解决：指定末端目标，求各关节怎么动。主要分为**解析解**（闭式解，极快，依赖特定构型如 spherical wrist）和**数值解**（如牛顿-拉夫逊法，利用雅可比伪逆迭代逼近）。
- **奇异点(Singularity)**：雅可比矩阵降秩（行列式为0）。机械臂到达边界或者轴线共线，此时某些方向丧失自由度，强行求逆会导致角速度无穷大。**解决**：阻尼最小二乘法 (Damped Least Squares) 加入微小阻尼。

### 2. 什么是阻抗控制？与 PID 区别？
**话术框架**：
- **PID 位控**：太钢。遇到物理接触不会退让，容易撞坏电机或损坏物品。
- **阻抗控制 (Impedance Control)**：在机械臂末端虚拟出一个**质量-弹簧-阻尼 (M-B-K)** 系统。当我们感受到外力时，机械臂按照设定的柔性参数产生相应的位移（或者反过来导纳控制：根据外力调整目标位置）。在擦桌子、装配等接触作业中必须依靠力控。

---

## 📌 第二部分：视觉感知系统 (02_perception)

### 1. 手眼标定 (Eye-in-Hand vs Eye-to-Hand)
**话术框架**：
- **目标**：求得相机坐标系到机械臂 Base 或 End-effector (末端) 坐标系的转换矩阵 `AX=XB`。
- **Eye-in-Hand (眼在手上)**：相机装在末端。相机与末端的相对位姿固定。
- **Eye-to-Hand (眼在手外)**：相机装在底座周围。相机与 Base 相对于位姿固定。
- **流程**：利用标定板（如棋盘格/Charuco），机械臂变动多个姿态，采集图像和当前运动学位姿，利用 Tsai-Lenz 等算法求解 `AX=XB`。

### 2. 抓取姿态生成 (Grasp Pose Generation)
我们在项目中使用的 6D 位姿或万能抓取算子架构：
- 我们使用 YOLOv8 先做 2D ROI 截图。
- 基于 FoundationPose / Contact-GraspNet 估算抓取点的 6D 位姿(Rotation+Translation)。
- 将像素坐标通过深度相机 (RealSense) 或 DepthAnythingV2 获取深度，经相机内参转换为世界 3D 坐标。

---

## 📌 第三部分：大模型与 VLA/Agent (06_vla)

### 1. VLA (Vision-Language-Action) 的本质是什么？
**话术框架**：
- VLA 就是将视觉(Vision)、文本(Language)和底层的物理动作(Action，转为 token) 输入同一个 Transformer/VLM 中。
- **RT-2 路线**：将连续关节动作离散化，变成文本词表的一部分（比如由原本 3.2 万词表扩大为 3.2+1 千）。把看图说话的任务变成了“看图接龙输出动作 token”。
- **OpenVLA 路线**：构建在 Llama / Prismatic VLMs 上，拥有 7B 级别参数，输出 action chunking 的 token，能完成 zero-shot 的泛化。

### 2. Sim-to-Real (仿真到现实) 如何跨越？
**话术框架**：
- **Domain Randomization (域随机化)**：在 Mujoco/Isaac 中随机扰动摩擦力、质量、光照、颜色，让策略在不确定性中训练出鲁棒性。
- **Data Aggregation / RL 微调**：使用真实世界收集到的十几个 demonstration，结合 Offline RL 或者直接对扩散策略进行微调。
- **视觉表示对齐**：使用在真实图片上预训练好大模型 (如 DINOv2 冻结特征权重)，作为 BC 网络的视觉骨干。