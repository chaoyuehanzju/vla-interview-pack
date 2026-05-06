# 强化学习与模仿学习 (RL & IL) 基础知识巩固

为了应对具身智能/物理机器人的算法面试，需要对 RL 和 IL 形成深刻的对比认知。

## 1. 模仿学习 (Imitation Learning, IL)

模仿学习的核心是**数据驱动**。通过专家（人类遥操作）提供状态(Observation)到动作(Action)的映射数据，AI 学习拟合这个分布。

### 1.1 行为克隆 (Behavioral Cloning, BC)
- **概念**：将 IL 视作纯粹的监督学习问题。网络输入图像/状态，输出关节力矩/位置。损失函数通常是 MSE (Mean Squared Error) 或 L1 Loss。
- **缺点（面试必考）**：**协变量偏移 (Covariate Shift)** /  compounding error。如果在专家数据中没有见过偏离轨迹的状态，一旦测试时稍微偏离，误差就会累积导致任务失败。
- **缓解方案**：DAgger（数据聚合），或者引入噪声数据（如 ACT/Diffusion policy 生成的多模态分布）增强鲁棒性。

### 1.2 ACT (Action Chunking with Transformers)
- **核心痛点**：人类操作存在多模态（同一个目标，左手抓和右手抓都可以），且长时间序列难以预测。传统 BC 容易输出均值导致动作卡顿。
- **ACT 创新**：引入 VAE 结构建模多模态潜变量 (Latent Variable) `z`，并使用 Transformer 同时预测**未来 k 步动作 (Action Chunking)**。时间重叠的块通过时序融合 (Temporal Ensembling) 变得异常平滑。

### 1.3 Diffusion Policy (扩散策略)
- **核心视角**：将动作生成变成一个逆扩散过程。从白噪声开始，逐渐去噪生成一段多步轨迹。
- **为什么强？**：Diffusion 本身对多模态拟合极好。并且在图像特征提取（ResNet/ConvNeXt 提取后拼接）下，抗扰动能力远超纯 MLP BC。
- **缺点**：推理速度慢（通常需要 DDIM 加速），不过通过 10-20 步去噪通常可满足 10Hz-20Hz 控制需求。

---

## 2. 强化学习 (Reinforcement Learning, RL)

通过与环境交互（Simulation）试错，最大化累计奖励。

### 2.1 PPO (Proximal Policy Optimization)
- **类别**：On-policy（在线策略），Actor-Critic 架构。
- **核心机制**：Clip（裁剪）机制。限制新策略更新幅度不能偏离老策略太多，防止训练崩塌（Monotonic Improvement）。
- **具身应用**：在 Isaac Gym / Isaac Lab 中，大规模并行环境下 PPO 效果极其稳定。四足狗（Unitree）主流闭环大多基于 PPO。

### 2.2 SAC (Soft Actor-Critic)
- **类别**：Off-policy（离线策略），最大化熵（Maximum Entropy RL）。
- **核心机制**：不仅追求奖励最大化，还要追求动作的随机性（Entropy）最高，使得策略具备极强的探索能力和鲁棒性。
- **具身应用**：适合数据利用率低的场景（Sample Efficient），可以重用 Replay Buffer 里的旧数据，常用于机械臂真机微调。

---

## 3. 面试黄金 QA
**Q: 如果真机机械臂抓取杯子总是失败，怎么排查是感知问题还是策略问题？**
A: 
1. 剥离感知：用真值（Ground Truth 坐标）或者 AprilTag 替代视觉模型，如果策略能抓到，就是感知模型（YOLO/Pose）误差大，存在 Sim-to-Real gap。
2. 剥离控制：冻结策略，直接用感知输出给预定义轨迹，如果不平滑，说明是末端阻抗控制/PID参数没调好。
3. 最终才是 IL/RL 网络调优（加数据、换 Diffusion Policy）。