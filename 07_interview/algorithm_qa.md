# 机器人算法面试经典问题集

> 覆盖: 运动学、控制、感知、规划、RL/IL、VLA 六大模块

---

## 1. 运动学 (Kinematics)

### Q1: 正运动学 (FK) 和逆运动学 (IK) 的区别？
- **FK**: 给定关节角 → 计算末端位姿 (确定唯一解)
- **IK**: 给定末端位姿 → 求解关节角 (可能多解/无解/无穷解)
- **解法**: 解析解 (Pieper准则) vs 数值解 (Newton-Raphson, Jacobian pseudoinverse)

### Q2: DH 参数的作用？标准 DH 和修正 DH 的区别？
- DH: 4参数描述相邻连杆关系 (θ, d, a, α)
- Standard DH: 坐标系在连杆末端; Modified DH: 坐标系在连杆始端
- 实际应用: UR5 常用 modified DH

### Q3: 雅可比矩阵的物理意义？
- **几何雅可比 Jg**: 关节速度 → 末端线速度/角速度
- **分析雅可比 Ja**: 关节速度 → 末端位姿导数
- **奇异性**: det(J) ≈ 0 时无法求逆 → 阻尼最小二乘

### Q4: 四元数 vs 欧拉角？
- 欧拉角: 直观但万向节锁死
- 四元数: 无奇异性，插值方便 (SLERP)
- 旋转矩阵: 9参数冗余，用于变换

---

## 2. 感知 (Perception)

### Q5: YOLO 的核心思想？
- 单阶段检测: 将检测视为回归问题
- 网络划分 S×S 网格 → 每个格子预测 B 个 bbox + 置信度 + 类别
- 损失: 位置损失 + 置信度损失 + 分类损失 (加权组合)
- YOLOv8: anchor-free, decoupled head, CIoU loss

### Q6: 6D 位姿估计主流方法？
- **传统**: PPF (点对特征), ICP 精配准
- **学习**: PoseCNN, PVN3D, GDR-Net
- **Foundation**: FoundationPose (unified model, RGB/RGBD)
- **关键**: 对称物体处理、遮挡鲁棒性

### Q7: 深度估计方法？
- **传统**: 双目立体匹配 (SGM), 结构光
- **单目**: DepthAnything, MiDaS, ZoeDepth
- **自监督**: MonoDepth2 (左右一致性)
- **metric vs relative**: metric 需要 scale 校准

### Q8: 相机标定参数？
- 内参 K: fx, fy, cx, cy, 畸变 (k1, k2, p1, p2)
- 外参 [R|t]: 相机在世界坐标系中的位姿
- 手眼标定: AX = XB (Tsai-Lenz 方法)

---

## 3. 规划 (Planning)

### Q9: RRT vs PRM 的区别？
- **PRM**: 先建图(学习阶段) → 再查询 (多查询规划)
- **RRT**: 在线采样扩展 (单查询规划)
- **RRT***: 渐进最优 (加 rewiring)
- **RRT-Connect**: 双向扩展，收敛更快

### Q10: 路径规划 vs 轨迹规划？
- 路径: 构型空间中的几何曲线 (无时间)
- 轨迹: 路径 + 时间参数化 (含速度/加速度)
- 轨迹生成: 三次/五次多项式, B-spline, TOPP

### Q11: A* 与 Dijkstra 的区别？
- Dijkstra: 无启发式，保证最优但慢
- A*: f(n) = g(n) + h(n)，启发式加速
- 一致性条件 h(n) ≤ c(n,n') + h(n') → 保证最优

---

## 4. 控制 (Control)

### Q12: PID 三项的作用？
- **P (比例)**: 减小当前误差 (响应速度)
- **I (积分)**: 消除稳态误差 (可能过冲)
- **D (微分)**: 预测未来趋势，抑制振荡
- 调参: Ziegler-Nichols, Cohen-Coon, 手动试凑

### Q13: 阻抗控制 vs 导纳控制？
- **阻抗控制 Z(s) = F/ẋ**: 输入力 → 输出位移修正
  - 适合低刚度环境 (如协作)
- **导纳控制 Y(s) = ẋ/F**: 输入位移 → 输出力
  - 适合高刚度环境 (如精密装配)
- 物理等价，因果方向不同

### Q14: 力控与位置控制的混合？
- Hybrid Force/Position Control: 不同方向不同模式
- 选择矩阵 S: 位置控制方向=1, 力控方向=0
- 应用: 打磨 (法向力控 + 切向位置控)

### Q15: 什么是 passivity (无源性)？
- 系统不产生能量: ∫ F·v dt ≥ -E(0)
- 保证与任意无源环境交互稳定
- 时域无源性观测器 (PO) / 频域无源性控制器 (PC)

---

## 5. 强化学习与模仿学习

### Q16: BC (Behavior Cloning) 的问题？
- **分布漂移 (Distribution Shift)**: 累积误差导致 OOD
- **因果混淆 (Causal Confusion)**: 学习到虚假相关
- **多模态**: 平均动作可能不可行
- **改进**: DAGGER, IBC, Diffusion Policy

### Q17: ACT (Action Chunking Transformer) 的核心创新？
- **Chunking**: 预测未来 K 步动作 (而非单步)
- **CVAE**: 学习动作隐空间, 生成式模型
- **Temporal Ensemble**: 重叠窗口平滑
- 优势: 解决分布漂移、处理多模态

### Q18: Diffusion Policy 为什么适合机器人？
- 表达多模态分布 (不限于单峰高斯)
- 稳定训练 (无 min-max game)
- 高维输出能力 (chunk prediction)
- 与位置控制 (position control) 天然匹配

### Q19: PPO vs SAC 的选择？
- **PPO (on-policy)**: 稳定、易于调参、需要大量样本
- **SAC (off-policy)**: 样本效率高、自动调熵
- 机器人: SAC 离线数据利用更好
- PPO + 仿真并行 (Isaac Gym) 很高效

### Q20: Sim-to-Real Transfer 方法？
- **Domain Randomization**: 纹理/光照/物理参数随机化
- **Domain Adaptation**: 特征对齐 (GAN, gradient reversal)
- **System Identification**: 精确标定仿真参数
- **Teacher-Student**: 仿真教师 → 真实学生蒸馏

---

## 6. VLA (Vision-Language-Action)

### Q21: VLA 与传统 Policy 的核心区别？
- 传统: 固定任务, 无语言理解, 视觉→动作
- VLA: 多任务泛化, 自然语言指令, 图像+文本→动作
- 能力: zero-shot 任务迁移, 语义推理

### Q22: OpenVLA 的架构？
- Backbone: Prismatic VLM (SigLIP + DinoV2 视觉编码器)
- 7B LLM: 融合视觉+语言特征
- Action Head: MLP decoder → 7-DoF 绝对动作
- 训练: 970k OXE 轨迹微调

### Q23: RT-2 的核心思想？
- 将动作 token 化 (离散化 6-DoF → 256 bins)
- Co-fine-tune: 视觉-语言任务 + 机器人动作
- 涌现能力: 语义理解 → 符号操作，思维链推理

### Q24: VLA 的部署挑战？
- 推理延迟: 7B VLM ~100-200ms (需优化)
- 显存: 14-28GB (量化降低)
- 实时性: 异步执行 (高频 policy + 低频 VLM replanning)
- 安全: 动作滤波、碰撞检测

---

## 7. 系统设计

### Q25: 设计一个机器人抓取系统？
```
视觉感知 → 物体检测/分割 → 6D位姿估计 → 抓取规划 → 运动规划 → 力控执行
         → 异常检测 → 策略恢复 → 任务完成判断
```

### Q26: 多传感器融合方案？
- 相机 + 力觉: 视觉引导 + 力控精细调整
- 相机 + 触觉: GelSight 检测滑动/纹理
- 相机 + LiDAR: 室外导航 + 精密操作
- 融合框架: EKF, UKF, 因子图优化 (GTSAM)

### Q27: 大规模数据收集策略？
- 遥操作 (人手示范) → 高质量、昂贵
- 仿真生成 (自动标注) → 大量、domain gap
- 自监督 (play data) → 多样性好、无标签
- 混合: LeRobot 数据 + OXE 开放数据

---

## 快速自查清单

| 模块 | 必会算法 | 关键词 |
|------|---------|--------|
| 运动学 | FK/IK, DH参数, Jacobian | 正/逆运动学，奇异性 |
| 感知 | YOLO, ICP, DepthAnything | 检测/分割/位姿/深度 |
| 规划 | RRT*/PRM, A*, Trajectory | 采样/搜索/轨迹优化 |
| 控制 | PID, Impedance/Admittance | 伺服/力控/柔顺 |
| RL/IL | PPO, SAC, BC, ACT, Diffusion | 策略/值函数/离线 |
| VLA | OpenVLA, RT-2, Octo | 视觉语言动作/多任务 |