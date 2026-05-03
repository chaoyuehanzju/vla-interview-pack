# 🤖 VLA 学习与项目升级工作空间

> **目标岗位**: Embodied Agent Brain 算法研究员 / Agent 框架工程师
> **方向**: 具身智能 · 视觉-语言-动作(VLA)模型 · 模仿学习 · 机器人全栈控制

---

## 📊 个人项目矩阵

| # | 项目 | 技术栈 | 状态 | 面试权重 |
|---|------|--------|------|----------|
| 1 | 视触融合水果分拣系统 | 磁触觉+RGB-D+UR5+软体手+CNN-BiLSTM | ✅ 已发表 | ⭐⭐⭐⭐⭐ |
| 2 | 具身机械臂全栈控制 | URDF+IK+LLM+MCP+YOLO+遥操作+BC | 🔧 升级中 | ⭐⭐⭐⭐⭐ |
| 3 | GenkiBot/LeRobot 实验台 | ACT/Diffusion Policy/OpenVLA | 🔧 升级中 | ⭐⭐⭐⭐ |
| 4 | RAG+ReAct Agent 系统 | LangChain+FastAPI+Redis+向量库 | ✅ 已完成 | ⭐⭐⭐⭐ |
| 5 | UAV检测+SLAM喷药机器人 | PP-YOLO/Cartographer/ROS | ✅ 已完成 | ⭐⭐⭐ |

---

## 🗺️ 12 周学习路线图 (基于诺因智能 Agent×VLA 总纲)

```
周1-2  ██ 系统框架: Agent+VLM+Policy+Controller 架构 + LeRobot 搭建
周3-4  ██ 模仿学习: BC → ACT → Diffusion Policy 复现对比
周5-6  ██ 数据引擎: 示教采集标准化 + OXE/DROID/BridgeData 理解
周7-8  ██ VLA 基础: OpenVLA/Octo/RT-2 推理 + 微调实验
周9-10 ██ Agent Brain: MCP工具调用 + Planner+Policy 分层系统
周11-12██ 部署优化: Profiler+ONNX+量化 + 面试准备
```

## 🏗️ 项目目录结构

```
vla/
├── 01_kinematics/     # 正逆运动学、DH参数、雅可比求解
├── 02_perception/     # 相机模型、手眼标定、目标检测、深度估计
├── 03_planning/       # 路径规划(RRT/PRM)、轨迹规划、避障
├── 04_control/        # PID、阻抗控制、导纳控制、安全约束
├── 05_rl_il/          # BC/ACT/Diffusion Policy复现与对比
├── 06_vla/            # OpenVLA/Octo 推理、微调、分层Agent
├── scripts/           # 环境验证、数据工具、评估脚本
├── notes/             # 学习笔记、面试准备稿
├── datasets/          # 示教数据、标准化数据集
└── resources/         # 参考资料、论文、面试稿
```

## 🚀 快速开始

```bash
# 激活环境
conda activate vla

# 安装此项目的依赖
pip install -r requirements.txt

# 验证一切就绪
python scripts/verify_env.py

# 第一个实验：UR5 正运动学
python 01_kinematics/ur5_forward_kinematics.py
```

## 🔗 关键资料链接

| 类别 | 链接 |
|------|------|
| LeRobot | https://huggingface.co/docs/lerobot |
| ACT 论文 | https://arxiv.org/abs/2304.13705 |
| Diffusion Policy | https://diffusion-policy.cs.columbia.edu/ |
| OpenVLA | https://arxiv.org/abs/2406.09246 |
| OXE Dataset | https://robotics-transformer-x.github.io/ |
| MoveIt 2 | https://moveit.picknik.ai/ |
| Isaac Lab | https://isaac-sim.github.io/IsaacLab/ |
| MCP Protocol | https://modelcontextprotocol.io/ |