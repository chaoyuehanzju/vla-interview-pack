
# VLA 仿真学习环境 - 快速开始

> 环境：Ubuntu 22.04 / conda vla 环境 (Python 3.10) / conda browser-use 环境 (Python 3.12)

## 1. 环境总览

| 环境名 | Python | 用途 |
|--------|--------|------|
| `vla` | 3.10 | 主体：LeRobot、PyTorch、仿真器、所有算法 |
| `browser-use` | 3.12 | 独立：browser-use Web Agent (45k+ stars) |

激活方式：
```bash
conda activate vla          # 主体环境
conda activate browser-use  # Web Agent 环境
```

## 2. 仓库结构

```
~/projects/vla/
├── docs/                    # 📚 文档：操作教程 + 面试准备
├── scripts/                 # 🔧 环境检查/数据格式转换
├── repos/                   # 📦 克隆的仓库
│   ├── lerobot/             # HuggingFace LeRobot（pip 安装）
│   ├── act/                 # ACT: Action Chunking Transformers
│   └── diffusion_policy/    # Diffusion Policy (Columbia)
├── 01_kinematics/           # 正逆运动学 (UR5)
│   ├── ur5_forward_kinematics.py
│   └── ur5_inverse_kinematics.py
├── 02_perception/           # 感知模块
│   ├── yolo_detector.py      # YOLOv8 目标检测
│   ├── foundation_pose.py    # FoundationPose 6D 位姿
│   └── depth_anything.py     # DepthAnything V2 深度
├── 03_simulation/           # 仿真器集成
│   ├── isaac_lab_guide.md   # Isaac Lab 安装教程
│   ├── robosuite_guide.md   # robosuite 安装教程
│   └── mujoco_guide.md      # MuJoCo 教程
├── 04_data_collection/      # 数据采集
│   ├── teleop_keyboard.py   # 键盘遥操作
│   └── lerobot_converter.py # LeRobot 格式转换
├── 05_rl_il/                # 算法实现
│   ├── bc.py                # Behavior Cloning
│   ├── act.py               # ACT 算法
│   ├── diffusion_policy.py  # Diffusion Policy
│   ├── ppo.py               # PPO RL
│   └── sac.py               # SAC RL
├── 06_visualization/        # 可视化
│   ├── plot_trajectory.py   # 轨迹可视化
│   └── record_rollout.py    # 录制 rollout 视频
└── 07_interview/            # 面试准备
    ├── bc_interview.md
    ├── act_interview.md
    ├── diffusion_policy_interview.md
    └── rl_basics_interview.md
```

## 3. 第一次使用（5 分钟验证）

```bash
conda activate vla
cd ~/projects/vla

# 验证环境
python scripts/verify_env.py

# 测试运动学
python 01_kinematics/ur5_forward_kinematics.py

# 测试感知（需要摄像头或图片）
python 02_perception/yolo_detector.py --image test.jpg

# 查看算法
python 05_rl_il/bc.py --help
```

## 4. 网络问题解决（国内用户）

如果 GitHub 无法连接，使用以下方法：

```bash
# 方法1：codeload 下载 zip（已验证可用）
wget https://codeload.github.com/用户名/仓库/zip/refs/heads/main

# 方法2：设置 git 代理
git config --global http.proxy http://127.0.0.1:7890

# 方法3：使用 ghproxy 镜像
git clone https://ghproxy.net/https://github.com/xxx/yyy.git

# 方法4：pip 清华源（已配置）
pip install xxx -i https://pypi.tuna.tsinghua.edu.cn/simple
```

## 5. browser-use 快速使用

```bash
conda activate browser-use

# 启动 Web Agent
python -c "
from browser_use import Agent
from langchain_openai import ChatOpenAI
import asyncio

agent = Agent(
    task='Go to HuggingFace and find the LeRobot dataset',
    llm=ChatOpenAI(model='gpt-4'),
)
asyncio.run(agent.run())
"
```

## 6. 学习路线建议

### 初学者（第 1-2 周）
1. 运动学基础 → `01_kinematics/`
2. MuJoCo 仿真器 → `03_simulation/mujoco_guide.md`
3. Behavior Cloning → `05_rl_il/bc.py`

### 进阶（第 3-4 周）
4. ACT 算法原理 → 阅读 `repos/act/` 论文
5. Diffusion Policy → `repos/diffusion_policy/`
6. 数据采集 → `04_data_collection/`

### 深入（第 5-8 周）
7. Isaac Lab 安装 → `03_simulation/isaac_lab_guide.md`
8. PPO + SAC RL → `05_rl_il/ppo.py`
9. 面试准备 → `07_interview/`