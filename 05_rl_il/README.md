# 05 RL & IL 机器人学习算法模块

覆盖从 **模仿学习 (IL)** 到 **强化学习 (RL)** 的经典算法，适配 LeRobot 数据格式和 Mujoco/Isaac 仿真环境。

## 文件说明

| 文件 | 算法 | 类型 | 核心思想 |
|------|------|------|----------|
| `bc_trainer.py` | Behavioral Cloning | IL | 监督学习模仿专家动作 |
| `act_trainer.py` | Action Chunking Transformer | IL | 预测未来动作序列减少误差累积 |
| `diffusion_policy_trainer.py` | Diffusion Policy | IL | 用扩散模型建模动作分布 |
| `ppo_trainer.py` | PPO | RL (On-Policy) | 裁剪目标函数稳定策略更新 |
| `sac_trainer.py` | SAC | RL (Off-Policy) | 最大熵 RL + Actor-Critic |
| `lerobot_dataset.py` | LeRobot 数据加载 | Data | 统一读取 LeRobot/HuggingFace 数据集 |

## 快速开始

```bash
conda activate vla
cd 05_rl_il

# 行为克隆
python bc_trainer.py --dataset lerobot/pusht --epochs 100

# ACT 训练
python act_trainer.py --dataset lerobot/pusht --chunk_size 100 --epochs 200

# Diffusion Policy 训练
python diffusion_policy_trainer.py --dataset lerobot/pusht --diffusion_steps 100

# PPO 强化学习 (Mujoco)
python ppo_trainer.py --env Pusht-v1 --total_steps 1000000

# SAC 强化学习
python sac_trainer.py --env Pusht-v1 --total_steps 1000000
```

## LeRobot 数据格式

LeRobot 使用 HuggingFace Datasets 格式存储轨迹：
- 每条轨迹包含 `observation.state`, `action`, `episode_index` 等
- 可通过 `lerobot_dataset.py` 统一加载为 PyTorch Dataset

## 算法对比（面试用）

| 算法 | Compounding Error | 多模态动作 | 探索能力 | 样本效率 |
|------|:--:|:--:|:--:|:--:|
| BC | ❌ 严重 | ❌ | ❌ | ★★★★★ |
| ACT | ✅ 缓解 | ✅ 隐式 | ❌ | ★★★★☆ |
| Diffusion Policy | ✅ 极大缓解 | ✅ 显式 | ❌ | ★★★☆☆ |
| PPO | ✅ | ❌ | ✅ 在线 | ★★☆☆☆ |
| SAC | ✅ | ❌ | ✅ 离线 | ★★★☆☆ |

## 依赖

```bash
pip install torch gymnasium mujoco stable-baselines3 wandb