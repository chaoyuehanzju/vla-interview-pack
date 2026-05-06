#!/usr/bin/env python3
"""
PushT 仿真环境封装
Diffusion Policy / ACT 的经典 2D 验证环境

PushT: 通过推杆控制 T 形块移动到目标位置
- 状态: 9 维 (T块位姿 + 推杆位姿)
- 动作: 2 维 (推杆目标位置 dx, dy)
- 奖励: 到达目标位置

依赖: gym-pusht, lerobot
"""
import gymnasium as gym
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict
from dataclasses import dataclass


@dataclass
class PushTConfig:
    """PushT 环境配置"""
    max_steps: int = 200
    success_threshold: float = 0.05  # 成功距离阈值 (归一化坐标)
    render_mode: str = "rgb_array"
    seed: Optional[int] = None


class PushTEnv:
    """PushT 环境封装，提供统一接口"""

    def __init__(self, config: PushTConfig = PushTConfig()):
        self.config = config
        self._env = None
        self._obs = None
        self._info = None

    def _ensure_env(self):
        if self._env is None:
            try:
                self._env = gym.make(
                    "gym_pusht/PushT-v0",
                    max_episode_steps=self.config.max_steps,
                    render_mode=self.config.render_mode,
                )
            except Exception:
                # fallback: try lerobot wrapper
                import gym_pusht
                self._env = gym.make(
                    "gym_pusht/PushT-v0",
                    max_episode_steps=self.config.max_steps,
                    render_mode=self.config.render_mode,
                )
            if self.config.seed is not None:
                self._obs, self._info = self._env.reset(seed=self.config.seed)
            else:
                self._obs, self._info = self._env.reset()

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, dict]:
        self._ensure_env()
        self._obs, self._info = self._env.reset(seed=seed)
        return self._obs, self._info

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """执行一步动作
        Returns: (obs, reward, terminated, truncated, info)
        """
        self._ensure_env()
        self._obs, reward, terminated, truncated, self._info = self._env.step(action)
        return self._obs, reward, terminated, truncated, self._info

    def render(self) -> np.ndarray:
        """返回 RGB 图像 (H, W, 3)"""
        self._ensure_env()
        return self._env.render()

    def get_state(self) -> np.ndarray:
        """获取当前状态向量 (9,)"""
        self._ensure_env()
        return np.array(self._obs, dtype=np.float32)

    def close(self):
        if self._env is not None:
            self._env.close()
            self._env = None

    @property
    def observation_space(self):
        self._ensure_env()
        return self._env.observation_space

    @property
    def action_space(self):
        self._ensure_env()
        return self._env.action_space

    def is_success(self) -> bool:
        """判断是否成功（T块到达目标）"""
        self._ensure_env()
        # PushT 的观测: [agent_pos(2), block_pos(2), block_angle(1), goal_pos(2), block_vel(2)]
        obs = self._obs
        if isinstance(obs, dict):
            agent_pos = obs["agent_pos"]  # (2,)
            goal_pos = obs["goal_pos"]    # (2,)
            block_pos = agent_pos  # 推杆位置近似块位置
        else:
            block_pos = obs[2:4]  # block_pos
            goal_pos = obs[5:7]   # goal_pos
        dist = np.linalg.norm(block_pos - goal_pos)
        return dist < self.config.success_threshold

    def collect_episode(
        self, policy_fn, max_steps: Optional[int] = None
    ) -> Dict[str, np.ndarray]:
        """收集一个 episode 的数据
        Args:
            policy_fn: callable(obs) -> action
            max_steps: 最大步数，默认使用 config
        Returns:
            {
                "observations": (T, obs_dim),
                "actions": (T, action_dim),
                "rewards": (T,),
                "success": bool,
                "episode_length": int,
            }
        """
        self._ensure_env()
        max_steps = max_steps or self.config.max_steps
        obs, _ = self.reset()

        observations = []
        actions = []
        rewards = []
        success = False

        for _ in range(max_steps):
            action = policy_fn(obs)
            obs_next, reward, terminated, truncated, info = self.step(action)

            observations.append(obs if isinstance(obs, np.ndarray) else np.array(list(obs.values())).flatten())
            actions.append(action)
            rewards.append(reward)

            obs = obs_next
            if terminated or truncated:
                success = self.is_success()
                break

        return {
            "observations": np.array(observations, dtype=np.float32),
            "actions": np.array(actions, dtype=np.float32),
            "rewards": np.array(rewards, dtype=np.float32),
            "success": success,
            "episode_length": len(observations),
        }


def benchmark_pusht():
    """快速基准测试：随机策略在 PushT 上的表现"""
    env = PushTEnv(PushTConfig(max_steps=100, seed=42))
    obs, _ = env.reset()

    total_reward = 0.0
    for step in range(100):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            break

    env.close()
    print(f"PushT 随机策略: {step+1} 步, 总奖励={total_reward:.2f}")
    return total_reward


if __name__ == "__main__":
    # 安装 gym-pusht
    try:
        import gym_pusht
    except ImportError:
        print("请先安装 gym-pusht:")
        print("  pip install gym-pusht")
        import sys
        sys.exit(1)

    benchmark_pusht()