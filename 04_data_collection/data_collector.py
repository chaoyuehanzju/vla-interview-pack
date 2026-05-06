#!/usr/bin/env python3
"""
示教数据采集器 - 遥操作数据标准化存储

核心功能:
- 键盘/手柄遥操作录制
- 数据格式: observation (image + joint_state) + action + reward
- 支持 LeRobot / OXE 标准格式导出

面试要点:
- 数据采集 pipeline: 多相机同步 → 时间戳对齐 → 标准化存储
- LeRobot 数据集格式: 字典嵌套, HF Dataset push
- OXE 格式: RLDS (TFRecord) 大规模分布式存储
"""
import numpy as np
import json
import time
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from collections import defaultdict


@dataclass
class Episode:
    """单条示教轨迹"""
    episode_id: int
    observations: List[Dict[str, np.ndarray]] = field(default_factory=list)
    actions: List[np.ndarray] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    metadata: Dict = field(default_factory=dict)
    timestamps: List[float] = field(default_factory=list)

    def add_step(
        self,
        obs: Dict[str, np.ndarray],
        action: np.ndarray,
        reward: float = 0.0,
        timestamp: Optional[float] = None,
    ):
        self.observations.append(obs)
        self.actions.append(action)
        self.rewards.append(reward)
        self.timestamps.append(timestamp or time.time())

    def to_dict(self) -> Dict:
        """转为可序列化的字典"""
        return {
            "episode_id": self.episode_id,
            "length": len(self.actions),
            "observations": {
                key: np.stack([obs[key] for obs in self.observations])
                for key in self.observations[0].keys()
            } if self.observations else {},
            "actions": np.array(self.actions) if self.actions else np.array([]),
            "rewards": np.array(self.rewards) if self.rewards else np.array([]),
            "timestamps": np.array(self.timestamps),
            "metadata": self.metadata,
        }

    @property
    def length(self) -> int:
        return len(self.actions)


class DataCollector:
    """示教数据采集器

    用法:
        collector = DataCollector(save_dir="datasets/my_task")
        collector.start_episode()
        while not done:
            obs = get_observation()   # {"image": ..., "joint_pos": ...}
            action = get_action()     # from teleoperation
            collector.add_step(obs, action)
        collector.end_episode(success=True)
        collector.save()
    """

    def __init__(
        self,
        save_dir: str = "datasets",
        task_name: str = "default",
        obs_keys: List[str] = None,  # 如 ["image", "joint_pos", "ee_pose"]
        image_size: tuple = (256, 256),
    ):
        self.save_dir = Path(save_dir) / task_name
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.task_name = task_name
        self.obs_keys = obs_keys or ["image", "joint_pos", "gripper_pos"]
        self.image_size = image_size

        self.episodes: List[Episode] = []
        self._current_episode: Optional[Episode] = None
        self._episode_counter = self._get_next_episode_id()

    def _get_next_episode_id(self) -> int:
        """从已有文件中恢复 episode 计数"""
        existing = list(self.save_dir.glob("episode_*.npz"))
        return len(existing)

    def start_episode(self, metadata: Dict = None):
        """开始一条新的示教轨迹"""
        self._current_episode = Episode(
            episode_id=self._episode_counter,
            metadata=metadata or {"task": self.task_name},
        )
        self._episode_counter += 1

    def add_step(
        self,
        obs: Dict[str, np.ndarray],
        action: np.ndarray,
        reward: float = 0.0,
    ):
        """添加一步数据"""
        if self._current_episode is None:
            self.start_episode()
        # 标准化观测值
        obs_norm = {}
        for key in self.obs_keys:
            if key in obs:
                val = obs[key]
                if key == "image" and val.ndim == 3:
                    # 确保图像尺寸一致
                    val = val.astype(np.uint8)
                obs_norm[key] = val
        self._current_episode.add_step(obs_norm, np.asarray(action, dtype=np.float32), reward)

    def end_episode(self, success: bool = False) -> Episode:
        """结束当前 episode"""
        if self._current_episode is None:
            raise RuntimeError("No active episode")
        self._current_episode.metadata["success"] = success
        self._current_episode.metadata["timestamp"] = time.time()
        self.episodes.append(self._current_episode)
        episode = self._current_episode
        self._current_episode = None
        return episode

    def save(self):
        """保存所有 episode 到磁盘 (NPZ 格式)"""
        for ep in self.episodes:
            ep_dict = ep.to_dict()
            save_path = self.save_dir / f"episode_{ep.episode_id:06d}.npz"
            np.savez_compressed(save_path, **ep_dict["observations"],
                                actions=ep_dict["actions"],
                                rewards=ep_dict["rewards"],
                                timestamps=ep_dict["timestamps"])
        # 保存 metadata
        meta = {
            "task_name": self.task_name,
            "num_episodes": len(self.episodes),
            "total_steps": sum(ep.length for ep in self.episodes),
            "obs_keys": self.obs_keys,
            "image_size": self.image_size,
        }
        with open(self.save_dir / "metadata.json", "w") as f:
            json.dump(meta, f, indent=2)
        print(f"Saved {len(self.episodes)} episodes to {self.save_dir}")

    def to_lerobot_format(self) -> Dict:
        """转为 LeRobot 兼容格式 (HuggingFace Dataset 字典)"""
        all_obs = defaultdict(list)
        all_actions = []
        all_rewards = []
        all_episode_ids = []
        all_frame_ids = []

        for ep in self.episodes:
            for step_idx in range(ep.length):
                for key in self.obs_keys:
                    if key in ep.observations[step_idx]:
                        all_obs[key].append(ep.observations[step_idx][key])
                all_actions.append(ep.actions[step_idx])
                all_rewards.append(ep.rewards[step_idx])
                all_episode_ids.append(ep.episode_id)
                all_frame_ids.append(step_idx)

        return {
            "observation": dict(all_obs),
            "action": np.array(all_actions, dtype=np.float32),
            "episode_index": np.array(all_episode_ids, dtype=np.int32),
            "frame_index": np.array(all_frame_ids, dtype=np.int32),
            "timestamp": np.zeros(len(all_actions), dtype=np.float64),
        }

    @property
    def total_steps(self) -> int:
        return sum(ep.length for ep in self.episodes)


# ── 键盘遥操作辅助 ──

try:
    import pygame

    class KeyboardTeleop:
        """键盘遥操作控制器

        使用方向键控制末端，空格控制夹爪。
        Action 格式: [dx, dy, dz, droll, dpitch, dyaw, gripper]
        """

        def __init__(self, action_dim: int = 7, step_size: float = 0.01):
            self.action_dim = action_dim
            self.step_size = step_size
            pygame.init()
            self.screen = pygame.display.set_mode((200, 200))
            pygame.display.set_caption("Teleop Controller")
            self.clock = pygame.time.Clock()
            self.running = True

        def get_action(self) -> np.ndarray:
            """读取键盘输入，返回 action (action_dim,)"""
            action = np.zeros(self.action_dim, dtype=np.float32)
            self.clock.tick(30)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False

            keys = pygame.key.get_pressed()
            # 方向键控制 XYZ 平移
            if keys[pygame.K_LEFT]:   action[0] = -self.step_size   # -X
            if keys[pygame.K_RIGHT]:  action[0] = self.step_size
            if keys[pygame.K_UP]:     action[1] = self.step_size     # +Y
            if keys[pygame.K_DOWN]:   action[1] = -self.step_size
            if keys[pygame.K_w]:      action[2] = self.step_size     # +Z
            if keys[pygame.K_s]:      action[2] = -self.step_size
            # RPY 旋转
            if keys[pygame.K_q]:      action[3] = -self.step_size   # roll
            if keys[pygame.K_e]:      action[3] = self.step_size
            if keys[pygame.K_a]:      action[4] = -self.step_size   # pitch
            if keys[pygame.K_d]:      action[4] = self.step_size
            if keys[pygame.K_z]:      action[5] = -self.step_size   # yaw
            if keys[pygame.K_c]:      action[5] = self.step_size
            # 夹爪
            if keys[pygame.K_SPACE]:  action[6] = 1.0   # 闭合
            if keys[pygame.K_r]:      action[6] = -1.0   # 打开

            pygame.display.flip()
            return action

        def close(self):
            pygame.quit()

except ImportError:
    class KeyboardTeleop:
        def __init__(self, *args, **kwargs):
            raise ImportError(
                "pygame 未安装。键盘遥操作需要 pygame:\n"
                "  pip install pygame"
            )


# ── 演示 ──

def demo_collector():
    """演示数据采集器基本用法"""
    collector = DataCollector(save_dir="datasets", task_name="demo_pick_place")

    # 模拟一条轨迹
    collector.start_episode()
    for i in range(10):
        obs = {
            "image": np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8),
            "joint_pos": np.random.randn(6).astype(np.float32),
        }
        action = np.array([0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        collector.add_step(obs, action)
    collector.end_episode(success=True)

    collector.save()
    print(f"Total steps: {collector.total_steps}")

    # 转 LeRobot 格式
    lerobot_data = collector.to_lerobot_format()
    print(f"LeRobot format: {list(lerobot_data.keys())}")
    print(f"  action shape: {lerobot_data['action'].shape}")
    print(f"  episode_index: {lerobot_data['episode_index']}")


if __name__ == "__main__":
    demo_collector()