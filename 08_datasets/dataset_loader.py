#!/usr/bin/env python3
"""
数据集加载器 - 管理各类开源机器人数据集

支持:
- OXE (Open X-Embodiment): RLDS / TFRecord
- LeRobot: HuggingFace Datasets
- RoboNet / BridgeData: 自定义格式

面试要点:
- RLDS: TensorFlow 生态，支持分布式读取
- HuggingFace Datasets: 易于使用，支持 streaming
- 数据格式标准化: 观测-动作对，episode 组织
"""

import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Iterator
from dataclasses import dataclass
from collections import defaultdict


@dataclass
class TrajectorySample:
    """标准化轨迹样本"""
    observation: Dict[str, np.ndarray]
    action: np.ndarray
    reward: float
    done: bool
    info: Dict


class DatasetLoader:
    """统一数据集加载接口

    Usage:
        loader = LeRobotLoader("lerobot/pusht")
        for episode in loader.iter_episodes():
            for obs, act in episode:
                train(obs, act)
    """

    def __init__(self, dataset_name: str, split: str = "train"):
        self.dataset_name = dataset_name
        self.split = split
        self.dataset = None

    def load(self):
        raise NotImplementedError

    def iter_episodes(self) -> Iterator[List[Tuple[Dict, np.ndarray]]]:
        raise NotImplementedError

    def get_episode(self, episode_id: int) -> List[Tuple[Dict, np.ndarray]]:
        raise NotImplementedError

    @property
    def num_episodes(self) -> int:
        raise NotImplementedError

    @property
    def total_steps(self) -> int:
        raise NotImplementedError


class LeRobotLoader(DatasetLoader):
    """LeRobot 数据集加载器

    加载 HuggingFace Datasets 格式的 LeRobot 数据。
    """

    def __init__(self, dataset_name: str, split: str = "train"):
        super().__init__(dataset_name, split)

    def load(self):
        """加载 LeRobot 数据集 (需要 huggingface_datasets)"""
        try:
            from datasets import load_dataset
            self.dataset = load_dataset(self.dataset_name, split=self.split)
            print(f"Loaded {self.dataset_name} ({len(self.dataset)} steps)")

            # 构建 episode 索引
            self._build_episode_index()
        except ImportError:
            print("⚠ datasets 库未安装，使用 mock 模式")
            print("  pip install datasets")
            self._mock_data()

    def _build_episode_index(self):
        """构建 episode 起止索引"""
        self.episodes = defaultdict(list)
        for i, episode_id in enumerate(self.dataset["episode_index"]):
            self.episodes[episode_id].append(i)

    @property
    def num_episodes(self) -> int:
        return len(self.episodes) if self.dataset else 0

    @property
    def total_steps(self) -> int:
        return len(self.dataset) if self.dataset else 0

    def iter_episodes(self):
        if self.dataset is None:
            self.load()
        for ep_id in sorted(self.episodes.keys()):
            indices = self.episodes[ep_id]
            episode = []
            for i in indices:
                obs = {k: self.dataset[i][k]
                       for k in self.dataset.features
                       if k.startswith("observation")}
                action = self.dataset[i]["action"]
                episode.append((obs, action))
            yield episode

    def get_episode(self, episode_id: int):
        if self.dataset is None:
            self.load()
        indices = self.episodes.get(episode_id, [])
        return [
            ({k: self.dataset[i][k] for k in self.dataset.features if k.startswith("observation")},
             self.dataset[i]["action"])
            for i in indices
        ]

    def _mock_data(self):
        """生成 mock 数据用于测试"""
        self.dataset = {
            "observation.state": [np.random.randn(6) for _ in range(100)],
            "action": [np.random.randn(2) for _ in range(100)],
            "episode_index": [i // 20 for i in range(100)],
            "frame_index": [i % 20 for i in range(100)],
        }
        self._build_episode_index()
        print("  (mock dataset with 5 episodes, 20 steps each)")


class OXEDatasetLoader(DatasetLoader):
    """OXE (Open X-Embodiment) 数据集加载器

    OXE 数据集使用 RLDS (TFRecord) 格式存储。
    需要安装 tensorflow_datasets 和 tensorflow。
    """

    def __init__(self, dataset_name: str = "fractal20220817_data", split: str = "train"):
        super().__init__(dataset_name, split)

    def load(self):
        """加载 OXE 数据集"""
        try:
            import tensorflow_datasets as tfds
            import tensorflow as tf

            builder = tfds.builder(self.dataset_name)
            builder.download_and_prepare()
            self.dataset = builder.as_dataset(split=self.split)

            # 获取各 episode
            self.episodes = list(self.dataset)
            print(f"Loaded {self.dataset_name}: {len(self.episodes)} episodes")

        except ImportError:
            print("⚠ tensorflow_datasets 未安装")
            print("  pip install tensorflow tensorflow_datasets")
            self._mock_data()

    def iter_episodes(self):
        if self.dataset is None:
            self.load()
        for episode in self.episodes:
            steps = []
            for step in episode["steps"]:
                obs = {
                    "image": step["observation"]["image"].numpy()
                    if "image" in step["observation"] else None,
                    "state": step["observation"]["state"].numpy()
                    if "state" in step["observation"] else None,
                }
                action = step["action"].numpy()
                steps.append((obs, action))
            yield steps

    def _mock_data(self):
        self.episodes = []
        for ep in range(3):
            episode = {
                "steps": [
                    {
                        "observation": {
                            "image": np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8),
                            "state": np.random.randn(7).astype(np.float32),
                        },
                        "action": np.random.randn(7).astype(np.float32),
                        "reward": np.float32(0.0),
                    }
                    for _ in range(15)
                ]
            }
            self.episodes.append(episode)
        print(f"  (mock OXE dataset with 3 episodes)")


class RoboNetLoader(DatasetLoader):
    """RoboNet 数据集加载器

    RoboNet: 大规模机器人交互视频数据集
    https://www.robonet.wiki/
    """

    def __init__(self, dataset_path: str = "datasets/robonet"):
        super().__init__("robonet")
        self.dataset_path = Path(dataset_path)

    def load(self):
        """RoboNet 使用自定义 TFRecord 格式"""
        import tensorflow as tf
        self.tfrecords = list(self.dataset_path.glob("*.tfrecord"))
        if self.tfrecords:
            self.dataset = tf.data.TFRecordDataset(self.tfrecords)
            print(f"Loaded RoboNet: {len(self.tfrecords)} files")
        else:
            print("⚠ RoboNet 数据未找到")
            self._mock_data()

    def _mock_data(self):
        self.tfrecords = []


# ── 数据集统计分析 ──

class DatasetStats:
    """数据集统计分析工具

    Usage:
        stats = DatasetStats(loader)
        stats.print_summary()
    """

    def __init__(self, loader: DatasetLoader):
        self.loader = loader
        self.loader.load()

    def compute_stats(self) -> Dict:
        """计算基本统计"""
        action_dims = set()
        episode_lengths = []
        total_steps = 0

        for episode in self.loader.iter_episodes():
            episode_lengths.append(len(episode))
            total_steps += len(episode)
            if episode:
                action_dims.add(len(episode[0][1]))

        return {
            "num_episodes": len(episode_lengths),
            "total_steps": total_steps,
            "avg_episode_length": np.mean(episode_lengths),
            "max_episode_length": max(episode_lengths) if episode_lengths else 0,
            "min_episode_length": min(episode_lengths) if episode_lengths else 0,
            "action_dim": list(action_dims),
        }

    def print_summary(self):
        stats = self.compute_stats()
        print(f"\n{'='*50}")
        print(f"Dataset: {self.loader.dataset_name}")
        print(f"{'='*50}")
        for k, v in stats.items():
            print(f"  {k}: {v}")
        print(f"{'='*50}\n")


# ── 数据增强/预处理 ──

class DataAugmentation:
    """机器人数据增强

    支持:
    - 颜色抖动 (亮度、对比度、饱和度)
    - 空间变换 (随机裁剪、翻转)
    - 噪声注入 (高斯噪声)
    """

    @staticmethod
    def color_jitter(image: np.ndarray, brightness: float = 0.1,
                     contrast: float = 0.1, saturation: float = 0.1) -> np.ndarray:
        """颜色抖动 - 适用于图像观测"""
        img = image.astype(np.float32) / 255.0
        # 亮度
        delta = np.random.uniform(-brightness, brightness)
        img = img + delta
        # 对比度
        factor = 1.0 + np.random.uniform(-contrast, contrast)
        mean = np.mean(img, axis=(0, 1), keepdims=True)
        img = mean + factor * (img - mean)
        # 饱和度 (仅 RGB)
        if img.shape[-1] == 3:
            gray = np.mean(img, axis=2, keepdims=True)
            sf = 1.0 + np.random.uniform(-saturation, saturation)
            img = gray + sf * (img - gray)
        img = np.clip(img, 0, 1)
        return (img * 255).astype(np.uint8)

    @staticmethod
    def add_gaussian_noise(state: np.ndarray, std: float = 0.01) -> np.ndarray:
        """高斯噪声 - 适用于关节/位姿观测"""
        noise = np.random.normal(0, std, state.shape)
        return state + noise

    @staticmethod
    def action_smoothing(actions: np.ndarray, window: int = 3) -> np.ndarray:
        """动作平滑 - 滑动平均"""
        if len(actions) < window:
            return actions
        from scipy.ndimage import uniform_filter1d
        return uniform_filter1d(actions, window, axis=0)


# ── 演示 ──

def demo_dataset():
    """演示数据加载"""
    print("=== LeRobot Dataset Demo ===")
    loader = LeRobotLoader("lerobot/pusht")
    loader.load()

    stats = DatasetStats(loader)
    stats.print_summary()

    # 取第一个 episode 前 3 步
    first_ep = loader.get_episode(0)
    for i, (obs, action) in enumerate(first_ep[:3]):
        print(f"  Step {i}: obs keys={list(obs.keys())}, action={np.round(action, 3)}")


if __name__ == "__main__":
    demo_dataset()