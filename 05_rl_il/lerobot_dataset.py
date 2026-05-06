"""
LeRobot 数据集加载器
兼容 HuggingFace Datasets 格式的 LeRobot 数据集
支持读取 observation.state, action, episode_index 等字段
"""
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Tuple, Dict
import numpy as np
from pathlib import Path


class LeRobotDataset(Dataset):
    """LeRobot 数据集 PyTorch Dataset 封装

    支持 HuggingFace Hub 在线数据集（如 lerobot/pusht）或本地目录。

    典型数据字段:
        - observation.state:      (seq_len, state_dim)
        - action:                  (seq_len, action_dim)
        - episode_index:          (seq_len,)
        - timestamp:              (seq_len,)

    使用示例:
        >>> ds = LeRobotDataset("lerobot/pusht", split="train")
        >>> obs, act = ds[0]
    """

    def __init__(
        self,
        dataset_path: str = "lerobot/pusht",
        split: str = "train",
        episode_range: Optional[Tuple[int, int]] = None,
        normalize: bool = True,
        action_horizon: int = 1,
        use_cache: bool = True,
        repo_id: str = None,
        mock: bool = False,
    ):
        """
        Args:
            dataset_path: HuggingFace 数据集 ID 或本地路径
            split: 'train' | 'validation' | 'test'
            episode_range: 只使用指定范围的 episode (start, end)
            normalize: 是否对观测和动作做归一化
            action_horizon: 预测未来多少步 action (1=BC, N=ACT)
            use_cache: 是否使用 HuggingFace 缓存
            repo_id: 兼容旧脚本的 HuggingFace 数据集 ID 参数名
            mock: True 时跳过联网加载，直接生成模拟数据
        """
        if repo_id is not None:
            dataset_path = repo_id
        self.repo_id = dataset_path
        self.dataset_path = dataset_path
        self.action_horizon = action_horizon

        # 尝试加载 LeRobot 数据集
        if mock:
            self.dataset = self._create_mock_data()
        else:
            try:
                from datasets import load_dataset
                import lerobot
                self.dataset = load_dataset(
                    dataset_path, split=split, trust_remote_code=True,
                    cache_dir=None if use_cache else None,
                )
            except Exception as e:
                print(f"[WARNING] 无法加载 {dataset_path}: {e}")
                print("  将使用模拟数据。请安装: pip install datasets lerobot")
                self.dataset = self._create_mock_data()

        # 提取 episode 范围
        if episode_range is not None:
            start, end = episode_range
            # 根据 episode_index 筛选
            self.dataset = self.dataset.filter(
                lambda x: start <= x["episode_index"] <= end,
                batched=True,
            )

        # 计算统计量
        self.obs_mean = self.obs_std = self.act_mean = self.act_std = None
        if normalize and len(self.dataset) > 0:
            self._compute_stats()

    def _create_mock_data(self) -> dict:
        """创建模拟数据用于测试"""
        n_samples = 1000
        state_dim, action_dim = 6, 2
        return {
            "observation.state": np.random.randn(n_samples, state_dim).astype(np.float32),
            "action": np.random.randn(n_samples, action_dim).astype(np.float32),
            "episode_index": np.random.randint(0, 10, n_samples),
        }

    def _dataset_length(self) -> int:
        if isinstance(self.dataset, dict):
            return len(next(iter(self.dataset.values())))
        return len(self.dataset)

    def _get_raw_sample(self, idx: int) -> Dict:
        if isinstance(self.dataset, dict):
            return {key: value[idx] for key, value in self.dataset.items()}
        return self.dataset[idx]

    def _compute_stats(self):
        """计算数据集均值和标准差"""
        # 对于大数据集，采样计算
        dataset_len = self._dataset_length()
        n_samples = min(5000, dataset_len)
        indices = np.linspace(0, dataset_len - 1, n_samples, dtype=int)

        obs_list, act_list = [], []
        for idx in indices:
            sample = self._get_raw_sample(int(idx))
            obs_list.append(sample["observation.state"])
            act_list.append(sample["action"])

        obs = np.stack(obs_list)
        act = np.stack(act_list)

        self.obs_mean = obs.mean(axis=0)
        self.obs_std = obs.std(axis=0) + 1e-8
        self.act_mean = act.mean(axis=0)
        self.act_std = act.std(axis=0) + 1e-8

    def __len__(self) -> int:
        return max(0, self._dataset_length() - self.action_horizon)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """返回单个样本

        Returns:
            {
                "obs": torch.Tensor (obs_dim,),
                "action": torch.Tensor (action_horizon * act_dim,),
                "episode": torch.Tensor scalar,
            }
        """
        sample = self._get_raw_sample(idx)
        obs = torch.as_tensor(sample["observation.state"], dtype=torch.float32)
        act = torch.as_tensor(sample["action"], dtype=torch.float32)
        ep = torch.as_tensor(sample.get("episode_index", 0), dtype=torch.long)

        # 归一化
        if self.obs_mean is not None:
            obs = (obs - torch.as_tensor(self.obs_mean)) / torch.as_tensor(self.obs_std)
        if self.act_mean is not None:
            act = (act - torch.as_tensor(self.act_mean)) / torch.as_tensor(self.act_std)

        # 多步 action horizon
        if self.action_horizon > 1:
            actions = []
            for i in range(self.action_horizon):
                if idx + i < self._dataset_length():
                    a = self._get_raw_sample(idx + i)["action"]
                    if self.act_mean is not None:
                        a = (a - self.act_mean) / self.act_std
                    actions.append(torch.as_tensor(a, dtype=torch.float32))
                else:
                    actions.append(torch.zeros_like(act))
            act = torch.cat(actions, dim=-1)
        else:
            obs = obs.flatten()
            act = act.flatten()

        return {"obs": obs, "action": act, "episode": ep}


def create_dataloader(
    dataset_path: str = "lerobot/pusht",
    split: str = "train",
    batch_size: int = 64,
    action_horizon: int = 1,
    num_workers: int = 0,
    shuffle: bool = True,
) -> DataLoader:
    """一键创建 LeRobot DataLoader

    Args:
        dataset_path: LeRobot 数据集 ID
        split: 数据分割
        batch_size: 批量大小
        action_horizon: ACT 用 16-100，BC 用 1
        num_workers: 数据加载线程数
        shuffle: 是否打乱

    Returns:
        PyTorch DataLoader
    """
    ds = LeRobotDataset(
        dataset_path=dataset_path,
        split=split,
        action_horizon=action_horizon,
    )
    return DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=True,
    )


# 单元测试
if __name__ == "__main__":
    print("测试 LeRobot 数据集加载...")
    # 使用模拟数据（不联网）
    ds = LeRobotDataset(
        dataset_path="nonexistent/dataset",  # 触发 mock
        action_horizon=1,
    )
    print(f"样本数: {len(ds)}")
    sample = ds[0]
    print(f"obs shape: {sample['obs'].shape}")
    print(f"action shape: {sample['action'].shape}")

    # 测试 ACT 模式
    ds_act = LeRobotDataset(
        dataset_path="nonexistent/dataset",
        action_horizon=16,
    )
    sample_act = ds_act[0]
    print(f"\nACT 模式 (horizon=16):")
    print(f"action shape: {sample_act['action'].shape}")
    print("✅ 数据加载器测试通过")
