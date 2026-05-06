"""
Behavioral Cloning (BC) 行为克隆训练器
监督学习：最小化预测动作与专家动作的 MSE 损失
"""
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from .lerobot_dataset import LeRobotDataset, create_dataloader


class BCPolicy(nn.Module):
    """BC 策略网络：MLP 编码器"""
    def __init__(
        self,
        obs_dim: int = None,
        act_dim: int = None,
        hidden: int = 256,
        input_dim: int = None,
        output_dim: int = None,
    ):
        super().__init__()
        obs_dim = obs_dim if obs_dim is not None else input_dim
        act_dim = act_dim if act_dim is not None else output_dim
        if obs_dim is None or act_dim is None:
            raise ValueError("BCPolicy 需要 obs_dim/act_dim 或 input_dim/output_dim")
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, act_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def train_bc(
    dataset_path: str = "lerobot/pusht",
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: str = "cuda",
    save_path: str = "checkpoints/bc_policy.pt",
):
    dataloader = create_dataloader(dataset_path, batch_size=batch_size)
    sample = next(iter(dataloader))
    obs_dim = sample["obs"].shape[-1]
    act_dim = sample["action"].shape[-1]

    model = BCPolicy(obs_dim, act_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch in dataloader:
            obs = batch["obs"].to(device, dtype=torch.float32)
            act = batch["action"].to(device, dtype=torch.float32)
            pred = model(obs)
            loss = criterion(pred, act)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), save_path)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.6f}")

    print(f"BC 训练完成！最佳 Loss: {best_loss:.6f}，模型保存在 {save_path}")


def main():
    parser = argparse.ArgumentParser(description="BC 行为克隆训练")
    parser.add_argument("--dataset_path", type=str, default="lerobot/pusht")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_path", type=str, default="checkpoints/bc_policy.pt")
    args = parser.parse_args()
    train_bc(**vars(args))


if __name__ == "__main__":
    main()
    main()
