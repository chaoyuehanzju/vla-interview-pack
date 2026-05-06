"""Action Chunking Transformer (ACT) 训练器
预测未来动作序列减少误差累积 (Compounding Error)
论文: https://arxiv.org/abs/2304.13705
"""
import argparse
import torch
import torch.nn as nn
from pathlib import Path
from .lerobot_dataset import create_dataloader


class ACTPolicy(nn.Module):
    """ACT 策略网络：Transformer Encoder 预测动作序列"""

    def __init__(
        self,
        obs_dim: int = None,
        act_dim: int = None,
        chunk_size: int = 100,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 4,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
        input_dim: int = None,
        output_dim: int = None,
    ):
        """
        Args:
            obs_dim: 观测维度
            act_dim: 单步动作维度
            chunk_size: 预测未来多少步动作
            d_model: Transformer 嵌入维度
            n_heads: 多头注意力头数
            n_layers: Transformer 层数
            dim_feedforward: FFN 维度
            dropout: Dropout 率
        """
        super().__init__()
        obs_dim = obs_dim if obs_dim is not None else input_dim
        act_dim = act_dim if act_dim is not None else output_dim
        if obs_dim is None or act_dim is None:
            raise ValueError("ACTPolicy 需要 obs_dim/act_dim 或 input_dim/output_dim")
        self.chunk_size = chunk_size
        self.act_dim = act_dim
        self.d_model = d_model

        # 输入投影
        self.obs_proj = nn.Linear(obs_dim, d_model)

        # 位置编码 (learnable)
        self.pos_embed = nn.Parameter(torch.randn(1, chunk_size, d_model) * 0.02)

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # 输出头：输出 chunk_size * act_dim
        self.output_head = nn.Linear(d_model, act_dim)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs: (B, obs_dim)

        Returns:
            actions: (B, chunk_size, act_dim)
        """
        B = obs.shape[0]

        # 投影并扩展为序列
        x = self.obs_proj(obs)  # (B, d_model)
        x = x.unsqueeze(1).expand(-1, self.chunk_size, -1)  # (B, chunk_size, d_model)

        # 加位置编码
        x = x + self.pos_embed[:, : self.chunk_size, :]

        # Transformer
        x = self.encoder(x)  # (B, chunk_size, d_model)

        # 输出动作
        actions = self.output_head(x)  # (B, chunk_size, act_dim)
        return actions


def train_act(
    dataset_path: str = "lerobot/pusht",
    chunk_size: int = 100,
    epochs: int = 200,
    batch_size: int = 32,
    lr: float = 1e-4,
    device: str = "cuda",
    save_path: str = "checkpoints/act_policy.pt",
):
    dataloader = create_dataloader(
        dataset_path, batch_size=batch_size, action_horizon=chunk_size
    )
    sample = next(iter(dataloader))
    obs_dim, act_total = sample["obs"].shape[-1], sample["action"].shape[-1]
    act_dim = act_total // chunk_size

    model = ACTPolicy(obs_dim, act_dim, chunk_size=chunk_size).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.MSELoss()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch in dataloader:
            obs = batch["obs"].to(device)
            act_flat = batch["action"].to(device)
            act_chunk = act_flat.view(-1, chunk_size, act_dim)

            pred = model(obs)
            loss = criterion(pred, act_chunk)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), save_path)

        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.6f}")

    print(f"ACT 训练完成！最佳 Loss: {best_loss:.6f}，模型保存在 {save_path}")


def main():
    parser = argparse.ArgumentParser(description="ACT 训练")
    parser.add_argument("--dataset", type=str, default="lerobot/pusht")
    parser.add_argument("--chunk_size", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save", type=str, default="checkpoints/act_policy.pt")
    args = parser.parse_args()
    train_act(**vars(args))


if __name__ == "__main__":
    main()
