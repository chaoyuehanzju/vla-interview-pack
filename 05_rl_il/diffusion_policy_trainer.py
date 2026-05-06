"""
Diffusion Policy 训练器
使用 DDPM 扩散模型对动作分布建模，显式处理多模态动作
论文: https://arxiv.org/abs/2303.04137
"""
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from .lerobot_dataset import create_dataloader


class SinusoidalPosEmb(nn.Module):
    """扩散步数位置编码"""
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half_dim = self.dim // 2
        emb = torch.log(torch.tensor(10000.0, device=device)) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)
        return emb


class DiffusionPolicy(nn.Module):
    """Diffusion Policy 网络：UNet-style 条件去噪器"""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        action_horizon: int = 16,
        hidden: int = 512,
        diffusion_steps: int = 100,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
    ):
        """
        Args:
            obs_dim: 观测维度
            act_dim: 单步动作维度
            action_horizon: 预测动作序列长度
            hidden: 隐藏层维度
            diffusion_steps: 扩散步数 T
            beta_start: 噪声调度起始值
            beta_end: 噪声调度终止值
        """
        super().__init__()
        self.act_dim = act_dim
        self.action_horizon = action_horizon
        self.diffusion_steps = diffusion_steps

        # 噪声调度 (linear schedule)
        self.betas = torch.linspace(beta_start, beta_end, diffusion_steps)
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)

        # 时间嵌入
        self.time_emb = nn.Sequential(
            SinusoidalPosEmb(hidden),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )

        # 条件编码器 (观测 → 隐藏)
        self.obs_encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )

        # UNet-like 去噪网络
        act_in = act_dim * action_horizon
        self.net = nn.Sequential(
            nn.Linear(act_in + hidden + hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, act_in),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """预测噪声

        Args:
            x: (B, action_horizon * act_dim) 带噪声动作序列
            t: (B,) 扩散步数
            obs: (B, obs_dim) 观测条件

        Returns:
            noise: (B, action_horizon * act_dim) 预测的噪声
        """
        # 时间嵌入
        t_emb = self.time_emb(t.float() / self.diffusion_steps)
        # 观测编码
        obs_emb = self.obs_encoder(obs)
        # 拼接并去噪
        inp = torch.cat([x, t_emb, obs_emb], dim=-1)
        return self.net(inp)

    def _extract(self, arr: torch.Tensor, timesteps: torch.Tensor, ndim: int):
        """从 1D 数组按时间步提取值并 reshape"""
        res = arr.to(timesteps.device)[timesteps]
        return res.view(*([-1] + [1] * (ndim - 1)))

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor = None) -> torch.Tensor:
        """前向扩散: x0 → xt"""
        if noise is None:
            noise = torch.randn_like(x0)
        sqrt_alpha = self._extract(self.sqrt_alphas_cumprod, t, x0.dim())
        sqrt_one_minus_alpha = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x0.dim())
        return sqrt_alpha * x0 + sqrt_one_minus_alpha * noise

    def p_sample(self, x: torch.Tensor, t: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        """单步反向去噪: xt → xt-1"""
        beta = self._extract(self.betas, t, x.dim())
        alpha = self._extract(self.alphas, t, x.dim())
        alpha_cumprod = self._extract(self.alphas_cumprod, t, x.dim())
        sqrt_one_minus_alpha_cumprod = self._extract(self.sqrt_one_minus_alphas_cumprod, t, x.dim())

        # 预测噪声
        noise_pred = self.forward(x, t, obs)
        # 估计 x0
        x0_pred = (x - sqrt_one_minus_alpha_cumprod * noise_pred) / torch.sqrt(alpha_cumprod)

        # 方向指向 x0
        if t.min() > 0:
            noise = torch.randn_like(x)
            return torch.sqrt(alpha) * x0_pred + torch.sqrt(1 - alpha) * noise
        else:
            return x0_pred

    @torch.no_grad()
    def sample(self, obs: torch.Tensor) -> torch.Tensor:
        """从噪声生成动作序列 (DDPM 采样)

        Args:
            obs: (B, obs_dim)

        Returns:
            actions: (B, action_horizon, act_dim)
        """
        B = obs.shape[0]
        act_shape = (B, self.action_horizon * self.act_dim)
        x = torch.randn(act_shape, device=obs.device)

        for step in reversed(range(self.diffusion_steps)):
            t = torch.full((B,), step, device=obs.device, dtype=torch.long)
            x = self.p_sample(x, t, obs)

        return x.view(B, self.action_horizon, self.act_dim)


def train_diffusion_policy(
    dataset_path: str = "lerobot/pusht",
    action_horizon: int = 16,
    diffusion_steps: int = 100,
    epochs: int = 500,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: str = "cuda",
    save_path: str = "checkpoints/diffusion_policy.pt",
):
    dataloader = create_dataloader(
        dataset_path, batch_size=batch_size, action_horizon=action_horizon
    )
    sample = next(iter(dataloader))
    obs_dim = sample["obs"].shape[-1]
    act_total = sample["action"].shape[-1]
    act_dim = act_total // action_horizon

    model = DiffusionPolicy(
        obs_dim=obs_dim,
        act_dim=act_dim,
        action_horizon=action_horizon,
        diffusion_steps=diffusion_steps,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch in dataloader:
            obs = batch["obs"].to(device)
            act_flat = batch["action"].to(device)
            B = act_flat.shape[0]

            # 随机采样扩散步数
            t = torch.randint(0, diffusion_steps, (B,), device=device)
            # 前向扩散加噪
            noise = torch.randn_like(act_flat)
            noisy_act = model.q_sample(act_flat, t, noise)
            # 预测噪声
            noise_pred = model(noisy_act, t, obs)
            loss = criterion(noise_pred, noise)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), save_path)

        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.6f}")

    print(f"Diffusion Policy 训练完成！最佳 Loss: {best_loss:.6f}，模型保存在 {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Diffusion Policy 训练")
    parser.add_argument("--dataset", type=str, default="lerobot/pusht")
    parser.add_argument("--action_horizon", type=int, default=16)
    parser.add_argument("--diffusion_steps", type=int, default=100)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save", type=str, default="checkpoints/diffusion_policy.pt")
    args = parser.parse_args()
    train_diffusion_policy(**vars(args))


if __name__ == "__main__":
    main()