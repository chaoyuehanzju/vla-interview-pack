"""SAC (Soft Actor-Critic) 训练器
Off-policy 最大熵 RL 算法，平衡探索与利用
论文: https://arxiv.org/abs/1801.01290
"""
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np
from pathlib import Path
from collections import deque
import random
import gymnasium as gym


class SACActor(nn.Module):
    """SAC Actor: 输出高斯分布均值和对数标准差"""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256,
                 log_std_min: float = -20, log_std_max: float = 2):
        super().__init__()
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.mean = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def forward(self, obs: torch.Tensor):
        x = self.net(obs)
        mean = self.mean(x)
        log_std = self.log_std(x)
        log_std = torch.clamp(log_std, self.log_std_min, self.log_std_max)
        return mean, log_std

    def sample(self, obs: torch.Tensor):
        mean, log_std = self.forward(obs)
        std = log_std.exp()
        dist = Normal(mean, std)
        z = dist.rsample()  # reparameterization trick
        action = torch.tanh(z)
        log_prob = dist.log_prob(z) - torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob, mean, log_std


class SACCritic(nn.Module):
    """SAC Q函数 (双网络)"""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs: torch.Tensor, act: torch.Tensor):
        return self.net(torch.cat([obs, act], dim=-1))


class ReplayBuffer:
    """经验回放缓冲区 (Off-policy 核心)"""

    def __init__(self, capacity: int = 1_000_000, obs_dim: int = 6, act_dim: int = 2):
        self.capacity = capacity
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, act_dim), dtype=np.float32)
        self.rewards = np.zeros(capacity, dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.dones = np.zeros(capacity, dtype=np.float32)
        self.ptr = 0
        self.size = 0

    def push(self, obs, action, reward, next_obs, done):
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.dones[self.ptr] = done
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, batch_size)
        return (
            torch.as_tensor(self.obs[idx], dtype=torch.float32),
            torch.as_tensor(self.actions[idx], dtype=torch.float32),
            torch.as_tensor(self.rewards[idx], dtype=torch.float32).unsqueeze(-1),
            torch.as_tensor(self.next_obs[idx], dtype=torch.float32),
            torch.as_tensor(self.dones[idx], dtype=torch.float32).unsqueeze(-1),
        )

    def __len__(self):
        return self.size


class SACTrainer:
    """SAC 训练器"""

    def __init__(
        self,
        env_name: str = "Pusht-v1",
        total_steps: int = 1_000_000,
        buffer_capacity: int = 1_000_000,
        batch_size: int = 256,
        gamma: float = 0.99,
        tau: float = 0.005,
        alpha: float = 0.2,
        lr: float = 3e-4,
        start_steps: int = 10000,
        update_every: int = 50,
        device: str = "cuda",
        save_path: str = "checkpoints/sac_policy.pt",
    ):
        self.gamma = gamma
        self.tau = tau
        self.alpha = alpha
        self.batch_size = batch_size
        self.total_steps = total_steps
        self.start_steps = start_steps
        self.update_every = update_every
        self.save_path = save_path
        self.device = device

        # 环境
        self.env = gym.make(env_name)
        obs_dim = self.env.observation_space.shape[0]
        act_dim = self.env.action_space.shape[0]

        # 网络
        self.actor = SACActor(obs_dim, act_dim).to(device)
        self.critic1 = SACCritic(obs_dim, act_dim).to(device)
        self.critic2 = SACCritic(obs_dim, act_dim).to(device)
        self.target_critic1 = SACCritic(obs_dim, act_dim).to(device)
        self.target_critic2 = SACCritic(obs_dim, act_dim).to(device)

        # Hard copy to target
        self.target_critic1.load_state_dict(self.critic1.state_dict())
        self.target_critic2.load_state_dict(self.critic2.state_dict())

        # 优化器
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=lr)
        self.critic1_opt = torch.optim.Adam(self.critic1.parameters(), lr=lr)
        self.critic2_opt = torch.optim.Adam(self.critic2.parameters(), lr=lr)

        # 自动调 alpha (可选)
        self.target_entropy = -act_dim
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)

        # Replay Buffer
        self.buffer = ReplayBuffer(buffer_capacity, obs_dim, act_dim)

    def _soft_update(self, target, source):
        for tp, sp in zip(target.parameters(), source.parameters()):
            tp.data.copy_(tp.data * (1 - self.tau) + sp.data * self.tau)

    def train(self):
        obs, _ = self.env.reset()
        step = 0
        best_reward = -float("inf")
        ep_reward = 0

        while step < self.total_steps:
            # 选择动作
            if step < self.start_steps:
                action = self.env.action_space.sample()
            else:
                with torch.no_grad():
                    obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
                    action, _, _, _ = self.actor.sample(obs_t)
                    action = action.squeeze(0).cpu().numpy()

            next_obs, reward, terminated, truncated, _ = self.env.step(action)
            done = terminated or truncated
            ep_reward += reward

            self.buffer.push(obs, action, reward, next_obs, float(done))
            obs = next_obs
            step += 1

            if done:
                obs, _ = self.env.reset()
                if ep_reward > best_reward:
                    best_reward = ep_reward
                ep_reward = 0

            # 更新网络
            if step >= self.start_steps and step % self.update_every == 0:
                for _ in range(self.update_every):
                    b_obs, b_act, b_rew, b_next, b_done = self.buffer.sample(self.batch_size)
                    b_obs, b_act = b_obs.to(self.device), b_act.to(self.device)
                    b_rew, b_next, b_done = b_rew.to(self.device), b_next.to(self.device), b_done.to(self.device)

                    # ---- Critic Update ----
                    with torch.no_grad():
                        next_act, next_logp, _, _ = self.actor.sample(b_next)
                        q1_next = self.target_critic1(b_next, next_act)
                        q2_next = self.target_critic2(b_next, next_act)
                        q_next = torch.min(q1_next, q2_next) - self.alpha * next_logp
                        q_target = b_rew + self.gamma * (1 - b_done) * q_next

                    q1 = self.critic1(b_obs, b_act)
                    q2 = self.critic2(b_obs, b_act)
                    critic_loss = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)

                    self.critic1_opt.zero_grad()
                    self.critic2_opt.zero_grad()
                    critic_loss.backward()
                    self.critic1_opt.step()
                    self.critic2_opt.step()

                    # ---- Actor Update ----
                    act, logp, _, _ = self.actor.sample(b_obs)
                    q1 = self.critic1(b_obs, act)
                    q2 = self.critic2(b_obs, act)
                    actor_loss = (self.alpha * logp - torch.min(q1, q2)).mean()

                    self.actor_opt.zero_grad()
                    actor_loss.backward()
                    self.actor_opt.step()

                    # ---- Alpha Update ----
                    alpha_loss = -(self.log_alpha * (logp + self.target_entropy).detach()).mean()
                    self.alpha_opt.zero_grad()
                    alpha_loss.backward()
                    self.alpha_opt.step()
                    self.alpha = self.log_alpha.exp().item()

                    # Soft update target
                    self._soft_update(self.target_critic1, self.critic1)
                    self._soft_update(self.target_critic2, self.critic2)

            if step % 10000 == 0:
                print(f"Step {step}/{self.total_steps} | Best Reward: {best_reward:.1f} | alpha: {self.alpha:.3f}")

        Path(self.save_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.actor.state_dict(), self.save_path)
        print(f"SAC 训练完成！Best Reward: {best_reward:.1f}，模型保存在 {self.save_path}")


def main():
    parser = argparse.ArgumentParser(description="SAC 强化学习训练")
    parser.add_argument("--env", type=str, default="Pusht-v1")
    parser.add_argument("--total_steps", type=int, default=1_000_000)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save", type=str, default="checkpoints/sac_policy.pt")
    args = parser.parse_args()

    trainer = SACTrainer(
        env_name=args.env,
        total_steps=args.total_steps,
        lr=args.lr,
        device=args.device,
        save_path=args.save,
    )
    trainer.train()


if __name__ == "__main__":
    main()