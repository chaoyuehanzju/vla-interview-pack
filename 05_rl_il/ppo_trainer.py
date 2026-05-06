"""PPO (Proximal Policy Optimization) 训练器
On-policy RL 算法，使用裁剪目标函数稳定策略更新
论文: https://arxiv.org/abs/1707.06347
"""
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np
from pathlib import Path
from collections import deque
import gymnasium as gym


class ActorCritic(nn.Module):
    """PPO Actor-Critic 网络"""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.actor_mean = nn.Linear(hidden, act_dim)
        self.actor_logstd = nn.Parameter(torch.zeros(1, act_dim))
        self.critic = nn.Linear(hidden, 1)

    def forward(self, obs: torch.Tensor):
        shared = self.shared(obs)
        action_mean = self.actor_mean(shared)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        value = self.critic(shared)
        return action_mean, action_logstd, value

    def get_action(self, obs: torch.Tensor, deterministic: bool = False):
        """从策略采样动作"""
        mean, logstd, value = self.forward(obs)
        std = logstd.exp()
        dist = Normal(mean, std)
        if deterministic:
            action = mean
        else:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob, value

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor):
        """评估给定状态-动作对"""
        mean, logstd, value = self.forward(obs)
        std = logstd.exp()
        dist = Normal(mean, std)
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy, value


class PPOBuffer:
    """PPO 经验缓冲区"""

    def __init__(self, capacity: int, obs_dim: int, act_dim: int):
        self.obs = torch.zeros(capacity, obs_dim)
        self.actions = torch.zeros(capacity, act_dim)
        self.log_probs = torch.zeros(capacity)
        self.rewards = torch.zeros(capacity)
        self.values = torch.zeros(capacity)
        self.dones = torch.zeros(capacity)
        self.ptr = 0
        self.capacity = capacity

    def store(self, obs, action, log_prob, reward, value, done):
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.log_probs[self.ptr] = log_prob
        self.rewards[self.ptr] = reward
        self.values[self.ptr] = value
        self.dones[self.ptr] = done
        self.ptr += 1

    def clear(self):
        self.ptr = 0

    def get(self):
        return (
            self.obs[:self.ptr],
            self.actions[:self.ptr],
            self.log_probs[:self.ptr],
            self.rewards[:self.ptr],
            self.values[:self.ptr],
            self.dones[:self.ptr],
        )

    def __len__(self):
        return self.ptr


class PPOTrainer:
    """PPO 训练器"""

    def __init__(
        self,
        env_name: str = "Pusht-v1",
        total_steps: int = 1_000_000,
        steps_per_epoch: int = 2048,
        epoch_steps: int = 10,
        batch_size: int = 64,
        gamma: float = 0.99,
        lam: float = 0.95,
        clip_eps: float = 0.2,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5,
        lr: float = 3e-4,
        device: str = "cuda",
        save_path: str = "checkpoints/ppo_policy.pt",
    ):
        self.gamma = gamma
        self.lam = lam
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.epoch_steps = epoch_steps
        self.batch_size = batch_size
        self.steps_per_epoch = steps_per_epoch
        self.total_steps = total_steps
        self.save_path = save_path
        self.device = device

        # 创建环境
        self.env = gym.make(env_name)
        obs_dim = self.env.observation_space.shape[0]
        act_dim = self.env.action_space.shape[0]

        self.model = ActorCritic(obs_dim, act_dim).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.buffer = PPOBuffer(steps_per_epoch, obs_dim, act_dim)

    def _compute_gae(self, rewards, values, dones):
        """计算 GAE (Generalized Advantage Estimation)"""
        advantages = torch.zeros_like(rewards)
        last_gae = 0
        for t in reversed(range(len(rewards))):
            if t == len(rewards) - 1:
                next_value = 0
            else:
                next_value = values[t + 1]
            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            advantages[t] = last_gae = delta + self.gamma * self.lam * (1 - dones[t]) * last_gae
        returns = advantages + values
        return advantages, returns

    def train(self):
        obs, _ = self.env.reset()
        obs = torch.as_tensor(obs, dtype=torch.float32)
        step = 0
        best_reward = -float("inf")

        while step < self.total_steps:
            self.buffer.clear()
            ep_reward = 0

            # 收集经验
            for _ in range(self.steps_per_epoch):
                with torch.no_grad():
                    action, log_prob, value = self.model.get_action(obs.to(self.device))
                action_np = action.cpu().numpy()
                next_obs, reward, terminated, truncated, _ = self.env.step(action_np)
                done = terminated or truncated
                ep_reward += reward

                self.buffer.store(obs, action, log_prob, reward, value, done)
                obs = torch.as_tensor(next_obs, dtype=torch.float32)
                step += 1

                if done:
                    obs, _ = self.env.reset()
                    obs = torch.as_tensor(obs, dtype=torch.float32)
                    if ep_reward > best_reward:
                        best_reward = ep_reward
                    ep_reward = 0
                    if step >= self.total_steps:
                        break

            # PPO 更新
            obs_buf, act_buf, logp_buf, rew_buf, val_buf, don_buf = self.buffer.get()
            advantages, returns = self._compute_gae(rew_buf, val_buf, don_buf)

            # 归一化 advantages
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            dataset_size = len(self.buffer)
            for _ in range(self.epoch_steps):
                indices = torch.randperm(dataset_size)
                for start in range(0, dataset_size, self.batch_size):
                    idx = indices[start:start + self.batch_size]

                    batch_obs = obs_buf[idx].to(self.device)
                    batch_act = act_buf[idx].to(self.device)
                    batch_logp = logp_buf[idx].to(self.device)
                    batch_adv = advantages[idx].to(self.device)
                    batch_ret = returns[idx].to(self.device)

                    # 评估
                    new_logp, entropy, new_val = self.model.evaluate(batch_obs, batch_act)

                    # PPO Clip Loss
                    ratio = torch.exp(new_logp - batch_logp)
                    surr1 = ratio * batch_adv
                    surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * batch_adv
                    policy_loss = -torch.min(surr1, surr2).mean()

                    # Value Loss
                    value_loss = F.mse_loss(new_val.squeeze(), batch_ret)

                    loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy.mean()

                    self.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                    self.optimizer.step()

            if (step // self.steps_per_epoch) % 10 == 0:
                print(f"Step {step}/{self.total_steps} | Best Reward: {best_reward:.1f}")

        Path(self.save_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), self.save_path)
        print(f"PPO 训练完成！Best Reward: {best_reward:.1f}，模型保存在 {self.save_path}")


def main():
    parser = argparse.ArgumentParser(description="PPO 强化学习训练")
    parser.add_argument("--env", type=str, default="Pusht-v1")
    parser.add_argument("--total_steps", type=int, default=1_000_000)
    parser.add_argument("--steps_per_epoch", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save", type=str, default="checkpoints/ppo_policy.pt")
    args = parser.parse_args()

    trainer = PPOTrainer(
        env_name=args.env,
        total_steps=args.total_steps,
        steps_per_epoch=args.steps_per_epoch,
        lr=args.lr,
        device=args.device,
        save_path=args.save,
    )
    trainer.train()


if __name__ == "__main__":
    main()