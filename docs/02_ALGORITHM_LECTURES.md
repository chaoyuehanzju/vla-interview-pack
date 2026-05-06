# 📗 02 全算法逐讲：从 BC 到 OpenVLA

> **目标**: 逐一吃透每种算法的数学原理、代码实现、面试回答
> **前置**: 概率论基础 (条件概率、高斯分布)、深度学习基础 (Transformer, CNN)
> **本讲时长**: 4-6 小时 (分 6 小节，每天 1 节)

---

## 目录

1. [Behavioral Cloning (BC) — 模仿学习的起点](#1-bc)
2. [Action Chunking Transformer (ACT) — 预测动作序列](#2-act)
3. [Diffusion Policy — 用扩散模型建模动作分布](#3-diffusion)
4. [Proximal Policy Optimization (PPO) — 在线强化学习](#4-ppo)
5. [Soft Actor-Critic (SAC) — 最大熵离线 RL](#5-sac)
6. [OpenVLA — 视觉-语言-动作模型](#6-openvla)

---

## 1. Behavioral Cloning (BC) {#1-bc}

### 1.1 一句话总结
**BC = 监督学习，把专家的 (状态, 动作) 对当作训练数据，学习一个从状态到动作的映射 π_θ(a|s)。**

### 1.2 数学定义

```
给定专家数据集 D = {(s₁,a₁), (s₂,a₂), ..., (s_N,a_N)}
最小化: L(θ) = -E_{(s,a)~D}[log π_θ(a|s)]
         = MSE(π_θ(s), a)          (确定性策略)
         = -log N(a; μ_θ(s), σ²)    (高斯策略)
```

### 1.3 核心问题：Covariate Shift (分布偏移)

```
训练时: 专家数据 s_t ~ p_expert(s)
测试时: 策略执行 s_t ~ p_π(s)

p_π(s) ≠ p_expert(s)  →  策略进入未知区域  →  误差累积 (compounding error)

误差放大效应:
  第1步误差 ε → 第2步误差 ~2ε → 第3步 ~3ε → ... → 第T步 ~Tε

这就解释了为什么 BC 在长时间任务上表现差。
```

### 1.4 缓解方法

| 方法 | 原理 | 实现 |
|------|------|------|
| DAgger | 用策略自己的数据扩充训练集 | 迭代: 运行π→人工标注→加入D |
| DART | 注入噪声使训练分布更宽 | 训练时加 action noise |
| Chunking | 预测多步动作减少误差传播 | 见 ACT 章节 |

### 1.5 代码对应 (项目中 `05_rl_il/bc_trainer.py`)

```python
class BCPolicy(nn.Module):
    """简单 MLP: state(obs_dim) → hidden → action(action_dim)"""
    def __init__(self, obs_dim, act_dim, hidden=256):
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, act_dim),
        )

    def forward(self, obs):
        return self.net(obs)  # 直接输出动作

# 训练循环
for batch in dataloader:
    obs, act = batch
    pred_act = policy(obs)
    loss = F.mse_loss(pred_act, act)      # 确定性策略用 MSE
    # 或 loss = F.gaussian_nll_loss(mu, act, sigma)  # 高斯策略
    optimizer.zero_grad(); loss.backward(); optimizer.step()
```

### 1.6 关键超参数

| 参数 | 典型值 | 含义 |
|------|--------|------|
| `lr` | 1e-4 ~ 3e-4 | 学习率 |
| `batch_size` | 64 ~ 256 | 批次大小 |
| `epochs` | 50 ~ 200 | 训练轮数 |
| `hidden_dim` | 256 ~ 512 | 隐藏层维度 |
| `weight_decay` | 1e-5 ~ 1e-4 | 权重衰减 (L2 正则) |

### 1.7 面试话术

> "BC 是模仿学习的基础方法，本质是监督学习。它的优点是简单、样本效率高——50条示教就可以训练出基本可用的策略。但核心问题是 **covariate shift**：训练时只见过专家状态分布，测试时策略偏离会产生 compounding error，误差随步数线性增长。改进方向有 DAgger（在线标注扩充数据）、ACT（预测动作块）、以及 Diffusion Policy（多模态动作建模）。"

---

## 2. Action Chunking Transformer (ACT) {#2-act}

### 2.1 一句话总结
**ACT = CVAE + Transformer Encoder-Decoder，每次预测未来 k 步动作（action chunk），用条件变分自编码器捕捉动作多模态性。**

### 2.2 架构

```
输入: 图像观测 (多视角) + 关节状态
              │
    ┌─────────┴─────────┐
    │  CNN Encoder (ResNet) │  ← 图像 → 特征向量
    └─────────┬─────────┘
              │
    ┌─────────┴─────────┐
    │  CVAE Encoder      │  ← 编码: q_φ(z | s, a_chunk)
    │  (Transformer)     │     产出 latent z ~ N(μ_φ, σ_φ)
    └─────────┬─────────┘
              │  z (latent vector)
    ┌─────────┴─────────┐
    │  CVAE Decoder      │  ← 解码: p_θ(a_chunk | s, z)
    │  (Transformer)     │     预测 k 步动作
    └─────────┬─────────┘
              │
          输出: a_t, a_{t+1}, ..., a_{t+k-1}
```

### 2.3 CVAE 原理 (Conditional Variational Autoencoder)

```
目标: 最大化证据下界 (ELBO)
L = -KL(q_φ(z|s,a) || p(z)) + E_{q_φ}[log p_θ(a|s,z)]
    └── 正则项 ──┘         └── 重建项 ──┘

其中:
  q_φ(z|s,a): 编码器 (后验分布) - 看完整动作后编码
  p_θ(a|s,z): 解码器 (动作预测) - 从 latent 重建动作
  p(z) = N(0, I): 先验分布

训练时: z ~ q_φ(z|s,a)   ← 有动作标签，用编码器网络
推理时: z ~ p(z) = N(0,I) ← 没有动作标签，从先验随机采样

重参数化技巧:
  z = μ + σ * ε, ε ~ N(0,I)   ← 让采样操作可导
```

### 2.4 为什么不直接预测 k 步，而要 CVAE？

```
问题: 同一状态下可能有多种合理动作
  例: 推开障碍物 → 顺时针或逆时针都可以

CVAE 的作用:
  - z 编码了动作的"风格"或"模式"
  - 一个状态可以对应多个 z → 多个不同的动作序列
  - KL 正则化让 z 分布接近 N(0,I) → 推理时好采样

对比 Deterministic:
  - 预测单一动作序列，取"平均"→ 可能不在任何模式上 → 失败
```

### 2.5 代码对应 (项目中 `05_rl_il/act_trainer.py`)

```python
class ACTPolicy(nn.Module):
    def __init__(self, obs_dim, act_dim, chunk_size=100, hidden_dim=512):
        self.chunk_size = chunk_size  # 预测 100 步动作
        self.encoder = TransformerEncoder(...)  # q_φ(z|s,a)
        self.decoder = TransformerDecoder(...)  # p_θ(a|s,z)
        self.latent_dim = 32

    def forward(self, obs, actions=None):
        if actions is not None:  # 训练模式
            z_mu, z_logvar = self.encoder(obs, actions)
            z = reparameterize(z_mu, z_logvar)  # z = μ + σ*ε
            pred_actions = self.decoder(obs, z)
            # 损失: 重建误差 + KL 散度
            kl_loss = -0.5 * sum(1 + z_logvar - z_mu² - exp(z_logvar))
            recon_loss = F.mse_loss(pred_actions, actions)
            return pred_actions, kl_loss + recon_loss
        else:  # 推理模式
            z = torch.randn(batch, self.latent_dim)  # 从 N(0,I) 采样
            return self.decoder(obs, z)
```

### 2.6 ACT 关键超参数

| 参数 | 典型值 | 含义 |
|------|--------|------|
| `chunk_size` | 100 | 预测的动作序列长度 |
| `latent_dim` | 32 ~ 64 | CVAE latent 维度 |
| `kl_weight` | 1 ~ 10 | KL 散度权重 (β-VAE) |
| `num_encoder_layers` | 4 | Transformer 编码器层数 |
| `num_decoder_layers` | 6 ~ 7 | Transformer 解码器层数 |
| `nheads` | 8 | 多头注意力头数 |

### 2.7 面试话术

> "ACT 解决了 BC 的两个核心问题：一是通过预测动作序列（chunk）来减少误差累积，因为执行时多条预测取平均有平滑效果；二是通过 CVAE 建模动作的多模态分布，使得同一观测下可以生成不同风格的有效动作。训练时 CVAE 编码器利用完整动作信息学习 latent 分布，推理时从标准正态分布采样生成动作。KL 正则化确保了训练和推理时 z 的分布一致。"

---

## 3. Diffusion Policy {#3-diffusion}

### 3.1 一句话总结
**Diffusion Policy = 用 DDPM (Denoising Diffusion Probabilistic Model) 建模动作分布，通过逐步去噪生成动作，表达力极强，能建模高度多模态分布。**

### 3.2 扩散模型核心 (DDPM)

```
前向过程 (加噪):  q(x_t | x_{t-1}) = N(x_t; √(1-β_t)·x_{t-1}, β_t·I)
  即: x_t = √(α_t)·x_{t-1} + √(1-α_t)·ε,  ε~N(0,I)

  经过 T 步后: x_T ~ N(0, I)  (完全噪声)

反向过程 (去噪): p_θ(x_{t-1} | x_t) = N(x_{t-1}; μ_θ(x_t, t), σ_t²)
  训练目标: 预测噪声 ε_θ(x_t, t) 来恢复 x_{t-1}

  损失函数: L = E_{t, x_0, ε}[||ε - ε_θ(x_t, t)||²]
             其中 x_t = √(ᾱ_t)·x_0 + √(1-ᾱ_t)·ε
```

### 3.3 条件扩散 (Conditional DDPM)

```
在 Diffusion Policy 中:
  x_0 = a (动作序列)
  条件 = 观测 (图像 + 状态)

  损失: L = E_{t, a, ε}[||ε - ε_θ(a_t, t, observation)||²]

  去噪网络 ε_θ: U-Net (图像输入) 或 Transformer (序列输入)
```

### 3.4 DDIM 加速采样

```
DDPM 采样需要 T 步 (T=100~1000)，太慢

DDIM 采样: 只需要 S 步 (S << T, 通常 S=10~50)
  - 利用非马尔可夫前向过程
  - 确定性的跳跃采样
  - 速度和质量的平衡

x_{t-1} = √(ᾱ_{t-1}) · x̂_0(t) + √(1-ᾱ_{t-1} - σ_t²) · ε_θ(x_t, t) + σ_t·ε
           └── 预测的干净数据 ──┘
```

### 3.5 Diffusion Policy 的三种架构变体

| 变体 | 去噪网络 | 观测编码 | 适用场景 |
|------|----------|----------|----------|
| CNN-based | 1D Conv U-Net | FiLM conditioning | 状态-动作 (低维) |
| Time-series Transformer | Transformer Decoder | Cross-attention | 时序动作预测 |
| DDIM | 同上 | 同上 | 加速推理 (S<T) |

### 3.6 代码对应 (项目中 `05_rl_il/diffusion_policy_trainer.py`)

```python
class DiffusionPolicy(nn.Module):
    def __init__(self, obs_dim, act_dim, pred_horizon=16, obs_horizon=2):
        self.pred_horizon = pred_horizon  # 预测 16 步动作
        self.obs_horizon = obs_horizon    # 用 2 步观测
        self.noise_pred_net = ConditionalUnet1D(...)  # ε_θ
        self.num_diffusion_steps = 100   # DDPM 步数
        self.num_inference_steps = 10    # DDIM 推理步数

    def forward(self, obs, actions=None):
        """训练: 返回 loss"""
        # 1. 随机采样 timestep t
        t = torch.randint(0, self.num_diffusion_steps, (batch,))

        # 2. 前向加噪: a_t = √(ᾱ_t)·a₀ + √(1-ᾱ_t)·ε
        noise = torch.randn_like(actions)
        noisy_actions = self.add_noise(actions, noise, t)

        # 3. 预测噪声
        noise_pred = self.noise_pred_net(noisy_actions, t, cond=obs)

        # 4. MSE 损失
        return F.mse_loss(noise_pred, noise)

    def sample(self, obs):
        """推理: DDIM 采样"""
        x = torch.randn(batch, pred_horizon, act_dim)  # 从 N(0,I) 开始
        for t in reversed(range(self.num_inference_steps)):
            t_tensor = torch.full((batch,), t)
            noise_pred = self.noise_pred_net(x, t_tensor, cond=obs)
            x = self.ddim_step(x, noise_pred, t)  # 去噪一步
        return x
```

### 3.7 关键超参数

| 参数 | 典型值 | 含义 |
|------|--------|------|
| `num_diffusion_steps` | 100 | DDPM 总扩散步数 |
| `num_inference_steps` | 10 ~ 16 | DDIM 推理步数 (加速比 ~10x) |
| `pred_horizon` | 16 | 预测的未来动作步数 |
| `obs_horizon` | 2 | 输入的历史观测步数 |
| `beta_start` | 0.0001 | 噪声 schedule 起始值 |
| `beta_end` | 0.02 | 噪声 schedule 终止值 |
| `beta_schedule` | "cosine" | 噪声调度策略 (linear/cosine) |

### 3.8 面试话术

> "Diffusion Policy 把动作生成建模为逐步去噪过程，前向不断加噪到纯噪声，反向学习从噪声恢复到干净动作。它的核心优势是强大的**多模态建模能力**——同一观测下可以生成多个合理的动作序列，这在需要精确接触的精细操作中非常重要。和 ACT 的区别：ACT 用 CVAE latent 捕捉多模态，Diffusion Policy 直接用扩散过程的随机性，理论基础更扎实，但推理更慢。我们用 DDIM 采样将推理从 100 步加速到 10 步，基本不影响质量。"

---

## 4. Proximal Policy Optimization (PPO) {#4-ppo}

### 4.1 一句话总结
**PPO = On-Policy RL，通过裁剪 (clipping) 限制策略更新幅度，保证训练稳定性，是目前最流行的策略梯度算法。**

### 4.2 PPO 的核心：Clipped Surrogate Objective

```
标准策略梯度: L = E[log π_θ(a|s) * A(s,a)]
                 └── 对数概率 ──┘  └── 优势函数

PPO Clip:
  r_t(θ) = π_θ(a|s) / π_θ_old(a|s)  (重要性采样比率)

  L^CLIP(θ) = E[
      min(
          r_t(θ) * A_t,                    ← 未裁剪
          clip(r_t(θ), 1-ε, 1+ε) * A_t     ← 裁剪到 [1-ε, 1+ε]
      )
  ]

  ε = 0.2 (典型值): 策略更新幅度最多 20%
  当 A>0 (好动作): r 超过 1.2 就停止鼓励 (防止过拟合)
  当 A<0 (坏动作): r 低于 0.8 就停止惩罚 (防止破坏)
```

### 4.3 优势函数：GAE (Generalized Advantage Estimation)

```
δ_t = r_t + γV(s_{t+1}) - V(s_t)          ← TD 误差

A_t^GAE(λ) = Σ(γλ)^k * δ_{t+k}            ← 指数加权求和

  λ = 0: 1-step TD → 低方差高偏差
  λ = 1: Monte Carlo → 高方差低偏差
  λ = 0.95: 平衡 → 实践中最佳
```

### 4.4 完整训练流程

```
for iteration in range(num_iterations):
    # 1. 收集数据 (On-Policy)
    trajectories = []
    for _ in range(steps_per_iteration):
        action, log_prob, value = policy(obs)
        obs_next, reward, done = env.step(action)
        trajectories.append((obs, action, reward, log_prob, value, done))

    # 2. 计算 GAE 优势和回报
    advantages = compute_gae(trajectories, gamma=0.99, lam=0.95)
    returns = advantages + values

    # 3. 多轮更新 (共享数据)
    for _ in range(ppo_epochs):   # 通常 10 轮
        for mini_batch in dataloader:
            # Clipped PPO loss
            ratio = exp(log_prob_new - log_prob_old)
            surr1 = ratio * advantages
            surr2 = clip(ratio, 1-ε, 1+ε) * advantages
            actor_loss = -min(surr1, surr2)

            # Value loss
            critic_loss = F.mse_loss(values_new, returns)

            # 熵奖励 (鼓励探索)
            entropy_loss = -entropy_coef * entropy

            total_loss = actor_loss + vf_coef * critic_loss + entropy_loss
            optimizer.zero_grad(); total_loss.backward(); optimizer.step()

    # 4. 更新旧策略
    π_old ← π_new
```

### 4.5 代码对应 (项目中 `05_rl_il/ppo_trainer.py`)

```python
class PPOTrainer:
    def __init__(self, env, policy, critic):
        self.clip_range = 0.2      # ε
        self.gamma = 0.99          # 折扣因子
        self.gae_lambda = 0.95     # GAE λ
        self.ppo_epochs = 10       # 每轮数据更新次数
        self.batch_size = 64

    def compute_gae(self, rewards, values, dones):
        advantages = []
        gae = 0
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * values[t+1] * (1-dones[t]) - values[t]
            gae = delta + self.gamma * self.gae_lambda * (1-dones[t]) * gae
            advantages.insert(0, gae)
        return torch.tensor(advantages)

    def update(self, obs, actions, old_log_probs, advantages, returns):
        for _ in range(self.ppo_epochs):
            # Mini-batch SGD
            log_probs = self.policy.log_prob(obs, actions)
            ratio = (log_probs - old_log_probs).exp()
            surr1 = ratio * advantages
            surr2 = ratio.clamp(1-self.clip_range, 1+self.clip_range) * advantages
            loss = -torch.min(surr1, surr2).mean()
            loss.backward()
            self.optimizer.step()
```

### 4.6 PPO 关键超参数

| 参数 | 典型值 | 含义 |
|------|--------|------|
| `clip_range` (ε) | 0.1 ~ 0.3 | 策略更新截断范围 |
| `gamma` | 0.99 | 折扣因子 |
| `gae_lambda` | 0.95 | GAE 衰减参数 |
| `ppo_epochs` | 5 ~ 15 | 每批数据训练轮数 |
| `learning_rate` | 3e-4 | Actor/Critic 共享学习率 |
| `entropy_coef` | 0.001 ~ 0.01 | 熵正则系数 |
| `vf_coef` | 0.5 | Value loss 权重 |
| `max_grad_norm` | 0.5 | 梯度裁剪 |

### 4.7 面试话术

> "PPO 是目前最流行的 On-Policy RL 算法，核心是 clipped surrogate objective——通过用重要性采样比率 r(θ) 限幅在 [1-ε, 1+ε] 来防止策略更新过大。同时配合 GAE 来平衡优势估计的偏差和方差。PPO 比 TRPO 简单很多，不用计算二阶 Hessian，只需要一阶梯度和 clip 操作。实际调参中 clip_range=0.2 是最稳健的选择，gamma=0.99 适合需要长远规划的任务。"

---

## 5. Soft Actor-Critic (SAC) {#5-sac}

### 5.1 一句话总结
**SAC = Off-Policy 最大熵 RL，通过最大化 "奖励 + α×熵" 来鼓励探索，使用双 Q 网络减轻过高估计，自动调节温度参数 α。**

### 5.2 最大熵目标

```
标准 RL:     J(π) = E[Σ γ^t r(s_t, a_t)]

最大熵 RL:   J(π) = E[Σ γ^t (r(s_t, a_t) + α·H(π(·|s_t)))]
                           └── 奖励 ──┘   └── 熵奖励 ──┘

  其中 H(π(·|s)) = -E_a[log π(a|s)]   ← 策略的熵

α 的作用:
  α → 0: 退化为标准 RL
  α → ∞: 纯探索 (均匀随机)
  α 自动调节: 根据目标熵动态调整
```

### 5.3 SAC 的双 Q 技巧

```
问题: Q-learning 的过高估计 (max over noisy Q)

解决方案: 双 Q 网络
  取两个 Q 网络的 **较小值** 作为目标

  y = r + γ * min(Q₁(s', a'), Q₂(s', a'))  - α * log π(a'|s')
  其中 a' ~ π(·|s')

Q 损失:
  L_Q = E[(Q_i(s,a) - y)²]  , i=1,2

策略损失 (重参数化):
  a = f_θ(ε; s), ε ~ N(0,I)    ← 动作通过可微函数生成

  L_π = E[α * log π(a|s) - min(Q₁(s,a), Q₂(s,a))]
              └── 熵奖励 ──┘   └── Q值（取min）──┘

温度自动调节:
  L_α = E[-α * (log π(a|s) + H_target)]
           H_target = -dim(action)  (目标策略熵)
```

### 5.4 Off-Policy 特性：经验回放

```
On-Policy (PPO):
  - 用完数据就丢弃
  - 样本效率低 (每步数据只用几次)

Off-Policy (SAC):
  - 所有交互数据存入 Replay Buffer
  - 训练时从 Buffer 随机采样
  - 样本效率高 (每步数据可能被用很多次)
  - 支持使用历史数据 (如离线数据集)
```

### 5.5 代码对应 (项目中 `05_rl_il/sac_trainer.py`)

```python
class SACTrainer:
    def __init__(self, env, actor, critic1, critic2):
        self.tau = 0.005    # 目标网络软更新率
        self.gamma = 0.99
        self.alpha = 0.2    # 初始温度 (会自动调节)
        self.target_entropy = -env.action_space.shape[0]
        self.replay_buffer = ReplayBuffer(capacity=1_000_000)

    def update(self):
        # 从 Buffer 采样
        batch = self.replay_buffer.sample(256)
        s, a, r, s_next, done = batch

        # 1. 更新 Critic (双 Q)
        with torch.no_grad():
            a_next, log_prob_next = self.actor.sample(s_next)
            q_target = torch.min(
                self.critic1_target(s_next, a_next),
                self.critic2_target(s_next, a_next)
            ) - self.alpha * log_prob_next
            y = r + self.gamma * (1 - done) * q_target

        q1_loss = F.mse_loss(self.critic1(s, a), y)
        q2_loss = F.mse_loss(self.critic2(s, a), y)

        # 2. 更新 Actor
        a_new, log_prob = self.actor.sample(s)
        q_min = torch.min(self.critic1(s, a_new), self.critic2(s, a_new))
        actor_loss = (self.alpha * log_prob - q_min).mean()

        # 3. 自动调节 α (温度)
        alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()

        # 4. 软更新目标网络
        for target, source in zip(target_nets, source_nets):
            target.data = self.tau * source.data + (1 - self.tau) * target.data
```

### 5.6 SAC 关键超参数

| 参数 | 典型值 | 含义 |
|------|--------|------|
| `gamma` | 0.99 | 折扣因子 |
| `tau` | 0.005 | 目标网络软更新率 |
| `alpha` | 0.2 (初始) | 熵温度参数 (自动调节) |
| `learning_rate` | 3e-4 | Actor/Critic 学习率 |
| `buffer_size` | 1e6 | Replay Buffer 容量 |
| `batch_size` | 256 | 训练批次大小 |
| `target_entropy` | -dim(a) | 目标熵 (鼓励探索程度) |

### 5.7 面试话术

> "SAC 是 Off-Policy 最大熵 RL 的代表算法。三个核心设计：一是最大熵框架，在奖励中加上策略熵项 αH(π)，自动平衡探索和利用；二是双 Q 网络取 min 来减轻过高估计偏差；三是自动温度调节，通过梯度优化 α 使策略熵趋近目标值。Off-Policy 让 SAC 样本效率远超 PPO（约 5-10 倍），同时最大熵鼓励的探索让它能发现更鲁棒的策略。"

---

## 6. OpenVLA (Vision-Language-Action Model) {#6-openvla}

### 6.1 一句话总结
**OpenVLA = 开源 7B 参数 VLA 模型，由视觉编码器 (SigLIP + DinoV2) + 语言模型 (Prismatic-7B) + 动作解码器 (MLP) 组成，在大规模 OXE 数据集上训练，输入自然语言指令 + RGB 图像，输出 7-DoF 末端执行器动作。**

### 6.2 架构总览

```
输入: "pick up the red block" + RGB image (224×224)
              │                           │
    ┌─────────┴──────┐          ┌─────────┴────────┐
    │  Text Tokenizer │          │  SigLIP + DinoV2 │
    │  (LLaMA tokenizer)│        │  (双视觉编码器)    │
    └─────────┬──────┘          └─────────┬────────┘
              │                           │
              │        ┌──────────────────┘
              │        │  视觉特征映射层 (MLP Projector)
              ▼        ▼
    ┌─────────────────────────┐
    │   Prismatic-7B VLM      │  ← 基于 LLaMA 架构的 7B 参数 VLM
    │   (Fused Transformer)   │     在 LLaVA-1.5 数据上训练
    └────────────┬────────────┘
                 │  last hidden state
    ┌────────────┴────────────┐
    │  Action Head (MLP)      │  ← 将语言 token 映射到连续动作
    │  Linear→ReLU→Linear      │
    └────────────┬────────────┘
                 │
      输出: [Δx, Δy, Δz, Δroll, Δpitch, Δyaw, gripper]
            7-DoF 绝对末端位姿动作
```

### 6.3 视觉编码器详解

```
SigLIP (Sigmoid Loss for Language-Image Pre-training):
  - 比 CLIP 更好的图文对齐
  - 输出: 图像块嵌入 (patch embeddings)

DinoV2 (Self-supervised Vision Transformer):
  - 自监督学习，不需要文本标签
  - 捕捉细粒度视觉特征（如材质、纹理）
  - 输出: 全局 CLS token + patch features

融合: Concat(SigLIP_features, DinoV2_features) → MLP Projector → VLM input
  目的: SigLIP 提供语义理解，DinoV2 提供空间细节
```

### 6.4 Prismatic-7B VLM

```
Prismatic VLM = LLaMA 架构 + 视觉编码器投影

核心参数:
  - 7B (70亿) 参数
  - 32 层 Transformer Decoder
  - 隐藏维度: 4096
  - 注意力头: 32
  - 上下文长度: 8192 tokens

训练: LLaVA-1.5 风格的两阶段训练
  Stage 1: 预训练 Projector (冻结 VLM + Vision)
  Stage 2: 全模型微调 (指令跟随数据)
```

### 6.5 Action Head

```python
class ActionHead(nn.Module):
    """将 VLM 的 last hidden state 映射为 7-DoF 动作"""
    def __init__(self, hidden_size=4096, action_dim=7):
        self.net = nn.Sequential(
            nn.Linear(hidden_size, 1024),
            nn.ReLU(),
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Linear(256, action_dim),
            # 输出: [dx, dy, dz, droll, dpitch, dyaw, gripper]
        )

    def forward(self, lm_hidden_states):
        """
        lm_hidden_states: (B, seq_len, 4096)
        取最后一个 token (在 VLM 中通常是 action token) 的 hidden state
        """
        last_token = lm_hidden_states[:, -1, :]  # (B, 4096)
        return self.net(last_token)  # (B, 7)
```

### 6.6 动作归一化

```
OpenVLA 在 OXE 数据集上训练，使用多种机器人数据

归一化方案 (unnorm_key):
  - "bridge_orig":    BridgeData V2 原始归一化
  - "oxe_standard":   OXE 统一归一化
  - 可通过 unnorm_key 参数切换

动作范围:
  位置: x,y,z ∈ [-1, 1] (归一化)
  姿态: roll,pitch,yaw ∈ [-π, π]
  夹爪: gripper ∈ [0, 1] (0=闭合, 1=打开)

推理时需反归一化到真实机器人坐标系。
```

### 6.7 量化部署

```
全精度 (FP32): 7B × 4 bytes = 28GB VRAM  ← 你的 RTX 4070 装不下
半精度 (FP16/BF16): 7B × 2 bytes = 14GB  ← 仍比较紧
8-bit 量化 (LLM.int8()): ~8GB             ← 可在 4070 上跑
4-bit 量化 (AWQ/GPTQ): ~4GB              ← 性能微降，但勉强可跑

量化方案对比:
┌──────────┬─────────┬──────────┬──────────┐
│  方案    │ VRAM    │  精度    │  速度    │
├──────────┼─────────┼──────────┼──────────┤
│ FP32     │ 28 GB   │  基准    │  基准    │
│ BF16     │ 14 GB   │  ≈等同   │  1.2x    │
│ int8     │ 8 GB    │  ≈等同   │  1.5x    │
│ int4 AWQ │ 4.5 GB  │  ~98%    │  2x      │
└──────────┴─────────┴──────────┴──────────┘

推荐: 用 bitsandbytes 的 load_in_8bit 在 4070 上推理
```

### 6.8 代码对应 (项目中 `06_vla/openvla_inference.py`)

```python
# 加载模型 (8-bit 量化模式)
from transformers import AutoModelForVision2Seq, AutoProcessor

processor = AutoProcessor.from_pretrained(
    "openvla/openvla-7b", trust_remote_code=True
)
model = AutoModelForVision2Seq.from_pretrained(
    "openvla/openvla-7b",
    torch_dtype=torch.bfloat16,
    load_in_8bit=True,  # 关键: 8-bit 量化
    device_map="auto",
    trust_remote_code=True,
)

# 推理
image = Image.open("scene.jpg")  # RGB 图像
instruction = "pick up the red block"
prompt = f"USER: What action should the robot take to {instruction}?\nASSISTANT:"
inputs = processor(prompt, image).to("cuda")
action = model.predict_action(**inputs, unnorm_key="bridge_orig")
# action = [0.12, -0.05, 0.08, 0.0, 0.0, 0.1, 0.8]  # 7-DoF
```

### 6.9 OpenVLA 关键参数

| 参数 | 值 | 含义 |
|------|-----|------|
| 参数量 | 7B | VLM 总参数 (含视觉编码器) |
| 视觉编码器 | SigLIP (400M) + DinoV2 (300M) | 双编码器融合 |
| LLM 架构 | LLaMA 风格 | 32 层, 4096 dim, 32 头 |
| 数据集 | OXE (~1M episodes) | 多样机器人数据 |
| 动作维度 | 7 | [dx,dy,dz,dr,dp,dy,gripper] |
| 输入尺寸 | 224×224 | 图像 resize 尺寸 |
| 最大文本长度 | 512 tokens | prompt 限制 |

### 6.10 面试话术

> "OpenVLA 是一个 7B 参数的 VLA 模型，核心架构是 VLM + Action Head。视觉端用 SigLIP 和 DinoV2 双编码器互补——SigLIP 提供语义理解，DinoV2 捕获空间细节。语言端是基于 LLaMA 的 Prismatic-7B，在 LLaVA-1.5 等指令数据上微调过。它的关键创新在于：在大规模 OXE 数据集（涵盖多种机器人、多种任务）上训练，使单一模型可以直接在不同机器人上执行任务。推理时输入自然语言指令和当前图像，输出 7-DoF 末端位姿动作。实际部署时用 int8 量化可在消费级 GPU 上运行。"

---

## 📊 算法全景对比表

| 属性 | BC | ACT | Diffusion Policy | PPO | SAC | OpenVLA |
|------|:--:|:---:|:----------------:|:---:|:---:|:-------:|
| **类型** | IL | IL | IL | RL (On) | RL (Off) | VLA |
| **是否需要数据** | 专家示教 | 专家示教 | 专家示教 | 环境交互 | 环境交互 | 大规模预训练 |
| **多模态动作** | ❌ | ✅ (CVAE) | ✅ (扩散) | ❌ | ❌ | ✅ (LLM) |
| **样本效率** | ★★★★★ | ★★★★ | ★★★ | ★★ | ★★★★ | N/A (预训练) |
| **训练难度** | 低 | 中 | 中 | 中高 | 中 | 极高 (需要数万 GPU 小时) |
| **推理速度** | 极快 | 快 | 中 (DDIM~10步) | 快 | 快 | 慢 (7B 参数) |
| **长时任务** | ❌ | ✅ | ✅ | ✅ | ✅ | ✅ |
| **零样本泛化** | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ (语言指令) |
| **使用语言指令** | ❌ | ❌ | ❌ | ❌ | ❌ | ✅ |

---

## 🔬 实验对比建议

```bash
# 在 PushT 环境上对比四种算法
# 1. BC (Day 9)
python 05_rl_il/bc_trainer.py --dataset lerobot/pusht --epochs 100

# 2. ACT (Day 10)
python 05_rl_il/act_trainer.py --dataset lerobot/pusht --chunk_size 100

# 3. Diffusion Policy (Day 11)
python 05_rl_il/diffusion_policy_trainer.py --dataset lerobot/pusht --diffusion_steps 100

# 4. PPO (Day 12)
python 05_rl_il/ppo_trainer.py --env Pusht-v1 --total_steps 1000000

# 对比指标: 成功率、完成步数、轨迹平滑度、训练时间
```

---

**下一讲**: `docs/03_DEPLOYMENT_GUIDE.md` — 模型部署：ONNX 导出、TensorRT 量化、边缘设备推理