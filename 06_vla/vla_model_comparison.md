# VLA 模型对比卡

> 更新: 2026-05-05  
> 用途: 面试/PPT 中解释经典 VLA、轻量 VLA、前沿 VLA 和本地复现策略。

---

## 1. 模型路线总览

| 模型 | 机构/生态 | 动作生成方式 | 本机策略 | 面试定位 |
|------|-----------|--------------|----------|----------|
| OpenVLA | Stanford/UC Berkeley 等开源生态 | VLM 到动作 token/连续控制接口 | 仓库已下载，建议独立 env/远端 GPU | 经典开源 7B VLA |
| SmolVLA | Hugging Face LeRobot | VLM + action expert，生成 action chunk | 本地优先，权重已下载并 policy load | 消费级硬件可讲主线 |
| OpenPI pi0 | Physical Intelligence | flow matching VLA | 仓库已下载，建议 uv/Docker 隔离 | 前沿连续动作生成 |
| OpenPI pi0-FAST | Physical Intelligence | FAST action tokenizer + autoregressive | 先阅读和记录，不进主环境 | 离散动作 token 路线 |
| OpenPI pi0.5 | Physical Intelligence | flow matching head，强调开放世界泛化 | 独立环境/远端 GPU | 最新前沿对比 |
| Tiny VLA backend | 本项目胶水接口 | mock image/language/state -> action JSON | 已跑通 | 统一接口自检 |

---

## 2. 本地复现原则

```text
SmolVLA: 主环境跑，因为 LeRobot 生态和本机资源匹配
OpenVLA: 不污染主环境，官方版本要求和显存要求较重
OpenPI: 不污染主环境，官方 uv/JAX/PyTorch/transformers patch 要隔离
```

这样讲不会显得“没跑大模型”，而是工程上更专业：

```text
我把复现分成 policy load、schema inspection、rollout visualization 和重训练四层。
本机优先完成权重加载和推理闭环；大显存训练放到远端或独立环境。
```

---

## 3. 输入输出对比

| 模型 | 输入 | 输出 | 关键坑 |
|------|------|------|--------|
| ACT | state/image history | action chunk | chunk 长度、CVAE KL、temporal aggregation |
| Diffusion Policy | observation + noisy action sequence | denoised action sequence | action normalization、采样步数、控制频率 |
| SmolVLA | multi-camera image + state + language | continuous action chunk | backbone cache、task text、LeRobot schema |
| OpenVLA | image + language | robot action | 7B 权重、transformers/flash-attn 版本、动作反归一化 |
| pi0/pi0.5 | multimodal observation + prompt | continuous action chunk | norm stats、policy server、OpenPI env patch |

---

## 4. 推荐 PPT 图

```text
传统 IL:      observation -> policy -> action
Diffusion:    observation + noise -> denoise action sequence
VLA:          image + language + state -> action chunk
World Model:  state/action -> predicted future -> select action
Tactile VLA:  image + tactile + force + language -> safer action
```

建议把这一页放在 PPT 的“策略模型演进”部分。

---

## 5. 当前本地状态

| 项目 | 状态 | 路径 |
|------|------|------|
| SmolVLA base/libero | 已下载，policy load 通过 | `checkpoints/hf/lerobot__smolvla_*` |
| ACT ALOHA 权重 | 已下载，policy load 通过 | `checkpoints/hf/lerobot__act_aloha_sim_transfer_cube_human` |
| Diffusion PushT 权重 | 已下载，policy load 通过 | `checkpoints/hf/lerobot__diffusion_pusht` |
| OpenVLA 官方仓库 | 已下载 | `third_party/openvla` |
| OpenPI 官方仓库 | 已下载 | `third_party/openpi` |
| LeRobot 官方仓库 | 已下载 | `third_party/lerobot` |

核验命令：

```bash
cd /home/ubuntu2204/projects/vla
conda run --no-capture-output -n vla python scripts/model_weight_manager.py load-policy --model smolvla-libero --device cpu
conda run --no-capture-output -n vla python scripts/model_weight_manager.py visualize-demo
```

---

## 6. 参考入口

```text
SmolVLA blog: https://huggingface.co/blog/smolvla
SmolVLA docs: https://huggingface.co/docs/lerobot/smolvla
OpenVLA repo: https://github.com/openvla/openvla
OpenPI repo: https://github.com/Physical-Intelligence/openpi
DP3 project: https://3d-diffusion-policy.github.io/
```

