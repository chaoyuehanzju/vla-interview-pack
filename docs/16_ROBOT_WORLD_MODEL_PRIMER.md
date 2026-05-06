# 具身世界模型入门与本地 Smoke Demo

> 更新: 2026-05-05  
> 目标: 用一个轻量状态预测 demo 解释“世界模型如何辅助机器人策略”，并为后续 VLA + planning / VLA + RL 留接口。

---

## 1. 世界模型是什么

机器人世界模型可以理解成一个可学习的预测器：

```text
给定当前观测、机器人状态、动作和语言目标，预测未来状态/图像/奖励/可达性。
```

它和 VLA 的关系：

```text
VLA: 根据图像和语言直接输出动作
World Model: 预测动作执行后的未来，让策略能先“想一想”
```

面试一句话：

```text
VLA 更像策略网络，世界模型更像可学习的仿真器；两者结合后，可以用预测未来来筛选动作或做规划。
```

---

## 2. 三种常见形式

| 形式 | 输入 | 输出 | 项目落点 |
|------|------|------|----------|
| 状态预测 | state + action | next state / future states | 本地 smoke demo |
| 视频预测 | images + actions | future frames | 面试扩展，不在主环境重训 |
| 奖励/价值预测 | state/action/task | reward/value/success | VLA + RL 后训练 |

本项目先做最稳的小目标：

```text
二维接触任务状态预测：给当前状态和未来动作，预测未来轨迹，并输出图和视频。
```

这个 demo 不宣称复现某篇大模型论文，只用于把世界模型概念讲清楚。

---

## 3. 本地 demo 的输入输出

脚本：

```text
scripts/world_model_smoke.py
```

输入：

```text
state = [x, y, vx, vy, target_x, target_y]
action = [ax, ay]
```

训练目标：

```text
model(state_t, action_t) -> delta_state_t
state_{t+1} = state_t + delta_state_t
```

输出：

```text
outputs/world_model/loss_curve.png
outputs/world_model/trajectory_prediction.png
outputs/world_model/world_model_prediction.mp4
outputs/world_model/world_model_summary.json
```

---

## 4. 运行命令

```bash
cd /home/ubuntu2204/projects/vla
conda run --no-capture-output -n vla python scripts/world_model_smoke.py --epochs 12 --sequences 512 --steps 40 --device cpu
```

快速检查：

```bash
xdg-open outputs/world_model/trajectory_prediction.png
xdg-open outputs/world_model/world_model_prediction.mp4
```

录屏讲法：

```text
这里我没有直接训练大规模视频模型，而是先用状态预测 smoke test 建立世界模型接口。
它能根据动作递推未来轨迹，后续可以替换成图像预测、latent dynamics 或 reward/value model。
```

---

## 5. 和规划/RL/VLA 的连接

| 连接方向 | 具体做法 | 对应面试说法 |
|----------|----------|--------------|
| World Model + MPC | 用模型预测多个 action sequence 的未来，选代价最低的 | 学习模型替代手写动力学 |
| World Model + RL | 用预测奖励/终止状态做 value learning 或 imagination rollout | 降低真实交互成本 |
| World Model + VLA | VLA 生成候选动作，世界模型预测可行性 | 把语言策略和物理预测结合 |
| World Model + Sim2Real | 在真实小数据上校准预测误差 | 用真实残差修正仿真偏差 |

---

## 6. 未来扩展路线

```text
P0: 当前 scripts/world_model_smoke.py 状态预测
P1: PushT 状态预测，输入 9D state + 2D action
P2: image latent world model，预测 encoder latent
P3: VLA candidate action + world model scorer
P4: RL fine-tuning，用 reward/value 筛选 VLA 动作
```

不要一开始就追求大规模视频生成。面试里更重要的是把问题定义、接口和工程约束讲清楚。

---

## 7. 面试问答卡

| 问题 | 回答骨架 |
|------|----------|
| 世界模型和仿真器区别？ | 仿真器是手写物理/渲染，世界模型是从数据中学习预测规律 |
| 为什么机器人需要世界模型？ | 真实交互昂贵且有风险，预测未来可以降低试错成本 |
| 它怎么帮助 VLA？ | VLA 给动作候选，世界模型评估执行后是否更接近目标 |
| 为什么先做状态预测？ | 成本低、可验证、接口清晰，适合项目第一版 |
| 主要风险是什么？ | 长期滚动预测误差累积，分布外动作会导致模型幻觉 |

