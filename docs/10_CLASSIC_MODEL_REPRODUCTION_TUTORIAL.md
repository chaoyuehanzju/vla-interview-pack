# 经典模型本地复现与可视化教程

> 更新: 2026-05-05  
> 当前状态: BC、ACT、Diffusion Policy、MPC-CEM 已完成本地轻量复现，并生成可视化素材。  
> 最新策略: 本地训练只做 smoke/教学；展示优先使用已下载的官方 ACT、Diffusion Policy、SmolVLA 权重。  
> 重要边界: 本教程是本地教学/接口复现；正式论文级复现优先使用 `third_party/act`、`third_party/diffusion_policy`、`third_party/lerobot` 等官方仓库和 checkpoint。

---

## 1. 先说清楚：现在复现到了哪一级

| 类别 | 状态 | 说明 |
|------|------|------|
| FK/IK/Jacobian | 已跑通 | 机器人运动学基础，输出 `outputs/ik_trajectory.png` |
| RRT/RRT* | 已跑通 | 运动规划基础，输出 `outputs/rrt_planning.png` |
| PID/阻抗控制 | 已跑通 | 控制器接口和向量计算通过 |
| MPC-CEM | 已跑通 | 新增 `04_control/mpc_controller.py` |
| BC | 已跑通轻量训练 | 新增统一复现实验，保存 checkpoint 和 loss |
| ACT | 已跑通轻量训练 | 预测 action chunk，生成 rollout |
| Diffusion Policy | 已跑通轻量训练 | DDPM 条件去噪生成 action chunk |
| PPO/SAC | 接口 forward 通过 | 还没有做长时间环境训练曲线，下一阶段做 PushT/低维环境 |
| SmolVLA/OpenVLA/OpenPI | 路线和环境已规划 | 真实大模型权重/训练尚未全量执行，受 8GB 显存约束 |

这份教程先教你跑“经典机器人学习模型”的本地复现。权重优先和大模型 VLA 路线看：

```text
docs/13_WEIGHTS_FIRST_INFERENCE_GUIDE.md
docs/07_VLA_MODEL_REPRODUCTION_GUIDE.md
```

如果你的目标是录视频和准备 PPT，先运行：

```bash
conda run -n vla python scripts/model_weight_manager.py load-policy --model act-aloha-cube --device cpu
conda run -n vla python scripts/model_weight_manager.py load-policy --model diffusion-pusht --device cpu
xdg-open outputs/model_weights/official_assets/act_aloha_demo.gif
xdg-open outputs/model_weights/official_assets/diffusion_pusht_replay.mp4
```

---

## 2. 一键复现 BC / ACT / Diffusion Policy / MPC

在项目根目录执行。注意，这一步现在只是教学复现，不是主要展示路线：

```bash
cd /home/ubuntu2204/projects/vla
conda run -n vla python scripts/reproduce_classic_models.py
```

当前默认参数会训练：

```text
BC:              单步行为克隆
ACT:             action chunking transformer
DiffusionPolicy: 条件扩散动作序列生成
MPC-CEM:         基于已知动力学的模型预测控制
```

任务是一个轻量 2D reaching：

```text
observation = [x, y, goal_x, goal_y, error_x, error_y]
action      = [vx, vy]
dynamics    = position[t+1] = position[t] + dt * action[t]
```

它不是论文级大规模 benchmark，但是真实训练、真实推理、真实可视化，适合作为第一层复现和面试讲解材料。

如果目标是“严格复现论文/官方结果”，请按这个优先级：

```text
ACT: third_party/act
Diffusion Policy: third_party/diffusion_policy
LeRobot ACT/DP/SmolVLA: third_party/lerobot
robomimic/robosuite/LIBERO/ManiSkill: third_party 对应官方仓库
```

本脚本只用于统一理解输入输出、训练曲线、rollout 和 PPT 可视化。

---

## 3. 运行结果

本轮已跑通的结果：

```text
Expert           final_distance=0.0000 success=True
BC               final_distance=0.0144 success=True
ACT              final_distance=0.0079 success=True
DiffusionPolicy  final_distance=0.0416 success=True
MPC-CEM          final_distance=0.0232 success=True
```

输出目录：

```text
outputs/classic_models/
```

核心文件：

| 文件 | 用途 |
|------|------|
| `loss_curves.png` | BC/ACT/Diffusion Policy 训练损失曲线 |
| `trajectory_comparison.png` | Expert、BC、ACT、DP、MPC 轨迹对比 |
| `final_distance_bar.png` | 末端目标误差柱状图 |
| `classic_model_rollouts.mp4` | 轨迹 rollout 视频 |
| `rollout_summary.json` | 指标 JSON，可直接放 PPT 表格 |

checkpoint 目录：

```text
checkpoints/classic_models/
```

注意：`checkpoints/` 已加入 `.gitignore`，不要提交大权重。

---

## 4. 快速 smoke test

如果你只是检查脚本是否能跑，不想等训练：

```bash
conda run -n vla python scripts/reproduce_classic_models.py \
  --episodes 16 \
  --steps 12 \
  --horizon 4 \
  --epochs 2 \
  --batch-size 64 \
  --diffusion-steps 4 \
  --rollout-steps 12 \
  --device cpu \
  --output-dir outputs/classic_models_smoke \
  --checkpoint-dir checkpoints/classic_models_smoke
```

这个只验证代码链路，不要求模型效果好。

---

## 5. 看图和视频

用系统默认播放器：

```bash
xdg-open outputs/classic_models/trajectory_comparison.png
xdg-open outputs/classic_models/loss_curves.png
xdg-open outputs/classic_models/classic_model_rollouts.mp4
```

如果你在 VSCode：

```text
直接打开 outputs/classic_models/ 下的 png/mp4/json
```

PPT 建议放法：

| PPT 页 | 放什么 |
|--------|--------|
| 算法对比页 | `trajectory_comparison.png` |
| 训练页 | `loss_curves.png` |
| 结果页 | `final_distance_bar.png` |
| 视频页 | `classic_model_rollouts.mp4` |
| 工程页 | `rollout_summary.json` 的指标表 |

---

## 6. 每个模型怎么讲

### 6.1 BC

一句话：

```text
BC 把专家示教当监督学习，直接最小化 policy(s) 和 expert_action 的 MSE。
```

代码位置：

```text
05_rl_il/bc_trainer.py
scripts/reproduce_classic_models.py::train_bc
```

面试重点：

```text
优点是简单、样本效率高；缺点是 covariate shift，一旦策略走到专家没见过的状态，误差会滚雪球。
```

### 6.2 ACT

一句话：

```text
ACT 不只预测下一步动作，而是一次预测未来 action chunk，执行时可以减少逐步误差累积。
```

代码位置：

```text
05_rl_il/act_trainer.py
scripts/reproduce_classic_models.py::train_act
```

面试重点：

```text
在真实机器人中，action chunk 还能让动作更平滑；原论文 ACT 还结合 CVAE 建模多模态动作。
当前本地轻量版保留了 Transformer + chunk prediction 主线。
```

### 6.3 Diffusion Policy

一句话：

```text
Diffusion Policy 把动作序列看成生成对象，训练去噪网络从 noisy action chunk 恢复专家动作。
```

代码位置：

```text
05_rl_il/diffusion_policy_trainer.py
scripts/reproduce_classic_models.py::train_diffusion
```

面试重点：

```text
它比普通 MLP 更适合表达多模态动作分布，但推理要多步 denoise，实时性需要 DDIM、蒸馏或异步推理优化。
```

### 6.4 MPC-CEM

一句话：

```text
MPC 每一步都基于当前状态向前预测多个候选动作序列，选代价最低的序列，只执行第一步。
```

代码位置：

```text
04_control/mpc_controller.py
scripts/reproduce_classic_models.py::rollout
```

面试重点：

```text
MPC 的强项是可解释、约束好加、能用模型滚动优化；弱点是依赖动力学模型和实时优化速度。
```

---

## 7. 参数怎么调

更快：

```bash
conda run -n vla python scripts/reproduce_classic_models.py --epochs 20 --episodes 64
```

效果更稳：

```bash
conda run -n vla python scripts/reproduce_classic_models.py \
  --episodes 256 \
  --epochs 100 \
  --diffusion-steps 16
```

只用 CPU：

```bash
conda run -n vla python scripts/reproduce_classic_models.py --device cpu
```

指定 GPU：

```bash
conda run -n vla python scripts/reproduce_classic_models.py --device cuda
```

---

## 8. 和真实 PushT / LeRobot 的关系

当前 toy reaching 的意义：

```text
先确认算法本身、训练曲线、rollout 可视化、checkpoint 保存、指标记录都能跑通。
```

下一步迁移到 PushT / LeRobot：

| 当前 toy | PushT/LeRobot |
|----------|---------------|
| 6 维低维 obs | 图像 + state |
| 2 维 action | PushT 2D 或机械臂 7D action |
| expert_action 函数 | 遥操作/公开数据集示教 |
| 简单 dynamics | MuJoCo/gymnasium environment |
| MPC 已知模型 | 学习模型或只做 baseline |

推荐顺序：

1. 用 `scripts/reproduce_classic_models.py` 理解算法和图表。
2. 用 `03_simulation/test_pusht.py` 理解环境。
3. 用 `05_rl_il/lerobot_dataset.py mock=True` 理解数据格式。
4. 下载小型 LeRobot 数据集，训练 BC。
5. 替换为 ACT/Diffusion Policy。
6. 最后接 SmolVLA/OpenVLA。

---

## 9. 学完后你要能回答

| 问题 | 你要答到 |
|------|----------|
| BC 为什么会失败？ | covariate shift 和 compounding error |
| ACT 为什么预测动作块？ | 减少闭环误差滚动，提升动作平滑性 |
| Diffusion Policy 为什么适合机器人？ | 动作多模态、接触任务不唯一、去噪生成表达力强 |
| MPC 和学习策略区别？ | MPC 有模型和优化，policy 是前向推理；一个可解释，一个速度快 |
| VLA 和这些算法关系？ | VLA 是更强的条件策略层，底层仍要落到 action、控制和仿真验证 |
