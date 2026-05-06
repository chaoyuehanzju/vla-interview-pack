# 策略效果与长视频升级记录

> 日期: 2026-05-06  
> 目的: 修复“视频太短、策略效果不好”的问题，把展示素材从链路 smoke 升级为成功策略 rollout。

## 1. 问题定位

之前的视频分两类：

| 文件 | 真实用途 | 不适合展示的原因 |
|------|----------|------------------|
| `outputs/maniskill/random_action_pushcube/0.mp4` | ManiSkill 环境和渲染链路检查 | 随机动作，不是策略推理 |
| `outputs/maniskill/ppo_vla_smoke/test_videos/0.mp4` | PPO 训练脚本 smoke test | 只有 5120 steps，不足以学会任务 |
| `outputs/robosuite/random_lift_panda.mp4` | robosuite/MuJoCo 环境链路检查 | 随机动作，不是 learned policy |

结论：它们可以放进工程自检页，但不要放进面试 PPT 的“算法效果”部分。

## 2. 已升级成果

| 路线 | 官方来源 | 任务 | 指标 | 可录制素材 |
|------|----------|------|------|------------|
| ManiSkill motion planning | `haosulab/ManiSkill` | PickCube-v1 | 3/3 success | `outputs/maniskill/motionplanning_pickcube_long/pickcube_success_slow_concat.mp4` |
| ManiSkill motion planning | `haosulab/ManiSkill` | PushCube-v1 | 3/3 success | `outputs/maniskill/motionplanning_pushcube_long/pushcube_success_slow_concat.mp4` |
| ManiSkill PPO | `examples/baselines/ppo/ppo.py` | PushCube-v1 | final eval 20/20 success | `outputs/maniskill/ppo_pushcube_2m_official/ppo_pushcube_2m_success_slow_concat.mp4` |
| robomimic BC | `ARISE-Initiative/robomimic` | Lift / Panda | epoch 100 rollout success_rate=1.0 | `outputs/robomimic/robomimic_lift_bc_epoch100_success_slow.mp4` |

## 3. 关键指标

ManiSkill PPO 2M final eval:

```text
eval_success_once_mean: 1.0
eval_success_at_end_mean: 1.0
eval_return_mean: 41.7614
eval_episode_len_mean: 50.0
evaluated episodes: 20
```

robomimic BC Lift:

```text
dataset: robomimic Lift PH low_dim v1.5
trajectories: 200
transitions: 9666
epoch 80 rollout success_rate: 1.0
epoch 100 rollout success_rate: 1.0
final train action loss: 0.02198
```

## 4. 录屏顺序

```bash
cd /home/ubuntu2204/projects/vla

xdg-open outputs/maniskill/motionplanning_pickcube_long/pickcube_success_slow_concat.mp4
xdg-open outputs/maniskill/motionplanning_pushcube_long/pushcube_success_slow_concat.mp4
xdg-open outputs/maniskill/ppo_pushcube_2m_official/ppo_pushcube_2m_success_slow_concat.mp4
xdg-open outputs/robomimic/robomimic_lift_bc_epoch100_success_slow.mp4
```

建议讲解顺序：

```text
1. 官方 motion planning: 展示任务完成上限和环境真实性
2. PPO 2M: 展示强化学习从 smoke 升级到成功策略
3. robomimic BC: 展示官方示教数据 -> 模仿学习 -> robosuite 推理
4. 对比旧 random/smoke: 解释工程自检和算法复现的区别
```

## 5. 下一步

| 优先级 | 任务 | 目标 |
|--------|------|------|
| P0 | robomimic BC-RNN on Lift/Can | 增加时序策略素材 |
| P0 | ManiSkill demonstration dataset -> BC/Diffusion Policy | 从官方成功轨迹训练 IL 策略 |
| P1 | Isaac Lab runtime | 跑 Franka RL/IL/sim2sim，并录 Isaac GUI |
| P1 | ROS2 control + Gazebo | 让 MoveIt 规划轨迹驱动仿真机器人 |
