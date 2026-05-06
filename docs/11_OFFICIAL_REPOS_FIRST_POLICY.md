# 官方开源仓库优先策略

> 更新: 2026-05-05  
> 原则: 能用官方/标准开源实现，就不要自己重新造轮子。

---

## 1. 总原则

本项目后续复现按这个优先级执行：

```text
官方论文/项目仓库 > 社区高质量复现 > LeRobot/robomimic 等标准框架 > 本地最小胶水代码
```

本地代码只做三类事情：

| 类型 | 可以做 | 不应该做 |
|------|--------|----------|
| glue code | 路径适配、配置生成、统一入口、结果收集 | 重写论文核心算法 |
| smoke test | 小数据快速检查环境/接口 | 宣称等价论文结果 |
| visualization | 把官方输出转成图表/视频/PPT 素材 | 用 toy 结果冒充 benchmark |

---

## 2. 当前已下载/应使用的官方仓库

| 方向 | 官方/标准仓库 | 本地路径 | 用途 |
|------|---------------|----------|------|
| LeRobot/SmolVLA/ACT/DP | `huggingface/lerobot` | `third_party/lerobot` | 低成本机器人数据、训练、策略 |
| ACT | `tonyzhaozh/act` | `third_party/act` | ALOHA/ACT 原始实现 |
| Diffusion Policy | `real-stanford/diffusion_policy` | `third_party/diffusion_policy` | RSS 2023 官方实现 |
| OpenVLA | `openvla/openvla` | `third_party/openvla` | 经典 7B VLA |
| OpenPI | `Physical-Intelligence/openpi` | `third_party/openpi` | pi0/pi0-FAST/pi0.5 |
| VLA evaluation | `allenai/vla-evaluation-harness` | `third_party/vla-evaluation-harness` | VLA 评测框架 |
| robomimic | `ARISE-Initiative/robomimic` | `third_party/robomimic` | 机器人模仿学习标准框架 |
| robosuite | `ARISE-Initiative/robosuite` | `third_party/robosuite` | MuJoCo 操作 benchmark |
| LIBERO | `Lifelong-Robot-Learning/LIBERO` | `third_party/LIBERO` | 长期/多任务机器人学习 benchmark |
| ManiSkill | `haosulab/ManiSkill` | `third_party/ManiSkill` | GPU 并行机器人仿真 benchmark |
| PythonRobotics | `AtsushiSakai/PythonRobotics` | `third_party/PythonRobotics` | 经典规划/控制算法参考 |
| OMPL | `ompl/ompl` | `third_party/ompl` | 运动规划标准库 |
| MuJoCo | `google-deepmind/mujoco` | `third_party/mujoco` | 物理仿真引擎源码 |

---

## 3. 本地脚本的定位

以下脚本保留，但定位必须讲清楚：

| 文件 | 定位 |
|------|------|
| `scripts/verify_all.py` | 本地工程健康检查，不是算法 benchmark |
| `scripts/reproduce_classic_models.py` | 教学/接口 smoke reproduction，用于理解 BC/ACT/DP/MPC 数据流 |
| `06_vla/unified_vla_inference.py` | 统一推理入口和 JSON schema，重模型推理仍调用官方 backend |
| `04_control/mpc_controller.py` | MPC 概念 baseline；正式规划优先看 OMPL/PythonRobotics |

面试时讲法：

```text
我没有重新发明 ACT/Diffusion/OpenVLA，而是拉取官方仓库作为主复现对象。
本地代码主要负责环境自检、统一输入输出、可视化和面试素材整理。
```

---

## 4. 复现执行规范

每复现一个模型/算法，必须记录：

```text
官方仓库:
本地路径:
commit hash:
官方 README 命令:
本机实际命令:
改动文件:
输出路径:
显存/时间:
失败原因:
解决方案:
面试讲法:
```

禁止：

```text
不读官方 README 就自己写训练脚本
把 toy script 说成论文完整复现
把第三方仓库直接改乱且不记录
把大权重/cookie/token 提交到 Git
```

---

## 5. 下一步官方复现顺序

| 顺序 | 任务 | 原因 |
|------|------|------|
| 1 | LeRobot ACT/SmolVLA 官方 quickstart | 和当前环境最兼容 |
| 2 | `third_party/act` 官方 ALOHA/ACT 脚本阅读和最小运行 | ACT 面试常考 |
| 3 | `third_party/diffusion_policy` 官方 PushT/robomimic 配置 | Diffusion Policy 最经典 |
| 4 | robomimic + robosuite 小 demo | 模仿学习标准生态 |
| 5 | LIBERO + OpenVLA/OpenPI 评测路线 | VLA benchmark |
| 6 | PythonRobotics/OMPL 规划算法对照 | 经典机器人算法补强 |

官方代码下一步交互式运行详见：

```text
docs/12_OFFICIAL_CODE_REPRODUCTION_RUNBOOK.md
```
