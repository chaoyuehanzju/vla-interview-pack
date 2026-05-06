# 触觉/力融合 VLA 入门与项目落地

> 更新: 2026-05-05  
> 目标: 把“视觉 + 语言 + 动作”的 VLA 项目扩展到接触任务，让面试叙事从看见物体升级为理解接触状态。

---

## 1. 为什么要补触觉/力

视觉能告诉机器人“物体在哪里、是什么形状、该往哪里动”，但很多操作成败发生在接触瞬间：

```text
夹爪是否真的夹住
物体是否在滑动
插孔是否卡住
柔性物体是否被压坏
接触力是否过大
```

所以触觉/力融合适合作为本项目的高级亮点。它不是替代 VLA，而是给 VLA 增加一类视觉看不见的状态变量。

面试一句话：

```text
VLA 解决“看图和听指令后该做什么”，触觉和力解决“接触过程中有没有真的做对”。
```

---

## 2. 常见传感器与数据形式

| 类别 | 典型设备 | 数据形态 | 适合任务 |
|------|----------|----------|----------|
| 视觉触觉 | GelSight, DIGIT, OmniTact | RGB/Depth-like tactile image | 抓取稳定性、滑移检测、材质/形变识别 |
| 力/力矩 | Wrist F/T sensor, joint torque | `Fx,Fy,Fz,Tx,Ty,Tz` | 插拔、装配、阻抗控制、接触安全 |
| 本体感觉 | joint position/velocity/current | 低维状态向量 | 动作闭环、异常检测 |
| 仿真触觉 | TACTO, Taxim | tactile image 或 marker motion | 低成本原型验证 |

本项目已有：

```text
04_control/impedance_controller.py
third_party/tacto/
third_party/Taxim/
third_party/digit-interface/
third_party/sparsh/
07_interview/视触觉/
```

下一步真实复现优先级：

```text
先用 TACTO/Taxim 看懂视觉触觉数据 -> 再写 schema -> 再考虑接入真实 DIGIT/GelSight 或力矩数据
```

---

## 3. TACTO 在项目里的定位

TACTO 是视觉触觉传感器仿真器，官方仓库已在 `third_party/tacto/`。它依赖 PyBullet 和渲染后端，适合演示 DIGIT/OmniTact 类传感器在接触时产生的 tactile image。

本机建议先不把 TACTO 装进主环境，因为 headless 渲染常涉及 PyOpenGL/EGL/OSMesa。当前项目更稳的路线是：

```text
1. 先跑 PyBullet quickstart，确认基础物理和视频录制
2. 再新建隔离环境安装 TACTO
3. 用官方 examples/demo_pybullet_digit.py 录 tactile image
4. 把 tactile image 作为 observation.tactile 接到 VLA schema
```

隔离环境建议：

```bash
cd /home/ubuntu2204/projects/vla/third_party/tacto
conda create -n tacto_vla python=3.8 -y
conda run -n tacto_vla pip install -e .
conda run -n tacto_vla pip install -r requirements/examples.txt
```

如果在无显示器环境中失败，先不要硬改主环境，记录为：

```text
TACTO 仿真器已下载；基础 PyBullet 可视化链路已跑通；TACTO 需要独立处理 headless renderer。
```

---

## 4. 触觉 + VLA 的统一数据 schema

建议用 LeRobot 风格向外扩展，而不是另起格式：

```json
{
  "observation.image.front": "uint8[H,W,3]",
  "observation.image.wrist": "uint8[H,W,3]",
  "observation.tactile.left": "uint8[Ht,Wt,3]",
  "observation.tactile.right": "uint8[Ht,Wt,3]",
  "observation.state": "float32[robot_state_dim]",
  "observation.force_torque": "float32[6]",
  "task": "pick up the cube without slipping",
  "action": "float32[action_dim]"
}
```

输入融合有三种层次：

| 融合层次 | 做法 | 优点 | 风险 |
|----------|------|------|------|
| Early fusion | RGB/tactile 一起编码 | 信息最完整 | 训练成本高，模态缺失敏感 |
| Mid fusion | 各模态 encoder 后拼接 token | 最适合 VLA | 需要设计 token 对齐 |
| Late fusion | VLA 输出动作后由力控修正 | 工程稳 | 触觉只做安全/闭环，表达力较弱 |

本项目第一版推荐：

```text
SmolVLA/OpenVLA 负责视觉语言动作；
阻抗控制 + force threshold 负责接触安全；
触觉 encoder 先作为可选 observation 分支。
```

---

## 5. 和经典控制的连接

触觉/力不是只给神经网络看的，它也能直接进入控制器。

示例讲法：

```text
在自由空间阶段，我可以用 VLA/DP 输出期望末端轨迹；
进入接触阶段后，用力/力矩传感器估计接触状态；
阻抗控制把轨迹跟踪改成柔顺交互，避免硬碰撞；
如果 tactile image 检测到滑移，则提高夹爪力或重新抓取。
```

对应本项目路径：

```text
04_control/impedance_controller.py
docs/02_ALGORITHM_LECTURES.md
docs/15_TACTILE_FORCE_VLA_PRIMER.md
```

---

## 6. 面试问答卡

| 问题 | 回答骨架 |
|------|----------|
| 为什么视觉不够？ | 视觉遮挡、接触力、滑移和柔性形变常不可见，触觉能补接触状态 |
| 触觉如何接入 VLA？ | 作为额外 observation encoder，编码成 tactile token，与 image/language/state token 融合 |
| 力控和 VLA 谁负责安全？ | VLA 给高层动作意图，低层阻抗/力阈值负责实时接触安全 |
| TACTO 的价值是什么？ | 用 PyBullet + tactile renderer 低成本验证视觉触觉管线和数据格式 |
| 最大工程坑是什么？ | 触觉仿真不等于真实接触动力学，Sim2Real 要做标定、噪声建模和真实小数据微调 |

---

## 7. 本地执行顺序

```bash
cd /home/ubuntu2204/projects/vla

# 先确认基础仿真和可视化链路
conda run --no-capture-output -n vla python 03_simulation/pybullet_quickstart.py

# 生成项目素材索引
conda run --no-capture-output -n vla python scripts/make_project_dashboard.py
```

TACTO 先作为官方仓库储备和面试知识点，不建议现在塞进主环境。

---

## 8. 参考入口

```text
官方仓库: https://github.com/facebookresearch/tacto
论文页面: https://arxiv.org/abs/2012.08456
本地仓库: third_party/tacto/
```

