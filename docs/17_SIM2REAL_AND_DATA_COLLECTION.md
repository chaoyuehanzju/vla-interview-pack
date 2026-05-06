# 仿真、Sim2Real 与数据采集操作手册

> 更新: 2026-05-05  
> 目标: 把 MuJoCo/PyBullet/Isaac/LIBERO/ManiSkill 等仿真工具放到同一张地图里，并给后续录屏、采集、微调留清晰入口。

---

## 1. 仿真软件怎么选

| 工具 | 优势 | 局限 | 本项目定位 |
|------|------|------|------------|
| MuJoCo | 接触动力学稳定，机器人控制常用 | 大规模并行和照片级渲染较弱 | 主环境地基 |
| PyBullet | 安装轻、URDF 友好、入门快 | 精度和现代学习生态弱于 MuJoCo/Isaac | 快速补仿真多样性 |
| Isaac Lab | GPU 并行、强化学习和传感器生态强 | 安装重，依赖 Isaac Sim/驱动 | 独立重环境路线 |
| robosuite | 操作任务和 MuJoCo 机器人封装好 | 任务生态相对固定 | 操作任务参考 |
| LIBERO | 长时序语言任务和 VLA benchmark | 依赖链复杂 | SmolVLA/OpenVLA rollout 目标 |
| ManiSkill | 多任务 manipulation benchmark | sapien/渲染依赖需要单独处理 | 可作为后续强化 benchmark |

当前执行策略：

```text
主环境只保证 MuJoCo + PyBullet + LeRobot/SmolVLA 稳；
Isaac Lab、OpenVLA、OpenPI、TACTO 走 third_party 或独立环境。
```

---

## 2. 本地 PyBullet 快速可视化

脚本：

```text
03_simulation/pybullet_quickstart.py
```

运行：

```bash
cd /home/ubuntu2204/projects/vla
conda run --no-capture-output -n vla python 03_simulation/pybullet_quickstart.py --steps 180
```

输出：

```text
outputs/pybullet/pybullet_quickstart.mp4
outputs/pybullet/pybullet_quickstart_summary.json
```

讲法：

```text
我用 PyBullet 做了一个无 GUI 的快速物理和渲染验证，说明项目不只绑定 MuJoCo；
后续 TACTO 视觉触觉也可以接在 PyBullet 上。
```

---

## 3. Sim2Real 的核心问题

Sim2Real 不是“仿真越真实越好”这么简单，而是要控制误差来源。

| 误差来源 | 例子 | 对策 |
|----------|------|------|
| 几何误差 | 夹爪尺寸、相机位姿、桌面高度不准 | 标定、URDF/MJCF 修正 |
| 动力学误差 | 摩擦、质量、阻尼不同 | system identification |
| 视觉误差 | 光照、背景、材质、相机噪声 | domain randomization |
| 控制误差 | 延迟、频率、控制器差异 | latency compensation |
| 数据误差 | 示教质量不一致、动作尺度不匹配 | 数据清洗、归一化、重采样 |

面试一句话：

```text
Sim2Real 的本质是让策略学到对真实误差不敏感的表示，同时用少量真实数据校准关键误差。
```

---

## 4. 数据采集最小闭环

推荐以后按这个表采集，不要只保存视频。

| 字段 | 必要性 | 示例 |
|------|--------|------|
| `episode_index` | 必须 | 第几条示教 |
| `timestamp` | 必须 | 同步多模态数据 |
| `observation.image.*` | 必须 | front/wrist camera |
| `observation.state` | 必须 | joint/eef/gripper |
| `observation.force_torque` | 推荐 | 接触任务必备 |
| `observation.tactile.*` | 可选 | DIGIT/GelSight |
| `action` | 必须 | joint/eef delta |
| `task` | 必须 | 自然语言任务描述 |
| `success` | 推荐 | 评估与筛选 |

最小 LeRobot 风格流程：

```text
采集 episode -> 检查图像和 action 维度 -> 统计归一化 -> 小步微调 -> rollout 录像 -> 失败样本回灌
```

---

## 5. SpaceMouse / 遥操作路线

课程式大作业常会要求遥操作采集。当前项目可以这样讲：

```text
第一版用键盘/脚本生成 PushT 或仿真示教；
第二版接 SpaceMouse 或手柄控制末端位姿；
第三版保存为 LeRobot dataset，用 ACT/DP/SmolVLA 做轻量微调。
```

真实操作注意：

```text
先限速，再限工作空间；
先空载，再接触；
先 recording dry-run，再正式采集；
每条 episode 记录失败原因，不要只保留成功样本。
```

---

## 6. 录屏素材 checklist

每次复现一个模型，至少保留四类素材：

```text
1. 运行命令截图或日志摘要
2. 输入/输出 schema
3. 训练曲线或 policy load summary
4. rollout/replay 视频
```

本项目统一索引：

```bash
conda run --no-capture-output -n vla python scripts/make_project_dashboard.py
```

生成：

```text
outputs/project_dashboard.md
09_visualization/ppt_asset_index.md
```

---

## 7. 推荐执行顺序

```bash
cd /home/ubuntu2204/projects/vla

conda run --no-capture-output -n vla python scripts/verify_all.py
conda run --no-capture-output -n vla python 03_simulation/pybullet_quickstart.py
conda run --no-capture-output -n vla python scripts/world_model_smoke.py --epochs 12 --sequences 512 --steps 40
conda run --no-capture-output -n vla python scripts/model_weight_manager.py visualize-demo
conda run --no-capture-output -n vla python scripts/make_project_dashboard.py
```

---

## 8. 参考入口

```text
PyBullet quickstart: https://github.com/bulletphysics/bullet3/blob/master/docs/pybullet_quickstart_guide/PyBulletQuickstartGuide.md.html
Isaac Lab docs: https://isaac-sim.github.io/IsaacLab/
TACTO: https://github.com/facebookresearch/tacto
LeRobot SmolVLA: https://huggingface.co/docs/lerobot/smolvla
```
