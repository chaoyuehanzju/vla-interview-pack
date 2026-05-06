# PPT 与录屏素材索引

> 更新: 2026-05-05  
> 这个文件是人工可读索引；自动检测版由 `scripts/make_project_dashboard.py` 生成到 `outputs/project_dashboard.md`。

---

## 1. 第一批可直接录屏素材

| 类型 | 文件 | 用途 |
|------|------|------|
| 全局自检视频 | `outputs/verify_all/tiny_rollout.mp4` | 证明可视化链路稳定 |
| IK 图 | `outputs/ik_trajectory.png` | 运动学页 |
| RRT 图 | `outputs/rrt_planning.png` | 规划页 |
| 经典模型对比视频 | `outputs/classic_models/classic_model_rollouts.mp4` | BC/ACT/DP/MPC 对比 |
| 经典模型曲线 | `outputs/classic_models/loss_curves.png` | 训练 smoke test |
| ACT 官方素材 | `outputs/model_weights/official_assets/act_aloha_demo.gif` | 官方权重复现页 |
| Diffusion 官方素材 | `outputs/model_weights/official_assets/diffusion_pusht_replay.mp4` | Diffusion Policy 页 |
| SmolVLA 素材 | `outputs/model_weights/official_assets/smolvla_base_collage.gif` | VLA 页 |
| PyBullet 快速视频 | `outputs/pybullet/pybullet_quickstart.mp4` | 仿真对比页 |
| 世界模型预测 | `outputs/world_model/world_model_prediction.mp4` | 世界模型页 |

---

## 2. PPT 页到素材映射

| 页 | 标题 | 首选素材 |
|----|------|----------|
| 1 | 项目总览 | `outputs/project_dashboard.md` |
| 2 | 系统架构 | `LEARNING_ROADMAP.md` |
| 3 | 运动学 | `outputs/ik_trajectory.png` |
| 4 | 运动规划 | `outputs/rrt_planning.png` |
| 5 | 仿真系统 | `outputs/pybullet/pybullet_quickstart.mp4` + MuJoCo/PushT 视频 |
| 6 | 控制 | PID/阻抗控制曲线或代码截图 |
| 7 | BC/ACT/DP/MPC | `outputs/classic_models/classic_model_rollouts.mp4` |
| 8 | 官方权重推理 | `outputs/model_weights/official_assets/` |
| 9 | 触觉/力融合 | `docs/15_TACTILE_FORCE_VLA_PRIMER.md` |
| 10 | 世界模型 | `outputs/world_model/trajectory_prediction.png` |
| 11 | Sim2Real/数据采集 | `docs/17_SIM2REAL_AND_DATA_COLLECTION.md` |
| 12 | 总结与岗位匹配 | `docs/09_INTERVIEW_PPT_KNOWLEDGE_SYSTEM.md` |

---

## 3. 一键刷新

```bash
cd /home/ubuntu2204/projects/vla
conda run --no-capture-output -n vla python scripts/verify_all.py
conda run --no-capture-output -n vla python 03_simulation/pybullet_quickstart.py
conda run --no-capture-output -n vla python scripts/world_model_smoke.py --epochs 12 --sequences 512 --steps 40
conda run --no-capture-output -n vla python scripts/model_weight_manager.py visualize-demo
conda run --no-capture-output -n vla python scripts/make_project_dashboard.py
```

