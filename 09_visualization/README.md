# 09_visualization - 可视化工具集

## 文件说明

| 文件 | 描述 |
|------|------|
| `visualizer.py` | 综合可视化工具（训练曲线、3D 轨迹、点云、录像、位姿） |

## 可视化类型

| 工具类 | 功能 | 依赖 |
|--------|------|------|
| `TrainingCurvePlotter` | 训练曲线（loss/reward/success_rate） | matplotlib |
| `TrajectoryVisualizer` | 2D/3D 末端轨迹 | matplotlib |
| `PointCloudVisualizer` | 点云 + 网格 + 坐标系 | open3d |
| `SimulationRecorder` | 仿真视频录制 | opencv-python |
| `PoseVisualizer` | 6-DoF 位姿坐标系 | matplotlib + scipy |

## 演示

```bash
python 09_visualization/visualizer.py
# 输出: outputs/training_curves.png, outputs/trajectory.png, outputs/poses.png