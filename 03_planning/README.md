# 03_planning - 路径规划与轨迹规划

## 文件说明

| 文件 | 描述 |
|------|------|
| `rrt_planner.py` | RRT/RRT* 路径规划算法实现 |
| `prm_planner.py` | PRM (概率路图) 规划器 (待实现) |
| `trajectory_generator.py` | 轨迹生成 (三次/五次多项式, B-spline) |

## 核心算法

- **RRT**: 快速探索随机树，概率完备
- **RRT***: 渐进最优，通过重连优化
- **PRM**: 先构建路图再查询，适合多查询

## 演示

```bash
cd /home/ubuntu2204/projects/vla
python 03_planning/rrt_planner.py
# 输出: outputs/rrt_demo.png