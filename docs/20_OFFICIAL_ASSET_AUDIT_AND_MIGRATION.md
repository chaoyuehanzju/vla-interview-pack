# 官方资产与算法来源迁移记录

> 更新: 2026-05-06  
> 目的: 避免把本地手写 URDF/XML/教学算法误当成官方复现成果。项目展示主线必须来自官方仓库、官方包、官方资产或官方 checkpoint。

## 1. 当前结论

```bash
cd /home/ubuntu2204/projects/vla
python3 scripts/official_source_audit.py
xdg-open outputs/official_sources/source_audit.md
```

当前审计结果：

```text
官方/开源来源: 30 / 30 READY
废弃资产 active code 引用: 0
```

## 2. 已完成替换

| 位置 | 旧来源 | 新来源 |
|------|--------|--------|
| ROS2/RViz 机械臂模型 | `assets/ur5/ur5.urdf` | `/opt/ros/humble/share/ur_description/urdf/ur.urdf.xacro` |
| MoveIt2 URDF/SRDF/规划配置 | 本地 URDF + 本地 SRDF/config | 官方 `ur_description` + 官方 `ur_moveit_config` |
| MoveIt group | `manipulator` | 官方 SRDF group `ur_manipulator` |
| MuJoCo UR5e 模型 | `assets/mujoco_menagerie/...` 的散落拷贝 | `third_party/mujoco_menagerie` sparse checkout |
| MuJoCo 教学入口 | 本地 `assets/ur5/scene_ur5_tabletop.xml` | 官方 Menagerie `universal_robots_ur5e/ur5e.xml` |

## 3. 仍然保留但不能当官方复现的内容

| 路径 | 定位 |
|------|------|
| `scripts/reproduce_classic_models.py` | BC/ACT/Diffusion/MPC 教学 smoke，用来理解数据流和 loss，不是论文级训练复现 |
| `05_rl_il/` | 本地教学实现，用于读代码和面试讲原理 |
| `03_planning/` | 本地教学规划器；正式规划展示走 MoveIt2/OMPL 或 PythonRobotics |
| `04_control/` | 本地教学控制器；正式仿真执行走 ROS2 control、Gazebo/Isaac/ManiSkill/robosuite 上游接口 |
| `assets/ur5/` | deprecated，仅保留作历史对照，不再作为演示入口 |
| `assets/mujoco_menagerie/` | deprecated 的散落拷贝；正式入口使用 `third_party/mujoco_menagerie` |

## 4. 已验证结果

```bash
python3 scripts/ros2_gazebo_demo_runner.py --mode ur5
python3 scripts/moveit2_ur5_demo_runner.py
```

结果文件：

```text
outputs/ros2_stack/ros2_gazebo_demo_results.md
outputs/moveit2/ur5_moveit_plan_result.md
outputs/official_sources/source_audit.md
```

关键结果：

```text
RViz/TF: READY, /joint_states + /tf
MoveIt2: READY, ur_manipulator + RRTConnect, 16 trajectory points
官方来源审计: READY, 30 / 30
```

## 5. 面试表述边界

可以说：

```text
我把本地演示中手写/不可信的 URDF 和 XML 清理掉了，ROS2 使用 Universal Robots 官方 ur_description，MoveIt 使用官方 ur_moveit_config，MuJoCo 使用 google-deepmind/mujoco_menagerie 的 UR5e 模型。我的本地代码只负责启动、桥接、验证和可视化。
```

不要说：

```text
我自己实现的 BC/ACT/Diffusion/RRT/MPC 就是论文完整复现。
```

更准确的说法：

```text
经典算法我保留了教学级 smoke 版本用于理解原理；展示主线使用 LeRobot/ACT/Diffusion Policy/SmolVLA 的官方 checkpoint、官方仿真环境和完整 rollout。
```
