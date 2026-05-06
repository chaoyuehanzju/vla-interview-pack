# 仿真软件栈与论文算法部署手册

> 更新: 2026-05-06  
> 定位: 这份文档高于普通 demo。目标是把论文算法放进真实仿真软件栈里运行：MuJoCo / ROS2 + RViz2 / Gazebo / Isaac Sim / Isaac Lab。

---

## 1. 当前真实状态

| 软件栈 | 当前状态 | 已完成/阻塞 |
|--------|----------|-------------|
| MuJoCo 3.8 | READY | PushT、ALOHA、LIBERO 完整 rollout 已成功 |
| robosuite + LIBERO | READY | SmolVLA + LIBERO task 0 成功，100% success |
| ROS2 Humble | READY | `/opt/ros/humble` 已安装，`ros2`、`rviz2`、`rclpy` 系统 Python 链路通过 |
| RViz2 | READY | `vla_ros2_demo` 已构建；机器人描述改为官方 `ur_description/ur.urdf.xacro`，headless 自检通过 `/joint_states` 和 `/tf` |
| Gazebo Classic 11 | READY | 干净环境可启动，`vla_algorithm_lab.world` 可发布 `/clock` |
| Gazebo ROS 插件 | READY | `gazebo_ros` / `gazebo_ros2_control` 已安装，factory spawn 链路通过 |
| MoveIt2 | READY | `vla_ur5_moveit_config` 只保留本地胶水；URDF/SRDF/OMPL/kinematics 均来自官方 `ur_description` + `ur_moveit_config`，RRTConnect 成功规划 16 点 UR5e 轨迹 |
| ros2_control | READY package | `ros-humble-ros2-control` / `ros-humble-ros2-controllers` 已安装；下一步接 URDF controller 执行轨迹 |
| Nav2 / SLAM Toolbox | READY package | `nav2_bringup` / `slam_toolbox` 已安装；稳定录屏先用 TurtleBot3 Gazebo 运动闭环 |
| ManiSkill | READY | `mani_skill` / `sapien` 已装入 `vla`；官方 motion planning 成功视频、官方 PPO 2M PushCube 成功策略已产出 |
| robosuite | READY | 官方 Lift/Panda/MuJoCo 录屏已产出；本地脚本只做 video glue |
| robomimic | READY | 官方 Lift PH low_dim HDF5 已下载；BC 100 epoch 训练完成，rollout success_rate=1.0 |
| Isaac Sim | MISSING runtime | 不进 `vla` 主环境；需要与 Isaac Lab 匹配的独立环境 |
| Isaac Lab | SOURCE READY | 官方 `isaac-sim/IsaacLab` 已克隆；RL/IL/sim2sim 脚本入口已定位，等待 Isaac Sim runtime |

自检命令：

```bash
cd /home/ubuntu2204/projects/vla
python3 scripts/ros2_stack_doctor.py
xdg-open outputs/ros2_stack/ros2_stack_status.md

python3 scripts/ros2_gazebo_demo_runner.py --mode all
xdg-open outputs/ros2_stack/ros2_gazebo_demo_results.md

python3 scripts/moveit2_ur5_demo_runner.py
xdg-open outputs/moveit2/ur5_moveit_plan_result.md

python3 scripts/official_source_audit.py
xdg-open outputs/official_sources/source_audit.md

python3 scripts/sim_policy_stack_doctor.py
xdg-open outputs/sim_policy_stack/sim_policy_stack_status.md
```

已通过的 ROS2/Gazebo 自动自检：

```text
ur5_rviz_headless: READY
gazebo_vla_world_clock: READY
turtlebot3_gazebo_motion: READY, odom 位移约 0.78 m
ur5_moveit2_ompl: READY, 官方 ur_moveit_config / RRTConnect 规划 16 点轨迹
official_source_audit: READY, 官方/开源来源已核验
sim_policy_stack: READY, ManiSkill motion planning / PPO 2M、robomimic BC、LIBERO 来源已核验；isaacsim runtime 暂缺
```

录屏建议顺序：

```text
1. OBS 或 simplescreenrecorder 开始录屏
2. 播放 ACT ALOHA 慢放视频，讲 action chunk 双臂操作
3. 播放 SmolVLA LIBERO 慢放视频，讲语言条件 VLA 推理
4. 打开 RViz2 UR5，讲 ROS2 topic / joint_states / tf
5. 打开 Gazebo TurtleBot3，讲 /cmd_vel -> /odom 闭环
6. 跑 MoveIt2 自检或打开 UR5 MoveIt RViz，讲 OMPL/RRTConnect 规划
7. 播放 ManiSkill motion planning、ManiSkill PPO 2M、robomimic BC 视频，讲官方算法/官方环境进入仿真闭环
```

---

## 2. ROS2 / RViz2: UR5 TF 与关节状态演示

这条不是算法最终成果，但它是后面 MoveIt2、ros2_control、Gazebo 插件、真实机器人接口的基础。

已新增 ROS2 package：

```text
ros2_ws/src/vla_ros2_demo/
```

它做三件事：

```text
1. 通过 xacro 展开 ROS 官方 ur_description 的 UR5e 模型
2. 自定义节点发布 /joint_states
3. robot_state_publisher 生成 /tf，RViz2 展示 RobotModel + TF
```

重要：旧的 `assets/ur5/ur5.urdf` 和 `assets/ur5/scene_ur5_tabletop.xml` 已标记为 deprecated，本手册不再使用它们作为演示来源。

构建：

```bash
cd /home/ubuntu2204/projects/vla

env -u LD_LIBRARY_PATH -u PYTHONPATH -u CONDA_PREFIX -u CONDA_DEFAULT_ENV \
  bash -lc 'source /opt/ros/humble/setup.bash && cd ros2_ws && colcon build --symlink-install'
```

启动 RViz2：

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH -u CONDA_PREFIX -u CONDA_DEFAULT_ENV \
  bash -lc 'source /opt/ros/humble/setup.bash && source ros2_ws/install/setup.bash && ros2 launch vla_ros2_demo ur5_rviz.launch.py'
```

另开一个终端查看话题：

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH -u CONDA_PREFIX -u CONDA_DEFAULT_ENV \
  bash -lc 'source /opt/ros/humble/setup.bash && source ros2_ws/install/setup.bash && ros2 topic list'

env -u LD_LIBRARY_PATH -u PYTHONPATH -u CONDA_PREFIX -u CONDA_DEFAULT_ENV \
  bash -lc 'source /opt/ros/humble/setup.bash && source ros2_ws/install/setup.bash && ros2 topic echo /joint_states --once'

env -u LD_LIBRARY_PATH -u PYTHONPATH -u CONDA_PREFIX -u CONDA_DEFAULT_ENV \
  bash -lc 'source /opt/ros/humble/setup.bash && source ros2_ws/install/setup.bash && ros2 topic echo /tf --once'
```

已实测话题：

```text
/joint_states
/robot_description
/tf
/tf_static
/rosout
```

注意：ROS2 Humble 绑定系统 Python 3.10，不要用 Anaconda Python 3.13 直接 import `rclpy`。必须用上面的 clean prefix。

官方来源核验：

```bash
cd /home/ubuntu2204/projects/vla
python3 scripts/official_source_audit.py
xdg-open outputs/official_sources/source_audit.md
```

当前审计结果：

```text
官方/开源来源: 35 / 35 READY
ROS2 URDF: /opt/ros/humble/share/ur_description/urdf/ur.urdf.xacro
MoveIt SRDF: /opt/ros/humble/share/ur_moveit_config/srdf/ur.srdf.xacro
MuJoCo UR5e: third_party/mujoco_menagerie/universal_robots_ur5e/ur5e.xml
ManiSkill motion planning evidence: outputs/maniskill/motionplanning_pickcube_long/pickcube_success_slow_concat.mp4
ManiSkill PPO 2M evidence: outputs/maniskill/ppo_pushcube_2m_official/ppo_pushcube_2m_success_slow_concat.mp4
robomimic BC evidence: outputs/robomimic/robomimic_lift_bc_epoch100_success_slow.mp4
robosuite evidence: outputs/robosuite/random_lift_panda.mp4
旧 assets/ur5: deprecated，本地代码不再引用
```

---

## 3. Gazebo Classic: 算法实验 world

已新增 world：

```text
ros2_ws/src/vla_ros2_demo/worlds/vla_algorithm_lab.world
```

内容：

```text
桌面 + 红色 cube + 绿色 goal zone
```

启动 Gazebo GUI：

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH -u CONDA_PREFIX -u CONDA_DEFAULT_ENV \
  gazebo ros2_ws/src/vla_ros2_demo/worlds/vla_algorithm_lab.world
```

启动 Gazebo server 自检：

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH -u CONDA_PREFIX -u CONDA_DEFAULT_ENV \
  gazebo --server --verbose ros2_ws/src/vla_ros2_demo/worlds/vla_algorithm_lab.world
```

已实测：

```text
Gazebo server 可以启动并连接 master: http://127.0.0.1:11345
```

如果不去掉 Anaconda 环境变量，`gazebo` 可能报：

```text
symbol lookup error: /lib/libgdal.so.30: undefined symbol: TIFFReadRGBATileExt
```

这不是 Gazebo 坏了，而是 Conda 的 `libtiff/libcurl` 抢了系统库。

---

## 4. ROS2 / Gazebo 可录屏演示

### 4.1 一键自检

```bash
cd /home/ubuntu2204/projects/vla
python3 scripts/ros2_gazebo_demo_runner.py --mode all
xdg-open outputs/ros2_stack/ros2_gazebo_demo_results.md
```

这条命令会做三件事：

```text
1. UR5 + robot_state_publisher: 发布 /joint_states，生成 /tf
2. Gazebo VLA world: 启动桌面、红色 cube、绿色 goal zone，并验证 /clock
3. TurtleBot3 Gazebo motion: factory spawn 机器人，验证 /cmd_vel、/odom、/scan、/tf，发布速度并确认 odom 变化
```

### 4.2 录 RViz2: UR5 关节轨迹和 TF

```bash
cd /home/ubuntu2204/projects/vla

env -u LD_LIBRARY_PATH -u PYTHONPATH -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PYTHON_EXE \
  PATH=/opt/ros/humble/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  bash -lc 'source /opt/ros/humble/setup.bash && source ros2_ws/install/setup.bash && ros2 launch vla_ros2_demo ur5_rviz.launch.py'
```

你录屏时打开 RViz2，看 RobotModel 和 TF 树。可以另开终端看话题：

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PYTHON_EXE \
  PATH=/opt/ros/humble/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  bash -lc 'source /opt/ros/humble/setup.bash && source ros2_ws/install/setup.bash && ros2 topic echo /joint_states --once'
```

### 4.3 录 Gazebo: TurtleBot3 机器人运动闭环

终端 1 启动 Gazebo server：

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PYTHON_EXE \
  PATH=/opt/ros/humble/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  bash -lc 'source /opt/ros/humble/setup.bash && gzserver -s libgazebo_ros_init.so -s libgazebo_ros_factory.so /opt/ros/humble/share/gazebo_ros/worlds/empty.world'
```

终端 2 spawn 官方 TurtleBot3：

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PYTHON_EXE \
  PATH=/opt/ros/humble/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  bash -lc 'source /opt/ros/humble/setup.bash && ros2 run gazebo_ros spawn_entity.py -entity turtlebot3_waffle -file /opt/ros/humble/share/nav2_bringup/worlds/waffle.model -x 0 -y 0 -z 0.01'
```

终端 3 发布速度并观察 odom：

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PYTHON_EXE \
  PATH=/opt/ros/humble/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  bash -lc 'source /opt/ros/humble/setup.bash && ros2 topic echo /odom --once'

env -u LD_LIBRARY_PATH -u PYTHONPATH -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PYTHON_EXE \
  PATH=/opt/ros/humble/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  bash -lc "source /opt/ros/humble/setup.bash && ros2 topic pub /cmd_vel geometry_msgs/msg/Twist '{linear: {x: 0.18}, angular: {z: 0.35}}' --rate 10"
```

如果要打开 Gazebo GUI，把终端 1 换成：

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PYTHON_EXE \
  PATH=/opt/ros/humble/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  bash -lc 'source /opt/ros/humble/setup.bash && gazebo -s libgazebo_ros_init.so -s libgazebo_ros_factory.so /opt/ros/humble/share/gazebo_ros/worlds/empty.world'
```

### 4.4 已安装工具清单

以下包已经安装完成，保留命令用于你重装或迁移机器时参考：

```bash
sudo apt update
sudo apt install -y \
  ros-humble-joint-state-publisher \
  ros-humble-joint-state-publisher-gui \
  ros-humble-gazebo-ros-pkgs \
  ros-humble-gazebo-ros2-control \
  ros-humble-ros2-control \
  ros-humble-ros2-controllers \
  ros-humble-moveit \
  ros-humble-nav2-bringup \
  ros-humble-slam-toolbox
```

补齐后新增三条软件级演示：

| 工具 | 目标 |
|------|------|
| MoveIt2 + RViz2 | UR5 MoveIt config 已生成，RRTConnect/OMPL 规划已通过 |
| ros2_control + Gazebo | 下一步给 UR5/Gazebo 模型接 JointTrajectoryController |
| Nav2 + Gazebo | 包已就绪；稳定录屏链路先用 TurtleBot3 `/cmd_vel -> /odom`，再接导航 goal |

---

## 5. MoveIt2 / OMPL: UR5 规划演示

已新增 MoveIt2 配置包：

```text
ros2_ws/src/vla_ur5_moveit_config/
```

它包含：

```text
官方 ur_moveit_config SRDF 规划组 ur_manipulator
官方 kinematics 配置
官方 OMPL RRTConnect / RRT* / PRM planner 配置
静态 joint_states publisher
MoveGroup action 规划客户端
```

一键自检：

```bash
cd /home/ubuntu2204/projects/vla
python3 scripts/moveit2_ur5_demo_runner.py
xdg-open outputs/moveit2/ur5_moveit_plan_result.md
```

已验证结果：

```text
move_group action: /move_action READY
planner: OMPL RRTConnect
MoveIt error_code: 1 SUCCESS
trajectory_points: 16
planning_time: ~0.002 s
```

录 RViz2 + MoveIt2：

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PYTHON_EXE \
  PATH=/opt/ros/humble/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  bash -lc 'source /opt/ros/humble/setup.bash && source ros2_ws/install/setup.bash && ros2 launch vla_ur5_moveit_config ur5_move_group.launch.py use_rviz:=true'
```

另开终端发规划请求：

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PYTHON_EXE \
  PATH=/opt/ros/humble/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
  bash -lc 'source /opt/ros/humble/setup.bash && source ros2_ws/install/setup.bash && ros2 run vla_ur5_moveit_config ur5_moveit_plan_client --output outputs/moveit2/ur5_moveit_plan_client.json'
```

注意：当前是 `plan_only=True`，所以 MoveIt 日志里出现 `No controller_names specified` 是预期现象。下一步才是把这条规划轨迹交给 `ros2_control` / Gazebo controller 执行。

---

## 6. Isaac Sim / Isaac Lab 路线

当前主环境没有 Isaac Sim runtime，但 IsaacLab 官方源码已经准备好：

```text
isaacsim: missing
IsaacLab source: third_party/IsaacLab
IsaacLab HEAD: 090aed1
GPU: RTX 4070 Laptop, 8GB VRAM
```

IsaacLab 本地 README 标明当前 checkout 面向 Python 3.11，`main` 分支支持 Isaac Sim 4.5 / 5.0 / 5.1。不要把 Isaac 装进 `vla` 主环境；后续要新建独立 Isaac 环境，并用 `third_party/IsaacLab/isaaclab.sh` 启动。

```bash
cd /home/ubuntu2204/projects/vla/third_party/IsaacLab

# runtime 安装完成后先验证官方环境列表
./isaaclab.sh -p scripts/environments/list_envs.py
```

已定位的官方脚本入口：

```text
scripts/reinforcement_learning/rsl_rl/train.py / play.py
scripts/reinforcement_learning/rl_games/train.py / play.py
scripts/reinforcement_learning/sb3/train.py / play.py
scripts/reinforcement_learning/skrl/train.py / play.py
scripts/imitation_learning/robomimic/train.py / play.py
scripts/sim2sim_transfer/rsl_rl_transfer.py
```

后续目标不是跑空场景，而是跑这些实验并录屏：

| 实验 | 论文/算法 | 软件 |
|------|-----------|------|
| RSL-RL PPO Franka reaching/lift | RL baseline | Isaac Lab |
| robomimic BC/BC-RNN | IL policy deployment | Isaac Lab |
| Domain randomization | Sim2Real | Isaac Lab |
| sim2sim transfer | Newton -> PhysX / policy transfer | Isaac Lab |

推荐先跑的 IsaacLab 命令模板：

```bash
cd /home/ubuntu2204/projects/vla/third_party/IsaacLab

./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Reach-Franka-v0 \
  --num_envs 32 \
  --max_iterations 20 \
  --headless

./isaaclab.sh -p scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-Reach-Franka-v0 \
  --num_envs 1 \
  --checkpoint <checkpoint.pt>

./isaaclab.sh -p scripts/imitation_learning/robomimic/train.py \
  --task <isaaclab_task> \
  --dataset <dataset.hdf5>

./isaaclab.sh -p scripts/sim2sim_transfer/rsl_rl_transfer.py \
  --config scripts/sim2sim_transfer/config/newton_to_physx_go2.yaml
```

8GB 显存可能只能跑小规模环境和低分辨率相机，不能承诺大规模并行训练。

更完整的官方算法进仿真路线见：

```bash
xdg-open docs/21_SIM_POLICY_DEPLOYMENT_RUNBOOK.md
```

---

## 7. 论文算法到仿真部署矩阵

| 优先级 | 算法/论文路线 | 官方/开源实现 | 仿真软件 | 当前状态 |
|--------|---------------|----------------|----------|----------|
| P0 | Diffusion Policy | LeRobot / diffusion_policy | MuJoCo PushT | 已完整 rollout 成功 |
| P0 | ACT | LeRobot / ACT official | MuJoCo ALOHA | 已完整 rollout 成功 |
| P0 | SmolVLA | LeRobot | LIBERO + robosuite + MuJoCo | 已完整 rollout 成功 |
| P1 | PPO | ManiSkill official baseline | ManiSkill PushCube-v1 | 2M step 训练完成，final eval success_once=1.0 / success_at_end=1.0 |
| P1 | BC / BC-RNN / robomimic | robomimic official | robosuite | Lift BC 100 epoch 完成，rollout success_rate=1.0；下一步 BC-RNN/IQL |
| P1 | robosuite official env | robosuite official | Lift/Panda/MuJoCo | 随机 rollout 录屏已完成，用于环境链路和后续 agent 接入 |
| P1 | RRT*/OMPL/MoveIt2 | MoveIt2 + OMPL | RViz2 + Gazebo | UR5 MoveIt config 已生成，RRTConnect 规划成功 |
| P1 | PPO/SAC | IsaacLab RSL-RL / RL-Games / SB3 / SKRL | Isaac Lab | 源码 READY，Isaac Sim runtime 待建 |
| P1 | Diffusion Policy / ACT on manipulation | ManiSkill official baselines | ManiSkill | baseline 入口已定位，后续接示教数据和权重 |
| P2 | OpenVLA | openvla official | LIBERO | 7B 权重/显存建议远端或独立 env |
| P2 | OpenPI pi0/pi0.5 | openpi official | LIBERO / DROID | 独立 uv/Docker，后续推进 |
| P2 | 3D Diffusion Policy | 3D-DP open repos | ManiSkill / Isaac | 待选官方实现并独立集成 |

展示材料必须按这个闭环记录：

```text
paper -> official repo/checkpoint -> simulator -> observation/action schema -> rollout video -> metrics -> failure case
```

---

## 8. 现在推荐的下一批实战

1. 先录 ROS2/RViz2：

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH -u CONDA_PREFIX -u CONDA_DEFAULT_ENV \
  bash -lc 'source /opt/ros/humble/setup.bash && source ros2_ws/install/setup.bash && ros2 launch vla_ros2_demo ur5_rviz.launch.py'
```

2. 再录 Gazebo world：

```bash
env -u LD_LIBRARY_PATH -u PYTHONPATH -u CONDA_PREFIX -u CONDA_DEFAULT_ENV \
  gazebo ros2_ws/src/vla_ros2_demo/worlds/vla_algorithm_lab.world
```

3. 录 TurtleBot3 Gazebo 运动闭环：

```bash
python3 scripts/ros2_gazebo_demo_runner.py --mode tb3-motion
xdg-open outputs/ros2_stack/ros2_gazebo_demo_results.md
```

4. 录 UR5 MoveIt2/OMPL 规划：

```bash
python3 scripts/moveit2_ur5_demo_runner.py
xdg-open outputs/moveit2/ur5_moveit_plan_result.md
```

5. 录 ManiSkill 官方成功策略：

```bash
xdg-open outputs/maniskill/motionplanning_pickcube_long/pickcube_success_slow_concat.mp4
xdg-open outputs/maniskill/motionplanning_pushcube_long/pushcube_success_slow_concat.mp4
xdg-open outputs/maniskill/ppo_pushcube_2m_official/ppo_pushcube_2m_success_slow_concat.mp4
python3 scripts/sim_policy_stack_doctor.py
xdg-open outputs/sim_policy_stack/sim_policy_stack_status.md
```

6. 录 robosuite 官方 Lift/Panda 环境：

```bash
xdg-open outputs/robosuite/random_lift_panda.mp4
xdg-open outputs/robosuite/random_lift_panda_summary.json
```

7. 录 robomimic BC 成功推理：

```bash
xdg-open outputs/robomimic/robomimic_lift_bc_epoch100_success_slow.mp4
```

8. 下一步接 robomimic BC-RNN / IQL，展示时序模仿学习和离线 RL。

9. 下一步接 ros2_control/Gazebo，让 MoveIt 规划轨迹真正驱动机器人。

10. 再建 IsaacSim/IsaacLab 独立环境，优先跑 RSL-RL PPO Franka reaching、robomimic IL、sim2sim transfer。

11. 最后把 ACT/DP/SmolVLA/OpenPI/OpenVLA 按实验矩阵迁到 Isaac/ROS2/Gazebo 能接的接口。

---

## 9. 参考主来源

```text
ROS2 Humble docs: https://docs.ros.org/en/humble/index.html
ROS2 Gazebo tutorial: https://docs.ros.org/en/humble/Tutorials/Advanced/Simulators/Gazebo/Gazebo.html
ros2_control + gazebo_ros2_control: https://control.ros.org/humble/doc/gazebo_ros2_control/doc/index.html
MoveIt2 Humble package docs: https://docs.ros.org/en/ros2_packages/humble/api/moveit/
Isaac Lab: https://developer.nvidia.com/isaac/lab
Isaac Lab official repo: https://github.com/isaac-sim/IsaacLab
ManiSkill: https://github.com/haosulab/ManiSkill
robosuite: https://github.com/ARISE-Initiative/robosuite
robomimic: https://github.com/ARISE-Initiative/robomimic
OpenPI: https://github.com/Physical-Intelligence/openpi
```
