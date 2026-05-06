"""
=============================================================================
MuJoCo 官方教程完整复现 & 可视化
来源: google-deepmind/mujoco python/tutorial.ipynb
=============================================================================
覆盖知识点:
  1. MJCF XML 模型定义 (from_xml_string)
  2. mjModel 静态属性访问 (ngeom, geom_rgba, 命名访问)
  3. mjData 动态状态 (qpos, qvel, geom_xpos)
  4. 运动学传播: mj_kinematics vs mj_forward
  5. 渲染管线: Renderer / update_scene / render
  6. 物理步进: mj_step
  7. 被动动力学仿真 & 动画录制
=============================================================================
"""

import os
import sys
import time
import numpy as np

# ---------- 强制 offscreen 渲染（无头服务器必备）----------
os.environ["MUJOCO_GL"] = "egl"

import mujoco
import mediapy as media
import matplotlib.pyplot as plt

# ---------- 辅助: 更易读的 numpy 打印 ----------
np.set_printoptions(precision=3, suppress=True, linewidth=100)

OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
print(f"输出目录: {OUTPUT_DIR}")
print(f"MuJoCo 版本: {mujoco.__version__}")


# =============================================================================
# Part 1: 模型定义 & mjModel 静态属性
# =============================================================================
print("\n" + "=" * 60)
print("Part 1: 模型定义 & mjModel 静态属性")
print("=" * 60)

# MJCF (MuJoCo Modeling Format) XML 字符串
# - <mujoco> 是唯一必需的元素，最小模型就是 <mujoco/>
# - 所有物理元素必须在 <worldbody> 内部
# - worldbody 是全局原点 (0,0,0)，不可重命名
# - 属性有默认值: pos 默认 0 0 0, geom type 默认 sphere
xml = """
<mujoco>
  <worldbody>
    <geom name="red_box" type="box" size=".2 .2 .2" rgba="1 0 0 1"/>
    <geom name="green_sphere" pos=".2 .2 .2" size=".1" rgba="0 1 0 1"/>
  </worldbody>
</mujoco>
"""

# from_xml_string 调用模型编译器，生成二进制 mjModel
model = mujoco.MjModel.from_xml_string(xml)

# mjModel: 模型描述 —— 所有不随时间变化的量
print(f"  ngeom (几何体数量): {model.ngeom}")
print(f"  geom_rgba (全部几何体颜色):\n{model.geom_rgba}")
print(f"  nq (广义位置维度): {model.nq}, nv (广义速度维度): {model.nv}")


# =============================================================================
# Part 2: 命名访问 (Named Access)
# =============================================================================
print("\n" + "=" * 60)
print("Part 2: 命名访问")
print("=" * 60)

# 不带名字调用会显示所有有效名称
try:
    model.geom()
except KeyError as e:
    print(f"  所有 geom 名称: {e}")

# 带名字调用显示所有属性
print(f"  green_sphere 所有属性: {model.geom('green_sphere')}")
print(f"  green_sphere 的 rgba: {model.geom('green_sphere').rgba}")

# id <-> name 互转
print(f"  green_sphere 的 id: {model.geom('green_sphere').id}")
print(f"  geom 1 的名字: {model.geom(1).name}")
print(f"  body 0 的名字: {model.body(0).name}  (永远是世界原点 world)")

# 列表推导式遍历
all_geom_names = [model.geom(i).name for i in range(model.ngeom)]
print(f"  所有 geom 名称: {all_geom_names}")


# =============================================================================
# Part 3: mjData 动态状态 & 运动学传播
# =============================================================================
print("\n" + "=" * 60)
print("Part 3: mjData & 运动学传播")
print("=" * 60)

data = mujoco.MjData(model)

# mjData 包含状态 (time, qpos, qvel) 和状态的函数 (geom_xpos 等)
print(f"  data.time: {data.time}")
print(f"  data.qpos shape: {data.qpos.shape}")  # [B, T, C, H, W] 约定
print(f"  data.qvel shape: {data.qvel.shape}")

# ❌ 传播前: 派生量为默认值(全0)
print(f"\n  传播前 geom_xpos:\n{data.geom_xpos}")

# ✅ mj_kinematics: 计算全局笛卡尔位姿（最小必要函数）
mujoco.mj_kinematics(model, data)
print(f"\n  传播后 geom_xpos:\n{data.geom_xpos}")

# mjData 也支持命名访问
print(f"\n  green_sphere 位置: {data.geom('green_sphere').xpos}")


# =============================================================================
# Part 4: 基础渲染
# =============================================================================
print("\n" + "=" * 60)
print("Part 4: 基础渲染")
print("=" * 60)

# 重新加载模型让各部分独立
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)

with mujoco.Renderer(model, 480, 480) as renderer:
    # ❌ 必须先传播再 update_scene，否则黑屏
    mujoco.mj_forward(model, data)  # 完整管线: 运动学 -> 惯性 -> 接触 -> 加速度
    renderer.update_scene(data)     # 更新可视化场景 (mjvScene)

    pixels = renderer.render()
    print(f"  渲染像素 shape: {pixels.shape}  (H, W, C) = (480, 480, 3)")

    # 保存图片
    img_path = os.path.join(OUTPUT_DIR, "01_two_geoms.png")
    media.write_image(img_path, pixels)
    print(f"  图片已保存: {img_path}")


# =============================================================================
# Part 5: 物理仿真 (mutable + 重力)
# =============================================================================
print("\n" + "=" * 60)
print("Part 5: 物理仿真")
print("=" * 60)

# 3D 球体自由落体 + 碰撞地面
xml_ball = """
<mujoco>
  <worldbody>
    <light directional="true" diffuse=".6 .6 .6" pos="0 0 3"/>
    <geom name="floor" type="plane" size="1 1 .01" rgba=".7 .7 .7 1"/>
    <body name="ball" pos="0 0 1">
      <joint type="free"/>
      <geom name="ball_geom" type="sphere" size=".1" rgba="1 .6 0 1"/>
    </body>
  </worldbody>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(xml_ball)
data = mujoco.MjData(model)

# 设置初始速度（给小球一个水平动量 + 上抛）
data.qvel[0] = 1.0   # x 方向线速度
data.qvel[2] = 3.0   # z 方向线速度（向上抛）

# 仿真参数
duration = 3.0        # 仿真时长 (秒)
framerate = 30        # 帧率
dt = model.opt.timestep
nframes = int(duration * framerate)
substeps = int(1.0 / (framerate * dt))

print(f"  timestep: {dt:.4f}s, substeps per frame: {substeps}")
print(f"  总帧数: {nframes}, 仿真步数: {nframes * substeps}")

frames = []
positions = []  # 记录轨迹

with mujoco.Renderer(model, 480, 480) as renderer:
    for i in range(nframes):
        # mj_step 执行一步物理仿真（本身包含 mj_forward）
        for _ in range(substeps):
            mujoco.mj_step(model, data)

        # 记录球的位置
        positions.append(data.geom('ball_geom').xpos.copy())

        # 渲染 (使用默认相机)
        renderer.update_scene(data)
        pixels = renderer.render()
        frames.append(pixels)

        if i % 30 == 0:
            print(f"  仿真进度: {i}/{nframes} 帧")

# 保存视频
video_path = os.path.join(OUTPUT_DIR, "02_ball_drop.mp4")
media.write_video(video_path, frames, fps=framerate)
print(f"\n  视频已保存: {video_path} ({len(frames)} 帧)")

# 绘制轨迹
positions = np.array(positions)
plt.figure(figsize=(8, 4))
plt.subplot(1, 2, 1)
plt.plot(np.arange(len(positions)) / framerate, positions[:, 2], 'b-')
plt.xlabel("时间 (s)")
plt.ylabel("Z 高度 (m)")
plt.title("球体自由落体轨迹")
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(positions[:, 0], positions[:, 2], 'r-')
plt.xlabel("X (m)")
plt.ylabel("Z (m)")
plt.title("球体运动剖面")
plt.axis("equal")
plt.grid(True)

plt.tight_layout()
traj_path = os.path.join(OUTPUT_DIR, "02_ball_trajectory.png")
plt.savefig(traj_path, dpi=120)
plt.close()
print(f"  轨迹图已保存: {traj_path}")


# =============================================================================
# Part 6: 关节驱动 & PID 控制
# =============================================================================
print("\n" + "=" * 60)
print("Part 6: 关节驱动 & 位置控制")
print("=" * 60)

# 单摆模型：铰链关节 + 执行器（电机）
xml_pendulum_act = """
<mujoco>
  <worldbody>
    <light directional="true" diffuse=".6 .6 .6" pos="0 0 3"/>
    <geom name="floor" type="plane" size="1 1 .01" rgba=".7 .7 .7 1"/>
    <body name="pole" pos="0 0 .5">
      <joint name="hinge" type="hinge" axis="0 1 0" range="-180 180"/>
      <geom name="pole_geom" type="capsule" size=".03" fromto="0 0 0 0 0 -.5"
            rgba=".2 .5 .8 1"/>
    </body>
  </worldbody>
  <actuator>
    <position name="hinge_act" joint="hinge" kp="50"/>
  </actuator>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(xml_pendulum_act)
data = mujoco.MjData(model)

# 目标角度序列
target_angles = np.array([0.0, 0.8, -0.5, 0.3, 0.0])
target_angles = np.repeat(target_angles, 60)  # 每 target 保持 60 帧(2 秒)

nframes_pend = len(target_angles)
pend_frames = []
pend_positions = []

with mujoco.Renderer(model, 480, 480) as renderer:
    for i in range(nframes_pend):
        # 设置位置控制器的目标
        data.ctrl[0] = target_angles[i]

        for _ in range(substeps):
            mujoco.mj_step(model, data)

        pend_positions.append(data.joint('hinge').qpos[0].copy())

        # 渲染 (使用默认相机)
        renderer.update_scene(data)
        pend_frames.append(renderer.render())

# 保存视频
pend_video_path = os.path.join(OUTPUT_DIR, "03_pendulum_control.mp4")
media.write_video(pend_video_path, pend_frames, fps=framerate)
print(f"  视频已保存: {pend_video_path}")

# 绘制目标 vs 实际
pend_positions = np.array(pend_positions)
plt.figure(figsize=(10, 4))
time_axis = np.arange(nframes_pend) / framerate
plt.plot(time_axis, target_angles, 'r--', alpha=0.5, label="目标角度")
plt.plot(time_axis, pend_positions, 'b-', label="实际角度")
plt.xlabel("时间 (s)")
plt.ylabel("关节角度 (rad)")
plt.title("位置控制器跟踪性能")
plt.legend()
plt.grid(True)
ctrl_path = os.path.join(OUTPUT_DIR, "03_pendulum_tracking.png")
plt.savefig(ctrl_path, dpi=120)
plt.close()
print(f"  跟踪图已保存: {ctrl_path}")


# =============================================================================
# Part 7: 相机控制 & 多视角渲染
# =============================================================================
print("\n" + "=" * 60)
print("Part 7: 相机控制 & 多视角")
print("=" * 60)

# 使用一个更有趣的场景——人形机器人掉落后稳定
xml_humanoid = """
<mujoco model="humanoid_fall">
  <worldbody>
    <light directional="true" diffuse=".8 .8 .8" pos="0 -3 3" dir="0 1 -1"/>
    <geom name="floor" type="plane" size="5 5 .01" rgba=".8 .8 .8 1"/>

    <!-- 照相机视角 1: 正面 -->
    <camera name="front" pos="2 -3 1.5" xyaxes="1 0 0 0 0.3 1"/>

    <!-- 照相机视角 2: 侧面 -->
    <camera name="side" pos="-3 0 1.5" xyaxes="0 1 0 0 0.3 1"/>

    <!-- 照相机视角 3: 顶视 -->
    <camera name="top" pos="0 0 5" xyaxes="1 0 0 0 1 0"/>

    <!-- 简化人形机器人: 躯干 + 头 + 四肢 -->
    <body name="torso" pos="0 0 3" euler="0.2 0 0.1">
      <joint type="free"/>
      <geom name="torso_geom" type="box" size=".1 .08 .15" rgba=".3 .3 .7 1"/>

      <body name="head" pos="0 0 0.18">
        <geom name="head_geom" type="sphere" size=".06" rgba=".9 .7 .5 1"/>
      </body>

      <body name="left_arm" pos="0.12 0 0.05">
        <joint name="l_shoulder" type="hinge" axis="0 1 0" range="-90 90"/>
        <geom name="l_arm_geom" type="capsule" size=".025" fromto="0 0 0 0 0 -.2"
              rgba=".5 .3 .7 1"/>
      </body>

      <body name="right_arm" pos="-0.12 0 0.05">
        <joint name="r_shoulder" type="hinge" axis="0 1 0" range="-90 90"/>
        <geom name="r_arm_geom" type="capsule" size=".025" fromto="0 0 0 0 0 -.2"
              rgba=".7 .3 .5 1"/>
      </body>

      <body name="left_leg" pos="0.06 0 -0.17">
        <joint name="l_hip" type="hinge" axis="1 0 0" range="-45 90"/>
        <geom name="l_leg_geom" type="capsule" size=".03" fromto="0 0 0 0 0 -.25"
              rgba=".3 .5 .7 1"/>
      </body>

      <body name="right_leg" pos="-0.06 0 -0.17">
        <joint name="r_hip" type="hinge" axis="1 0 0" range="-45 90"/>
        <geom name="r_leg_geom" type="capsule" size=".03" fromto="0 0 0 0 0 -.25"
              rgba=".5 .3 .7 1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(xml_humanoid)
data = mujoco.MjData(model)

# 记录翻滚过程（不同相机视角）
# 注: 模型 XML 中定义了 front/side/top 三个自定义相机
# MuJoCo 3.x: camera=-1 表示默认近裁剪平面相机 (mjtCamera.mjCAMERA_FREE=3 is default near)
# camera=None/不传关键字也可以, 但不接受 None 作为参数值
cameras = [-1, "front", "side", "top"]  # -1 = 默认相机
cam_labels = ["default", "front", "side", "top"]
all_camera_frames = {label: [] for label in cam_labels}

nframes_hu = 90  # 3 秒
with mujoco.Renderer(model, 480, 360) as renderer:
    for i in range(nframes_hu):
        for _ in range(substeps):
            mujoco.mj_step(model, data)

        for cam, label in zip(cameras, cam_labels):
            if cam == -1:
                renderer.update_scene(data)          # 默认相机
            else:
                renderer.update_scene(data, camera=cam)
            all_camera_frames[label].append(renderer.render())

# 每一相机视角保存单独视频
for label in cam_labels:
    cam_video_path = os.path.join(OUTPUT_DIR, f"04_humanoid_fall_{label}.mp4")
    media.write_video(cam_video_path, all_camera_frames[label], fps=framerate)
    print(f"  视频 [{label}]: {cam_video_path}")

# 拼接成四宫格以对比视角
def make_grid_frame(frames_list):
    """将 4 个相机帧拼成 2x2 网格"""
    top_row = np.concatenate(frames_list[:2], axis=1)
    bot_row = np.concatenate(frames_list[2:], axis=1)
    return np.concatenate([top_row, bot_row], axis=0)

grid_frames = [
    make_grid_frame([
        all_camera_frames[label][i] for label in cam_labels
    ])
    for i in range(nframes_hu)
]
grid_video_path = os.path.join(OUTPUT_DIR, "04_humanoid_fall_grid.mp4")
media.write_video(grid_video_path, grid_frames, fps=framerate)
print(f"  四宫格对比: {grid_video_path}")


# =============================================================================
# Part 8: 传感器 & 接触力
# =============================================================================
print("\n" + "=" * 60)
print("Part 8: 传感器 & 接触力")
print("=" * 60)

# 在 cube body 内显式定义 site，传感器挂在 site 上
xml_sensor_with_site = """
<mujoco>
  <worldbody>
    <light directional="true" diffuse=".6 .6 .6" pos="0 -1 2"/>
    <geom name="floor" type="plane" size="1 1 .01" rgba=".7 .7 .7 1"/>
    <body name="cube" pos="0 0 1.5" euler="15 20 5">
      <joint type="free"/>
      <geom name="cube_geom" type="box" size=".08 .08 .08" rgba=".9 .2 .2 1"/>
      <site name="cube_site" pos="0 0 0"/>
    </body>
  </worldbody>

  <sensor>
    <!-- 加速度计 -->
    <accelerometer name="accel" site="cube_site"/>
    <!-- 陀螺仪 -->
    <gyro name="gyro" site="cube_site"/>
    <!-- 接触力传感器 -->
    <touch name="touch" site="cube_site"/>
  </sensor>
</mujoco>
"""

model2 = mujoco.MjModel.from_xml_string(xml_sensor_with_site)
data2 = mujoco.MjData(model2)

# 仿真并采集传感器数据
nframes_s = 120
accel_data = []
gyro_data = []

with mujoco.Renderer(model2, 480, 480) as renderer:
    sensor_frames = []
    for i in range(nframes_s):
        for _ in range(substeps):
            mujoco.mj_step(model2, data2)

        # 读取传感器
        accel_data.append(data2.sensor('accel').data.copy())
        gyro_data.append(data2.sensor('gyro').data.copy())

        renderer.update_scene(data2)
        sensor_frames.append(renderer.render())

# 保存视频
sensor_video_path = os.path.join(OUTPUT_DIR, "05_cube_drop_sensors.mp4")
media.write_video(sensor_video_path, sensor_frames, fps=framerate)
print(f"  视频已保存: {sensor_video_path}")

# 绘制传感器数据
accel_data = np.array(accel_data)
gyro_data = np.array(gyro_data)
time_axis = np.arange(nframes_s) / framerate

fig, axes = plt.subplots(2, 1, figsize=(10, 6))
axes[0].plot(time_axis, accel_data[:, 0], 'r-', label='ax')
axes[0].plot(time_axis, accel_data[:, 1], 'g-', label='ay')
axes[0].plot(time_axis, accel_data[:, 2], 'b-', label='az')
axes[0].set_ylabel("加速度 (m/s²)")
axes[0].legend()
axes[0].grid(True)
axes[0].set_title("加速度计读数")

axes[1].plot(time_axis, gyro_data[:, 0], 'r-', label='gx')
axes[1].plot(time_axis, gyro_data[:, 1], 'g-', label='gy')
axes[1].plot(time_axis, gyro_data[:, 2], 'b-', label='gz')
axes[1].set_ylabel("角速度 (rad/s)")
axes[1].set_xlabel("时间 (s)")
axes[1].legend()
axes[1].grid(True)
axes[1].set_title("陀螺仪读数")

plt.tight_layout()
sensor_plot_path = os.path.join(OUTPUT_DIR, "05_sensor_readings.png")
plt.savefig(sensor_plot_path, dpi=120)
plt.close()
print(f"  传感器图表已保存: {sensor_plot_path}")


# =============================================================================
# 汇总报告
# =============================================================================
print("\n" + "=" * 60)
print("🎉 MuJoCo 官方教程完整复现完成！")
print("=" * 60)
print(f"""
生成文件清单 ({OUTPUT_DIR}/):
  📷 01_two_geoms.png              — 基础渲染: 两个几何体
  🎬 02_ball_drop.mp4              — 物理仿真: 球体自由落体+碰撞
  📈 02_ball_trajectory.png        — 轨迹分析: Z 高度 + X-Z 剖面
  🎬 03_pendulum_control.mp4       — 关节驱动: 摆杆位置控制
  📈 03_pendulum_tracking.png      — PID 跟踪性能
  🎬 04_humanoid_fall_default.mp4  — 人形机器人坠落 (默认视角)
  🎬 04_humanoid_fall_front.mp4    — 人形机器人坠落 (正面)
  🎬 04_humanoid_fall_side.mp4     — 人形机器人坠落 (侧面)
  🎬 04_humanoid_fall_top.mp4      — 人形机器人坠落 (俯视)
  🎬 04_humanoid_fall_grid.mp4     — 四宫格多视角对比
  🎬 05_cube_drop_sensors.mp4      — 传感器: 加速度/陀螺/触力
  📈 05_sensor_readings.png        — 传感器数据曲线

覆盖知识点:
  ✅ mjModel (静态模型属性, 命名访问, id↔name)
  ✅ mjData  (状态, mj_kinematics, mj_forward 差别)
  ✅ Renderer (offscreen 渲染, update_scene, camera 控制)
  ✅ 物理仿真 (mj_step, timestep, substep 下采样)
  ✅ 关节驱动 (actuator position control, ctrl 信号)
  ✅ 多相机 (XML <camera>, 多视角渲染, 四宫格拼接)
  ✅ 传感器 (<accelerometer>, <gyro>, <touch>, 数据采集)
""")