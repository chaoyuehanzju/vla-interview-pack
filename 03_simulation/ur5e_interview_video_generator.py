#!/usr/bin/env python3
"""
================================================================================
  UR5e 面试级炫技视频生成器 — 交互式取景 + 离线压制 双模式工作流
================================================================================
【核心设计理念】3D 摄像机构图不能靠 AI 盲猜！运镜必须由人类导演主导。
  本脚本提供两阶段工作流：
    MODE = "TUNE_CAMERA"  →  打开 MuJoCo 交互窗口，你来调角度，关闭时自动打印参数
    MODE = "RENDER_VIDEO" →  把上一步打印出的参数填进去，一键离线生成完美 MP4

【算法】末端弹簧-阻尼追踪 + 带阻尼的 Jacobian 伪逆 IK
【模型】google-deepmind/mujoco_menagerie 官方高保真 UR5e 数字孪生
【渲染】MuJoCo GLFW 离屏渲染 → OpenCV VideoWriter → H.264 MP4

工作流示例:
  第 1 步: MODE = "TUNE_CAMERA"  →  python ur5e_interview_video_generator.py
           在弹出窗口中用鼠标左键旋转/右键平移/滚轮缩放调好构图，关闭窗口
           终端会打印出 AZIMUTH=..., ELEVATION=..., DISTANCE=..., LOOKAT=[...]
  第 2 步: 把上面打印的 6 个数字填入下方的 AZIMUTH/ELEVATION/DISTANCE/LOOKAT 字段
           把 MODE 改为 "RENDER_VIDEO"
           再次运行 → 静默生成完美运镜的 MP4 视频！

依赖:
  conda activate vla
  pip install opencv-python imageio[ffmpeg] mujoco==3.8.0

作者: Cline AI Agent (Staff Robotics Architect)
日期: 2026-05-04
================================================================================
"""

import os
import sys
import time
import tempfile
import numpy as np
import mujoco
import mujoco.viewer
from mujoco.glfw import GLContext
import cv2

# ============================================================================
# [USER CONFIGURATION / 调参区] — 所有可调参数集中在最顶，带详细中文注释
# ============================================================================

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  ★★★ 第一步：选择运行模式 ★★★                                          ║
# ║  "TUNE_CAMERA"  = 打开 3D 窗口让你手工找最佳构图，关闭时打印相机参数      ║
# ║  "RENDER_VIDEO" = 用下方填好的相机参数，静默离线渲染生成 MP4 视频         ║
# ╚══════════════════════════════════════════════════════════════════════════╝
MODE = "RENDER_VIDEO"  # 可选值: "TUNE_CAMERA" 或 "RENDER_VIDEO"

# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  ★★★ 第二步（仅 RENDER_VIDEO 模式需要）：填入取景器打印的相机参数 ★★★   ║
# ║  先在 TUNE_CAMERA 模式调好角度 → 关闭窗口 → 复制终端打印的数值到这里      ║
# ╚══════════════════════════════════════════════════════════════════════════╝
# 以下为占位默认值，请在取景后替换为实际数值！
AZIMUTH = -0.7              # 【水平旋转角(度)】摄像机绕场景中心的水平角度。0=正前方, 90=右侧, 180=后方...
ELEVATION = -69.4           # 【俯仰角(度)】摄像机高度角。-90=正上方俯视, 0=水平, 90=从下往上看
DISTANCE = 2.135            # 【摄像机距离(m)】摄像机离注视点(lookat)的距离。越小越近/特写, 越大越远/全景
LOOKAT_X = 0.0000           # 【注视点 X(m)】摄像机看向的世界坐标 X。一般设成场景中心
LOOKAT_Y = 0.4000           # 【注视点 Y(m)】摄像机看向的世界坐标 Y。桌面中间位置
LOOKAT_Z = 0.5000           # 【注视点 Z(m)】摄像机看向的世界坐标 Z。红球飞行高度附近

# --- 视频参数 (仅 RENDER_VIDEO 模式使用) ---
VIDEO_FPS = 60              # 【帧率】越高越丝滑，一般 30/60。改大文件更大
VIDEO_DURATION = 8.0        # 【时长(秒)】视频总时长。建议 6-10 秒，PPT 循环播放正好
VIDEO_WIDTH = 1920          # 【分辨率宽】1080p=1920，4K=3840。PPT 用 1920 足够
VIDEO_HEIGHT = 1080         # 【分辨率高】保持 16:9 比例
VIDEO_CODEC = "mp4v"        # 【编码器】mp4v=MPEG-4, avc1=H.264。mp4v 兼容性最好

# --- 场景参数 ---
TABLE_HEIGHT = 0.38         # 【桌面高度(m)】桌子离地高度
TARGET_RADIUS = 0.025       # 【红球半径(m)】建议 0.015~0.04 之间
TARGET_Z = TABLE_HEIGHT + 0.02 + 0.2  # 【红球飞行高度(m)】桌面以上 0.2m

# --- 8字形轨迹参数 ---
FIGURE8_AMPLITUDE = 0.15    # 【8字幅度(m)】轨迹大小。越大动作越夸张，越小越精细
FIGURE8_FREQ = 0.6          # 【8字频率(Hz)】控制红球绕圈速度
FIGURE8_CENTER_X = 0.0      # 【8字中心 X 坐标(m)】UR5e base 前方
FIGURE8_CENTER_Y = 0.45     # 【8字中心 Y 坐标(m)】桌面中间偏前

# --- IK 控制参数 ---
IK_KP = 8.0                 # 【位置增益】越大追踪越快，过大可能震荡。5~15 合理
IK_DAMPING = 0.05           # 【雅可比阻尼】防止奇异位型时关节速度爆炸。0.01~0.1
IK_MAX_JOINT_VEL = 3.0      # 【关节速度上限(rad/s)】保护机械臂不飞车

# ============================================================================
# [系统路径]
# ============================================================================

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UR5E_XML_PATH = os.path.join(
    PROJECT_ROOT, "third_party/mujoco_menagerie/universal_robots_ur5e/ur5e.xml"
)
OUTPUT_VIDEO_PATH = os.path.join(PROJECT_ROOT, "assets", "ur5e_figure8_tracking.mp4")

# UR5e 关节顺序 (与 ur5e.xml 中 actuator 定义一致)
UR5E_JOINT_ORDER = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]


# ============================================================================
# [场景 XML 构建]
# ============================================================================

def build_scene_xml() -> str:
    """
    构建包含 UR5e + 桌面 + 红球 mocap 的 MuJoCo 场景 XML。
    
    【架构说明】MuJoCo 3.x 的 <include> 不允许被含文件携带 <compiler>/<option>，
               因此读入 ur5e.xml 全文，去掉 <mujoco>/<compiler>/<option> 行后直接嵌入。
               MuJoCo 支持多个 <asset>/<default> 块，不会冲突。
               红球使用 mocap body（运动学驱动），不受重力/碰撞影响。
               注意：本场景不定义 camera——摄像机由 Python 代码按模式动态控制。
    """
    # 读取 ur5e.xml 全文，去掉外层 <mujoco> 壳和 <compiler>/<option>
    ur5e_lines = []
    with open(UR5E_XML_PATH, "r") as f:
        for line in f:
            stripped = line.strip()
            if stripped.startswith("<mujoco") or stripped.startswith("</mujoco>"):
                continue
            if stripped.startswith("<compiler") or stripped.startswith("<option"):
                continue
            ur5e_lines.append(line)
    ur5e_body = "".join(ur5e_lines)

    # ur5e.xml 中的 meshdir 相对路径 "assets" → 绝对路径
    ur5e_assets_abs = os.path.join(os.path.dirname(UR5E_XML_PATH), "assets")

    return f"""<mujoco model="ur5e_figure8_scene">
  <compiler angle="radian" meshdir="{ur5e_assets_abs}" autolimits="true"/>
  <option integrator="implicitfast" timestep="0.002" gravity="0 0 -9.81"/>

  <visual>
    <global offwidth="{VIDEO_WIDTH}" offheight="{VIDEO_HEIGHT}"/>
  </visual>

  {ur5e_body}

  <asset>
    <texture name="texplane" type="2d" builtin="checker" rgb1="0.15 0.20 0.25" rgb2="0.25 0.30 0.35" width="512" height="512"/>
    <material name="matplane" texture="texplane" texrepeat="3 3" specular="0.05" reflectance="0.02"/>
    <texture name="texgrate" type="2d" builtin="gradient" rgb1="0.6 0.6 0.6" rgb2="0.01 0.01 0.01" width="64" height="64"/>
    <material name="matgrate" texture="texgrate" texrepeat="4 4" specular="0.3" reflectance="0.1"/>
  </asset>

  <worldbody>
    <!-- 地面 -->
    <geom name="floor" type="plane" size="2 2 0.01" material="matplane"/>

    <!-- 三层布光: 环境光 / 主方向光 / 补光 -->
    <light name="ambient"  pos="0 0 3" dir="0 0 -1" diffuse="0.3 0.3 0.35" specular="0.1 0.1 0.1" directional="false"/>
    <light name="key"      pos="1.5 1 3" dir="-1.5 -1 -3" diffuse="0.7 0.7 0.7" specular="0.3 0.3 0.3" directional="true"/>
    <light name="fill"     pos="-0.5 1.5 2" dir="0.5 -1.5 -2" diffuse="0.3 0.3 0.3" specular="0.05 0.05 0.05" directional="true"/>

    <!-- 桌面 (金属质感) -->
    <body name="table" pos="0 0.4 {TABLE_HEIGHT}">
      <geom name="tabletop" type="box" size="0.5 0.35 0.015" pos="0 0 0.015" material="matgrate"/>
      <geom name="leg1" type="cylinder" size="0.015 {TABLE_HEIGHT/2}" pos="-0.4 -0.28 {TABLE_HEIGHT/4}" rgba="0.3 0.3 0.3 1"/>
      <geom name="leg2" type="cylinder" size="0.015 {TABLE_HEIGHT/2}" pos="0.4 -0.28 {TABLE_HEIGHT/4}" rgba="0.3 0.3 0.3 1"/>
      <geom name="leg3" type="cylinder" size="0.015 {TABLE_HEIGHT/2}" pos="-0.4 0.28 {TABLE_HEIGHT/4}" rgba="0.3 0.3 0.3 1"/>
      <geom name="leg4" type="cylinder" size="0.015 {TABLE_HEIGHT/2}" pos="0.4 0.28 {TABLE_HEIGHT/4}" rgba="0.3 0.3 0.3 1"/>
    </body>

    <!-- 官方 UR5e body 树 (包含在 ur5e_body 的 worldbody 中) -->

    <!--
      【红球目标 — mocap body】
      mocap="true" 意味此 body 不受物理约束，由用户直接设置位姿。
      这是 MuJoCo 推荐的"运动学目标"实现方式。
    -->
    <body name="red_target" mocap="true" pos="{FIGURE8_CENTER_X} {FIGURE8_CENTER_Y} {TARGET_Z}">
      <site name="target_site" type="sphere" size="{TARGET_RADIUS}" rgba="0.9 0.15 0.15 1"/>
    </body>
  </worldbody>
</mujoco>
"""


# ============================================================================
# [模型加载 & 关节/body ID 解析]
# ============================================================================

def load_model_and_data():
    """构建场景 XML → 写入临时文件 → 加载 MuJoCo model + data。返回 (model, data)。"""
    scene_xml = build_scene_xml()
    with tempfile.NamedTemporaryFile(mode="w", suffix=".xml", delete=False) as f:
        f.write(scene_xml)
        temp_xml_path = f.name
    try:
        model = mujoco.MjModel.from_xml_path(temp_xml_path)
    finally:
        os.unlink(temp_xml_path)
    data = mujoco.MjData(model)
    return model, data


def resolve_ids(model):
    """
    解析 UR5e 关节 ID、末端 site ID、红球 mocap body ID。
    返回 dict:
        joint_ids:        {joint_name: joint_id}
        site_id:          attachment_site 的 ID
        mocap_body_id:    红球在 mocap_pos 数组中的内部索引
        jnt_qpos_adrs:    {joint_name: qpos_address}
    """
    # 关节
    joint_ids = {}
    for name in UR5E_JOINT_ORDER:
        joint_ids[name] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)

    # 末端 site
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")

    # 红球 mocap body — 注意 mocap_pos 用内部索引，非全局 body ID
    red_target_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "red_target")
    mocap_body_id = model.body_mocapid[red_target_body_id]
    if mocap_body_id < 0:
        raise RuntimeError("red_target body 未标记 mocap=\"true\"，请检查 XML")

    # qpos 地址
    jnt_qpos_adrs = {name: model.jnt_qposadr[joint_ids[name]] for name in UR5E_JOINT_ORDER}

    return joint_ids, site_id, mocap_body_id, jnt_qpos_adrs


def set_home_pose(model, data, jnt_qpos_adrs):
    """设置 UR5e 到安全的初始位姿 (home pose)。"""
    home_q = np.array([-1.5708, -1.5708, 1.5708, -1.5708, -1.5708, 0.0])
    for name, angle in zip(UR5E_JOINT_ORDER, home_q):
        data.qpos[jnt_qpos_adrs[name]] = angle
    mujoco.mj_forward(model, data)


# ============================================================================
# [Figure-8 Trajectory]
# ============================================================================

def build_mocap_trajectory(t: float) -> np.ndarray:
    """
    计算 t 时刻红球的 8 字形轨迹位置（Lissajous 图案）。
    
        x(t) = Ax · sin(ωt)
        y(t) = Ay · sin(2ωt)
        z(t) = const
    
    返回: np.ndarray shape (3,) — 世界坐标 [x, y, z]
    """
    omega = 2.0 * np.pi * FIGURE8_FREQ
    x = FIGURE8_CENTER_X + FIGURE8_AMPLITUDE * np.sin(omega * t)
    y = FIGURE8_CENTER_Y + FIGURE8_AMPLITUDE * np.sin(2.0 * omega * t) * 0.7
    z = TARGET_Z
    return np.array([x, y, z])


# ============================================================================
# [IK Controller]
# ============================================================================

class Figure8Controller:
    """
    带阻尼 Jacobian 伪逆的末端追踪控制器。
    
    【算法】
      v = Kp · (p_target − p_current)                    — 位置误差 → 期望末端速度
      J⁺ = Jᵀ (J Jᵀ + λ² I)⁻¹                            — 阻尼伪逆 (Levenberg-Marquardt)
      dq = J⁺ @ v                                         — 关节角增量
      dq ← clamp(dq, ±ω_max·dt)                           — 速度限幅
      dq ← clamp_joint_limits(q + dq) − q                 — 关节限位
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        site_id: int,
        joint_ids: dict,
        jnt_qpos_adrs: dict,
        kp: float = IK_KP,
        damping: float = IK_DAMPING,
        max_joint_vel: float = IK_MAX_JOINT_VEL,
    ):
        self.model = model
        self.data = data
        self.site_id = site_id
        self.joint_ids = joint_ids
        self.jnt_qpos_adrs = jnt_qpos_adrs
        self.kp = kp
        self.damping = damping
        self.max_joint_vel = max_joint_vel

    def compute_ik_step(self, target_pos: np.ndarray, dt: float) -> np.ndarray:
        """
        计算一步 IK，返回关节角增量 dq (6,)。
        """
        current_pos = self.data.site_xpos[self.site_id]  # (3,)
        pos_error = target_pos - current_pos
        desired_vel = self.kp * pos_error

        # Jacobian (平动部分) [3, nv]
        jac_full = np.zeros((6, self.model.nv))
        mujoco.mj_jacSite(self.model, self.data, jac_full[:3, :], jac_full[3:, :], self.site_id)
        J_pos = jac_full[:3, :]

        # 只取 UR5e 6 关节的列
        col_indices = [self.model.jnt_dofadr[self.joint_ids[n]] for n in UR5E_JOINT_ORDER]
        J = J_pos[:, col_indices]  # (3, 6)

        # 阻尼伪逆
        JJT = J @ J.T  # (3, 3)
        damped_inv = np.linalg.solve(JJT + self.damping**2 * np.eye(3), desired_vel)
        dq = J.T @ damped_inv  # (6,)

        # 速度限幅
        max_step = self.max_joint_vel * dt
        dq = np.clip(dq, -max_step, max_step)

        # 关节限位
        for i, name in enumerate(UR5E_JOINT_ORDER):
            lo, hi = self.model.jnt_range[self.joint_ids[name]]
            proposed = self.data.qpos[self.jnt_qpos_adrs[name]] + dq[i]
            if proposed < lo:
                dq[i] = lo - self.data.qpos[self.jnt_qpos_adrs[name]]
            elif proposed > hi:
                dq[i] = hi - self.data.qpos[self.jnt_qpos_adrs[name]]

        return dq

    def apply_control(self, target_pos: np.ndarray, dt: float):
        """计算并施加 IK 控制。"""
        dq = self.compute_ik_step(target_pos, dt)
        for i, name in enumerate(UR5E_JOINT_ORDER):
            self.data.qpos[self.jnt_qpos_adrs[name]] += dq[i]


# ============================================================================
# [离屏渲染 (RENDER_VIDEO 模式使用)]
# ============================================================================

def render_offscreen_frame(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    scene: mujoco.MjvScene,
    context: mujoco.MjrContext,
    viewport: mujoco.MjrRect,
    cam: mujoco.MjvCamera,
    opt: mujoco.MjvOption,
) -> np.ndarray:
    """
    离屏渲染一帧，返回 BGR numpy array (H, W, 3) uint8。
    
    GPU Pipeline:
      mjv_updateScene → mjr_render → mjr_readPixels → cv2 RGB→BGR
    """
    mujoco.mjv_updateScene(model, data, opt, None, cam, mujoco.mjtCatBit.mjCAT_ALL, scene)
    mujoco.mjr_render(viewport, scene, context)

    rgb = np.zeros((viewport.height, viewport.width, 3), dtype=np.uint8)
    mujoco.mjr_readPixels(rgb, None, viewport, context)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return bgr


def build_free_camera_from_params() -> mujoco.MjvCamera:
    """
    用 [USER CONFIGURATION] 区的 AZIMUTH / ELEVATION / DISTANCE / LOOKAT
    构建一个 MuJoCo 自由摄像机。这是 RENDER_VIDEO 的构图核心。
    """
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.azimuth = AZIMUTH
    cam.elevation = ELEVATION
    cam.distance = DISTANCE
    cam.lookat[:] = [LOOKAT_X, LOOKAT_Y, LOOKAT_Z]
    return cam


# ============================================================================
# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  模式一：TUNE_CAMERA — 交互式取景找角度                                   ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def mode_tune_camera():
    """
    交互式取景模式。
    
    工作流:
      1. 加载场景 + 初始化 IK + 设置 home pose
      2. 打开 MuJoCo 被动式 Viewer 窗口
      3. 红球沿 8 字轨迹运动，UR5e 实时追踪（让导演看到动态构图）
      4. 导演用鼠标左键旋转/右键平移/滚轮缩放，找到完美构图
      5. 关闭窗口 → 脚本自动捕获并打印相机参数
      6. 把打印出的 6 个数字复制到 [USER CONFIGURATION] 区
    """
    print("=" * 72)
    print("  🎥 UR5e 交互式取景器 — 你是导演，你来定构图！")
    print("=" * 72)

    # ---- 加载场景 ----
    print("\n[SCENE] 加载 UR5e 场景 (官方高保真模型 + 桌面 + 红球)...")
    model, data = load_model_and_data()
    ids = resolve_ids(model)
    joint_ids, site_id, mocap_body_id, jnt_qpos_adrs = ids

    # ---- 设置初始位姿 ----
    set_home_pose(model, data, jnt_qpos_adrs)

    # ---- 初始化 IK 控制器 ----
    controller = Figure8Controller(model, data, site_id, joint_ids, jnt_qpos_adrs)

    # ---- 操作说明 ----
    print("""
┌────────────────────────────────────────────────────────────────────────┐
│                        🖱️  3D 取景操作指南                              │
├────────────────────────────────────────────────────────────────────────┤
│                                                                        │
│   🖱️ 鼠标左键拖拽      =  旋转视角 (改变 azimuth / elevation)           │
│   🖱️ 鼠标右键拖拽      =  平移注视点 (改变 lookat)                      │
│   🖱️ 鼠标滚轮          =  拉近拉远 (改变 distance)                      │
│                                                                        │
│   💡 建议构图技巧:                                                      │
│      - 让 UR5e 本体占画面 1/3 ~ 1/2                                     │
│      - 红球运动轨迹清晰可见                                              │
│      - 桌面和地面提供空间感                                              │
│      - 俯视角 20°~45° 通常最有"监控画面"感                               │
│                                                                        │
│   📸 找到完美构图后，直接关闭窗口（点 X 或按 Esc）                        │
│      脚本会在终端打印出精确的相机参数！                                   │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘
""")

    # ---- 打开交互式 Viewer ----
    print("[VIEWER] 正在启动 MuJoCo 3D 交互窗口...")
    print("         红球正在做 8 字形运动，UR5e 在实时追踪")
    print("         请调整视角到最佳构图，然后关闭窗口\n")

    physics_substeps_per_frame = 5  # 每帧 viewer sync 跑 5 个物理步

    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            # 设置一个合理的初始视角（避免一开始黑屏或太远）
            viewer.cam.azimuth = AZIMUTH
            viewer.cam.elevation = ELEVATION
            viewer.cam.distance = DISTANCE
            viewer.cam.lookat[:] = [LOOKAT_X, LOOKAT_Y, LOOKAT_Z]

            t_sim = 0.0

            while viewer.is_running():
                # --- 物理步进 (IK 追踪 + 红球运动) ---
                target_pos = build_mocap_trajectory(t_sim)
                data.mocap_pos[mocap_body_id] = target_pos

                for _ in range(physics_substeps_per_frame):
                    controller.apply_control(target_pos, model.opt.timestep)
                    mujoco.mj_step(model, data)
                    t_sim += model.opt.timestep
                    # 循环轨迹：超过 VIDEO_DURATION 后回到起点
                    if t_sim > VIDEO_DURATION:
                        t_sim -= VIDEO_DURATION

                # --- 同步 Viewer ---
                viewer.sync()

    except Exception as e:
        # 如果 Viewer 无法打开（无显示器等），给出友好报错
        print(f"\n[ERROR] Viewer 启动失败: {e}")
        print("[HINT] TUNE_CAMERA 模式需要一个显示器（X11/Wayland）。")
        print("       如果你在纯命令行服务器上，请先在有桌面环境的机器上运行取景。")
        sys.exit(1)

    # ---- Viewer 关闭，捕获相机参数 ----
    print("\n" + "=" * 72)
    print("  ✅ 取景完成！以下是你调整好的摄像机参数：")
    print("=" * 72)
    print(f"""
  📷 复制下面 6 个数值，粘贴到脚本顶部的 [USER CONFIGURATION] 区：

      AZIMUTH   = {viewer.cam.azimuth:.1f}
      ELEVATION = {viewer.cam.elevation:.1f}
      DISTANCE  = {viewer.cam.distance:.3f}
      LOOKAT_X  = {viewer.cam.lookat[0]:.4f}
      LOOKAT_Y  = {viewer.cam.lookat[1]:.4f}
      LOOKAT_Z  = {viewer.cam.lookat[2]:.4f}

  ┌─────────────────────────────────────────────────────────────────────┐
  │  下一步操作:                                                         │
  │  1. 把上方 6 个数字填入脚本顶部对应的 AZIMUTH / ELEVATION / ... 字段  │
  │  2. 将 MODE 从 "TUNE_CAMERA" 改为 "RENDER_VIDEO"                     │
  │  3. 重新运行:  conda run -n vla python 03_simulation/ur5e_interview_video_generator.py │
  │  4. 等待几十秒 → 完美构图的 MP4 就在 assets/ur5e_figure8_tracking.mp4  │
  └─────────────────────────────────────────────────────────────────────┘
""")
    print("=" * 72)


# ============================================================================
# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  模式二：RENDER_VIDEO — 静默离线压制视频                                   ║
# ╚══════════════════════════════════════════════════════════════════════════╝

def mode_render_video():
    """
    离线视频压制模式。
    
    工作流:
      1. 用 [USER CONFIGURATION] 区的 AZIMUTH / ELEVATION / DISTANCE / LOOKAT 构建自由摄像机
      2. 初始化离屏渲染上下文 (EGL Pbuffer → GPU FBO)
      3. 运行物理仿真 + IK 控制循环
      4. 逐帧离屏渲染 → OpenCV VideoWriter → MP4
    """
    print("=" * 72)
    print("  UR5e Figure-8 Tracking — 离线视频压制模式")
    print("  Off-screen Rendering @ 60FPS → H.264 MP4")
    print("=" * 72)

    # ---- 验证用户是否已填写真实取景参数 ----
    print(f"\n[CONFIG] 当前摄像机构图参数:")
    print(f"  AZIMUTH   = {AZIMUTH}°")
    print(f"  ELEVATION = {ELEVATION}°")
    print(f"  DISTANCE  = {DISTANCE} m")
    print(f"  LOOKAT    = [{LOOKAT_X}, {LOOKAT_Y}, {LOOKAT_Z}] m")

    if AZIMUTH == 135.0 and ELEVATION == -25.0 and DISTANCE == 2.5:
        print("\n  ⚠️  警告: 你似乎还在使用默认的占位相机参数！")
        print("  建议先运行 MODE='TUNE_CAMERA' 获取真实构图参数，再切换回 RENDER_VIDEO。")
        print("  继续使用默认参数？(y/n): ", end="", flush=True)
        answer = input().strip().lower()
        if answer not in ("y", "yes", "是"):
            print("  已取消。请先运行 TUNE_CAMERA 模式。")
            sys.exit(0)

    # ---- 加载场景 ----
    print("\n[SCENE] 加载场景 (含官方 UR5e + 桌面 + 红球)...")
    model, data = load_model_and_data()
    ids = resolve_ids(model)
    joint_ids, site_id, mocap_body_id, jnt_qpos_adrs = ids

    # ---- 设置初始位姿 ----
    set_home_pose(model, data, jnt_qpos_adrs)

    # ---- 初始化 IK 控制器 ----
    controller = Figure8Controller(model, data, site_id, joint_ids, jnt_qpos_adrs)

    # ---- 构建自由摄像机 (使用用户填写的取景参数) ----
    cam = build_free_camera_from_params()

    # ---- 初始化离屏渲染上下文 ----
    print(f"[RENDER] 初始化离屏渲染 ({VIDEO_WIDTH}x{VIDEO_HEIGHT})...")
    gl_context = GLContext(VIDEO_WIDTH, VIDEO_HEIGHT)
    gl_context.make_current()

    scene = mujoco.MjvScene(model, maxgeom=15000)
    mjr_context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
    opt = mujoco.MjvOption()
    viewport = mujoco.MjrRect(0, 0, VIDEO_WIDTH, VIDEO_HEIGHT)

    # ---- 初始化 VideoWriter ----
    os.makedirs(os.path.dirname(OUTPUT_VIDEO_PATH), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
    video_writer = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, VIDEO_FPS, (VIDEO_WIDTH, VIDEO_HEIGHT))

    if not video_writer.isOpened():
        raise RuntimeError(f"无法打开视频写入: {OUTPUT_VIDEO_PATH}")

    print(f"[VIDEO] 输出: {OUTPUT_VIDEO_PATH}")
    print(f"[VIDEO] 参数: {VIDEO_FPS}FPS, {VIDEO_DURATION}s, {VIDEO_WIDTH}x{VIDEO_HEIGHT}")

    # ---- 主渲染循环 ----
    total_steps = int(VIDEO_DURATION * VIDEO_FPS)
    physics_substeps = int(1.0 / (model.opt.timestep * VIDEO_FPS))
    dt = model.opt.timestep

    print(f"\n[RENDERING] 静默渲染 {total_steps} 帧 (离屏, 无窗口)...")
    start_time = time.time()

    for frame_idx in range(total_steps):
        t_sim = frame_idx / VIDEO_FPS

        # 更新红球位置
        target_pos = build_mocap_trajectory(t_sim)
        data.mocap_pos[mocap_body_id] = target_pos

        # IK 追踪 + 物理步进
        for _ in range(physics_substeps):
            controller.apply_control(target_pos, dt)
            mujoco.mj_step(model, data)

        # 离屏渲染
        frame_bgr = render_offscreen_frame(model, data, scene, mjr_context, viewport, cam, opt)

        # HUD 文字叠加
        cv2.putText(frame_bgr, f"t = {t_sim:.2f}s", (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame_bgr, "UR5e Figure-8 Tracking | MuJoCo 3.8.0", (30, VIDEO_HEIGHT - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1, cv2.LINE_AA)
        cv2.putText(frame_bgr, f"pos_err: {np.linalg.norm(target_pos - data.site_xpos[site_id]):.3f}m",
                    (VIDEO_WIDTH - 350, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 100), 2, cv2.LINE_AA)

        video_writer.write(frame_bgr)

        # 进度条
        if frame_idx % (total_steps // 20) == 0 or frame_idx == total_steps - 1:
            pct = (frame_idx + 1) / total_steps * 100
            elapsed = time.time() - start_time
            eta = (elapsed / (frame_idx + 1)) * (total_steps - frame_idx - 1) if frame_idx > 0 else 0
            print(f"  [{pct:5.1f}%] frame {frame_idx+1}/{total_steps} | "
                  f"elapsed: {elapsed:.1f}s | ETA: {eta:.1f}s")

    # ---- 收尾 ----
    video_writer.release()
    gl_context.free()

    total_time = time.time() - start_time
    file_size_mb = os.path.getsize(OUTPUT_VIDEO_PATH) / (1024 * 1024)

    print(f"\n{'=' * 72}")
    print(f"  ✅ 视频生成完成!")
    print(f"  文件:       {OUTPUT_VIDEO_PATH}")
    print(f"  大小:       {file_size_mb:.1f} MB")
    print(f"  耗时:       {total_time:.1f}s (渲染 {total_steps} 帧 @ {VIDEO_FPS}FPS)")
    print(f"  分辨率:     {VIDEO_WIDTH}x{VIDEO_HEIGHT}")
    print(f"  构图参数:   azimuth={AZIMUTH}° elevation={ELEVATION}° distance={DISTANCE}m")
    print(f"  算法:       Damped Jacobian Pseudo-inverse IK + Figure-8 Tracking")
    print(f"  模型:       google-deepmind/mujoco_menagerie UR5e")
    print(f"{'=' * 72}")
    print(f"\n  🎬 可直接用 VLC/QuickTime 打开，或拖入 PPT/Keynote 循环播放")
    print(f"  📖 知识点文档: docs/INTERVIEW_VIDEO_GUIDE.md\n")


# ============================================================================
# [主入口 — 双模式分发]
# ============================================================================

def main():
    if MODE == "TUNE_CAMERA":
        mode_tune_camera()
    elif MODE == "RENDER_VIDEO":
        mode_render_video()
    else:
        print(f"❌ 未知 MODE: '{MODE}'")
        print("   请在 [USER CONFIGURATION] 区将 MODE 设为 'TUNE_CAMERA' 或 'RENDER_VIDEO'")
        sys.exit(1)


if __name__ == "__main__":
    main()
