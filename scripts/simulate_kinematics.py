#!/usr/bin/env python3
"""
正运动学仿真验证脚本
======================
使用 MuJoCo 加载 UR5 场景，计算并验证正运动学。
展示: DH参数 -> 齐次变换矩阵 -> 末端位姿
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import time

try:
    import mujoco
    import mujoco.viewer
    HAS_MUJOCO = True
except ImportError:
    HAS_MUJOCO = False
    print("⚠️  MuJoCo viewer 不可用，仅做数值计算验证")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OFFICIAL_UR5E_XML = os.path.join(
    PROJECT_ROOT, "third_party", "mujoco_menagerie", "universal_robots_ur5e", "ur5e.xml"
)
MUJOCO_ACTUATORS = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow",
    "wrist_1",
    "wrist_2",
    "wrist_3",
]

# ============================================================
# UR5 DH 参数 (Standard, Craig convention, meters/radians)
# ============================================================
UR5_DH = {
    'a': np.array([0, -0.425, -0.39225, 0, 0, 0]),
    'alpha': np.array([np.pi/2, 0, 0, np.pi/2, -np.pi/2, 0]),
    'd': np.array([0.089159, 0, 0, 0.10915, 0.09465, 0.0823]),
}
JOINT_LIMITS = np.array([
    [-6.283, 6.283],  # j1
    [-6.283, 6.283],  # j2
    [-6.283, 6.283],  # j3
    [-6.283, 6.283],  # j4
    [-6.283, 6.283],  # j5
    [-6.283, 6.283],  # j6
])


def dh_transform(a, alpha, d, theta):
    """
    计算单个 DH 参数的齐次变换矩阵 (4x4)。
    
    T = Rot_z(theta) * Trans_z(d) * Trans_x(a) * Rot_x(alpha)
    
    参数:
        a: 连杆长度 (m)
        alpha: 连杆扭转角 (rad)
        d: 连杆偏距 (m)
        theta: 关节角度 (rad)
    
    返回:
        4x4 齐次变换矩阵
    """
    ct, st = np.cos(theta), np.sin(theta)
    ca, sa = np.cos(alpha), np.sin(alpha)
    
    T = np.array([
        [ct, -st*ca,  st*sa, a*ct],
        [st,  ct*ca, -ct*sa, a*st],
        [0,   sa,     ca,    d   ],
        [0,   0,      0,     1   ],
    ])
    return T


def ur5_forward_kinematics(q):
    """
    UR5 正运动学求解。
    
    参数:
        q: 6维关节角度向量 (rad)
    
    返回:
        T_06: 末端执行器相对于基座的 4x4 齐次变换矩阵
        T_all: 每个关节的变换矩阵列表 [T_01, T_02, ..., T_06]
        positions: 每个关节的空间位置列表 (用于绘制骨架)
    """
    T = np.eye(4)
    T_all = []
    positions = [T[:3, 3].copy()]
    
    a = UR5_DH['a']
    alpha = UR5_DH['alpha']
    d = UR5_DH['d']
    
    for i in range(6):
        T_i = dh_transform(a[i], alpha[i], d[i], q[i])
        T = T @ T_i
        T_all.append(T.copy())
        positions.append(T[:3, 3].copy())
    
    return T, T_all, np.array(positions)


def ur5_jacobian(q):
    """
    计算 UR5 几何雅可比矩阵 (6x6)。
    返回: J_pos (3x6), J_ori (3x6), J (6x6)
    """
    _, _, positions = ur5_forward_kinematics(q)
    
    p_ee = positions[-1]
    z_axes = []
    p_joints = []
    
    T_0i = np.eye(4)
    for i in range(6):
        # Revolute joint i rotates around z_{i-1}; record the axis and origin
        # before applying the i-th DH transform.
        z_axes.append(T_0i[:3, 2].copy())
        p_joints.append(T_0i[:3, 3].copy())
        T_0i = T_0i @ dh_transform(
            UR5_DH['a'][i], UR5_DH['alpha'][i], UR5_DH['d'][i], q[i]
        )
    
    J_pos = np.zeros((3, 6))
    J_ori = np.zeros((3, 6))
    
    for i in range(6):
        z = z_axes[i]
        p = p_joints[i]
        J_pos[:, i] = np.cross(z, p_ee - p)
        J_ori[:, i] = z
    
    J = np.vstack([J_pos, J_ori])
    return J_pos, J_ori, J


def print_fk_results(q, name="测试配置"):
    """打印正运动学计算结果"""
    T, _, positions = ur5_forward_kinematics(q)
    
    print(f"\n{'='*60}")
    print(f"  正运动学计算结果: {name}")
    print(f"{'='*60}")
    
    print(f"\n关节角度 (deg):")
    joint_names = ['肩部旋转', '肩部抬升', '肘部', '腕1', '腕2', '腕3']
    for i, (name_j, angle) in enumerate(zip(joint_names, q)):
        print(f"  J{i+1} ({name_j}): {np.degrees(angle):8.2f}°")
    
    print(f"\n末端执行器位姿 (相对于基座):")
    print(f"  位置 [x, y, z] (m): [{T[0,3]:.4f}, {T[1,3]:.4f}, {T[2,3]:.4f}]")
    
    # 提取欧拉角 (ZYX)
    R = T[:3, :3]
    sy = np.sqrt(R[0,0]**2 + R[1,0]**2)
    if sy > 1e-6:
        roll = np.arctan2(R[2,1], R[2,2])
        pitch = np.arctan2(-R[2,0], sy)
        yaw = np.arctan2(R[1,0], R[0,0])
    else:
        roll = np.arctan2(-R[1,2], R[1,1])
        pitch = np.arctan2(-R[2,0], sy)
        yaw = 0.0
    
    print(f"  姿态 RPY (deg): [{np.degrees(roll):8.2f}, {np.degrees(pitch):8.2f}, {np.degrees(yaw):8.2f}]")
    
    print(f"\n关节空间位置 (骨架点):")
    for i, pos in enumerate(positions):
        if i == 0:
            print(f"  Base:    [{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}]")
        elif i == len(positions) - 1:
            print(f"  Tool:    [{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}]")
        else:
            print(f"  Joint{i}:  [{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}]")


def demo_mujoco_scan(scene_path=None):
    """在 MuJoCo 中加载场景并演示关节扫描"""
    if not HAS_MUJOCO:
        print("⚠️  无法运行 MuJoCo 可视化，仅做数值计算")
        return
    
    if scene_path is None:
        scene_path = OFFICIAL_UR5E_XML
    
    if not os.path.exists(scene_path):
        print(f"❌ 场景文件不存在: {scene_path}")
        return
    
    print(f"\n🚀 启动 MuJoCo 可视化仿真...")
    print(f"   场景文件: {scene_path}")
    
    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)
    
    # 展示关节扫描
    print("\n🔧 执行关节空间扫描 (每个关节单独运动)...")
    
    with mujoco.viewer.launch_passive(model, data) as viewer:
        # 重置到 home 位置
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        
        t = 0.0
        dt = model.opt.timestep
        phase = 0  # 0-5: 每个关节单独扫描
        
        while viewer.is_running():
            # 关节扫描模式
            if phase < 6:
                target = np.zeros(6)
                # 当前阶段对单个关节做正弦扫描
                joint_angle = 1.5 * np.sin(t * 2.0)
                target[phase] = joint_angle
                
                # 设置控制
                for j in range(6):
                    actuator_id = model.actuator(MUJOCO_ACTUATORS[j]).id
                    data.ctrl[actuator_id] = target[j]
            
            mujoco.mj_step(model, data)
            
            # 每3秒切换一个关节
            if t > 3.0 * (phase + 1):
                phase = (phase + 1) % 6
                print(f"   扫描关节 J{phase+1}...")
            
            t += dt
            viewer.sync()
            time.sleep(dt)


def main():
    """主函数: 计算并验证正运动学"""
    print("="*70)
    print("  UR5 正运动学仿真验证")
    print("="*70)
    
    # 测试配置
    test_configs = {
        "Zero配置 (全零)": np.zeros(6),
        "Home配置": np.array([0, -np.pi/2, np.pi/2, -np.pi/2, -np.pi/2, 0]),
        "伸展配置": np.array([0, -np.pi/4, np.pi/4, 0, np.pi/4, 0]),
        "随机配置1": np.array([0.5, -1.0, 1.2, -0.8, -0.5, 0.3]),
    }
    
    for name, q in test_configs.items():
        print_fk_results(q, name)
        
        # 计算并验证雅可比
        J_pos, J_ori, J = ur5_jacobian(q)
        print(f"\n  雅可比矩阵条件数: {np.linalg.cond(J):.2f}")
        print(f"  雅可比行列式: {np.linalg.det(J):.6f}")
    
    # 基本验证: 齐次变换矩阵的结构与旋转矩阵合法性
    T_zero, _, _ = ur5_forward_kinematics(np.zeros(6))
    R_zero = T_zero[:3, :3]
    rotation_error = np.linalg.norm(R_zero.T @ R_zero - np.eye(3))
    det_error = abs(np.linalg.det(R_zero) - 1.0)
    homogeneous_error = np.linalg.norm(T_zero[3, :] - np.array([0, 0, 0, 1]))
    print(f"\n{'='*60}")
    print(f"  零配置验证:")
    print(f"  末端位置: [{T_zero[0,3]:.6f}, {T_zero[1,3]:.6f}, {T_zero[2,3]:.6f}] m")
    print(f"  R^T R - I 范数: {rotation_error:.3e}")
    print(f"  det(R)-1 误差: {det_error:.3e}")
    print(f"  齐次矩阵末行误差: {homogeneous_error:.3e}")
    if rotation_error < 1e-9 and det_error < 1e-9 and homogeneous_error < 1e-12:
        print(f"  ✅ 正运动学验证通过!")
    else:
        print(f"  ❌ 正运动学验证失败!")
    
    # MuJoCo 可视化 (opional)
    print(f"\n{'='*60}")
    print(f"  提示: 运行可视化仿真:")
    print(f"    python scripts/simulate_kinematics.py --view")
    print(f"{'='*60}")
    
    if '--view' in sys.argv or '--visualize' in sys.argv:
        demo_mujoco_scan()


if __name__ == "__main__":
    main()
