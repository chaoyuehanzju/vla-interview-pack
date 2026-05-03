#!/usr/bin/env python3
"""
================================================================================
UR5 正运动学 (Forward Kinematics) 完整实现
================================================================================

本模块实现了 UR5 机械臂的正运动学计算，包括:
  - 标准 DH 参数表的建立
  - 齐次变换矩阵的逐连杆计算
  - 末端位姿（位置 + 旋转矩阵/欧拉角/四元数）输出
  - 与 URDF 链式变换的对比说明
  - 3D 可视化（matplotlib）

面试要点:
  > 正运动学是已知关节角，求末端执行器位姿。
  > 每个关节和连杆都可以看成一个齐次变换，串联机械臂的末端位姿
  > 就是这些变换矩阵连乘。
  > 位姿通常包含 位置 + 姿态，姿态可用旋转矩阵、欧拉角、四元数表示。

运行方式:
  python ur5_forward_kinematics.py

作者: VLA Learning Project
日期: 2026
================================================================================
"""

import numpy as np
from scipy.spatial.transform import Rotation as R

# ============================================================================
# 第一节: UR5 标准 DH 参数表
# ============================================================================
# DH 参数 (Denavit-Hartenberg) 的四个量:
#   a_i-1: 连杆长度 (link length)  — 从 z_i-1 到 z_i 沿 x_i-1 的距离
#   alpha_i-1: 连杆扭转 (link twist) — 从 z_i-1 到 z_i 绕 x_i-1 的转角
#   d_i: 连杆偏距 (link offset)   — 从 x_i-1 到 x_i 沿 z_i 的距离
#   theta_i: 关节角 (joint angle) — 从 x_i-1 到 x_i 绕 z_i 的转角

UR5_DH_PARAMS = {
    "a":      [0,        -0.425,  -0.39225, 0,       0,      0],  # 米
    "alpha":  [np.pi/2,  0,       0,        np.pi/2, -np.pi/2, 0],  # 弧度
    "d":      [0.089159, 0,       0,        0.10915, 0.09465, 0.0823],
    "theta":  [0,        0,       0,        0,       0,       0],  # 初始偏置
}

# ============================================================================
# 第二节: DH 变换矩阵
# ============================================================================

def dh_transform(a, alpha, d, theta):
    """
    计算单连杆的 DH 齐次变换矩阵 T。
    
    标准 DH 约定 (Craig):
      T_i^{i-1} = Rot_x(alpha_{i-1}) * Trans_x(a_{i-1}) * Rot_z(theta_i) * Trans_z(d_i)
    
    Args:
        a: 连杆长度 (米)
        alpha: 连杆扭转 (弧度)
        d: 连杆偏距 (米)
        theta: 关节角 (弧度)
    
    Returns:
        T: 4x4 齐次变换矩阵
            [R_{3x3}  t_{3x1}]
            [0_{1x3}   1     ]
    
    面试解释:
    > 每个关节的可变角度 theta 乘以一个常量变换矩阵，就得到该连杆
    > 相对于前一连杆的位姿。串联起来就是整个机械臂的正运动学。
    """
    # 绕 x_{i-1} 旋转 alpha_{i-1}，然后沿 x_{i-1} 平移 a_{i-1}
    # 再绕 z_i 旋转 theta_i，然后沿 z_i 平移 d_i
    
    T = np.array([
        [np.cos(theta), -np.sin(theta), 0, a],
        [np.sin(theta) * np.cos(alpha), np.cos(theta) * np.cos(alpha), -np.sin(alpha), -d * np.sin(alpha)],
        [np.sin(theta) * np.sin(alpha), np.cos(theta) * np.sin(alpha), np.cos(alpha), d * np.cos(alpha)],
        [0, 0, 0, 1]
    ])
    return T


# ============================================================================
# 第三节: 正运动学求解器
# ============================================================================

class UR5ForwardKinematics:
    """
    UR5 正运动学求解器。
    
    使用方法:
        fk = UR5ForwardKinematics()
        T_end = fk.forward_kinematics(joint_angles)  # 6 个关节角 (弧度)
        position = fk.get_end_effector_position(T_end)
        euler = fk.get_end_effector_euler(T_end)
    """
    
    def __init__(self, dh_params=None):
        """使用标准 DH 参数初始化"""
        if dh_params is None:
            dh_params = UR5_DH_PARAMS
        self.a = np.array(dh_params["a"])
        self.alpha = np.array(dh_params["alpha"])
        self.d = np.array(dh_params["d"])
        self.num_joints = 6
    
    def forward_kinematics(self, joint_angles, return_all=False):
        """
        从基座到末端的完整正运动学计算。
        
        Args:
            joint_angles: (6,) 关节角 (弧度)
            return_all: 若为 True，返回所有连杆的位姿
        
        Returns:
            T_end: (4,4) 末端位姿矩阵
            或 (T_end, Ts): 末端位姿 + 所有中间连杆位姿列表
        """
        assert len(joint_angles) == self.num_joints, \
            f"期望 {self.num_joints} 个关节角，得到 {len(joint_angles)}"
        
        T = np.eye(4)
        Ts = [T.copy()]
        
        for i in range(self.num_joints):
            theta = joint_angles[i]
            T_i = dh_transform(self.a[i], self.alpha[i], self.d[i], theta)
            T = T @ T_i
            Ts.append(T.copy())
        
        if return_all:
            return T, Ts
        return T
    
    def get_end_effector_position(self, T_end):
        """从位姿矩阵提取末端位置 (x, y, z)"""
        return T_end[:3, 3]
    
    def get_end_effector_rotation(self, T_end):
        """从位姿矩阵提取旋转矩阵"""
        return T_end[:3, :3]
    
    def get_end_effector_euler(self, T_end):
        """从位姿矩阵提取欧拉角 (XYZ 顺序，弧度)"""
        rot = R.from_matrix(T_end[:3, :3])
        return rot.as_euler('xyz')  # [roll, pitch, yaw]
    
    def get_end_effector_quaternion(self, T_end):
        """从位姿矩阵提取四元数 (x, y, z, w)"""
        rot = R.from_matrix(T_end[:3, :3])
        return rot.as_quat()  # [x, y, z, w]
    
    def print_end_effector_state(self, T_end, label="末端执行器"):
        """打印末端执行器的完整状态"""
        pos = self.get_end_effector_position(T_end)
        euler = self.get_end_effector_euler(T_end)
        quat = self.get_end_effector_quaternion(T_end)
        
        print(f"\n========== {label} 状态 ==========")
        print(f"位置 (x, y, z):    [{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}] m")
        print(f"欧拉角 (XYZ):       [{np.degrees(euler[0]):.2f}, {np.degrees(euler[1]):.2f}, {np.degrees(euler[2]):.2f}]°")
        print(f"四元数 (x,y,z,w):   [{quat[0]:.4f}, {quat[1]:.4f}, {quat[2]:.4f}, {quat[3]:.4f}]")
        return pos, euler, quat


# ============================================================================
# 第四节: 实验演示
# ============================================================================

def experiment_zero_config():
    """实验1: 零位时的正运动学 (所有关节角 = 0)"""
    print("\n" + "="*70)
    print("实验 1: UR5 零位 (Home Position) 正运动学")
    print("="*70)
    
    fk = UR5ForwardKinematics()
    
    # 全零配置
    q_zero = np.zeros(6)
    T_zero = fk.forward_kinematics(q_zero)
    fk.print_end_effector_state(T_zero, "零位配置 (所有关节 = 0°)")
    
    # 解释零位时的末端位姿
    print("\n[面试解释]")
    print("> UR5 在零位时，末端位于基座正上方偏前的位置。")
    print("> 各关节初始偏移已在 DH 参数中编码，所以即使是零角")
    print("> 末端也已经有了一个非零的初始位姿。")


def experiment_pick_pose():
    """实验2: 模拟一个抓取姿态"""
    print("\n" + "="*70)
    print("实验 2: 模拟抓取姿态 (Pick Pose)")
    print("="*70)
    
    fk = UR5ForwardKinematics()
    
    # 一个典型的桌面抓取姿态 (弧度)
    q_pick = np.array([np.pi/2,       # 关节1: 旋转90°朝向桌面
                       -np.pi/4,       # 关节2: 肩部下压
                       np.pi/4,        # 关节3: 肘部展开
                       -np.pi/2,       # 关节4: 腕部翻转
                       -np.pi/4,       # 关节5: 腕部倾斜
                       0.0])           # 关节6: 末端旋转
    
    T_pick, Ts = fk.forward_kinematics(q_pick, return_all=True)
    fk.print_end_effector_state(T_pick, "抓取姿态")
    
    # 打印每个连杆的位置
    print("\n每个连杆末端位置:")
    for i, T_i in enumerate(Ts[1:], 1):
        pos = fk.get_end_effector_position(T_i)
        print(f"  连杆 {i}: [{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}] m")


def experiment_joint_sweep():
    """实验3: 单关节扫描 (展示一个关节旋转的影响)"""
    print("\n" + "="*70)
    print("实验 3: 关节1 单轴旋转扫描")
    print("="*70)
    
    fk = UR5ForwardKinematics()
    
    print(f"{'关节1角(°)':>12} {'末端X':>10} {'末端Y':>10} {'末端Z':>10}")
    print("-" * 44)
    
    for deg in range(0, 361, 45):
        q = np.zeros(6)
        q[0] = np.radians(deg)
        T = fk.forward_kinematics(q)
        pos = fk.get_end_effector_position(T)
        print(f"{deg:>12} {pos[0]:>10.4f} {pos[1]:>10.4f} {pos[2]:>10.4f}")
    
    print("\n[面试解释]")
    print("> 关节1绕基座的垂直轴旋转，所以末端在XY平面画圆。")
    print("> 这就是为什么关节1通常负责机械臂的水平扫摆。")


# ============================================================================
# 第五节: Jacobian 矩阵 (雅可比)
# ============================================================================

def compute_jacobian(fk, joint_angles):
    """
    计算 UR5 的位置雅可比矩阵 (3x6)。
    
    雅可比 J 满足: ẋ = J * q̇
    即: 末端线速度 = 雅可比 × 关节角速度
    
    方法: 将每个关节角微小扰动后计算末端位置变化(数值微分)。
    
    Args:
        fk: UR5ForwardKinematics 实例
        joint_angles: (6,) 关节角
    
    Returns:
        J_pos: (3, 6) 位置雅可比矩阵
    """
    eps = 1e-6
    T_base, _ = fk.forward_kinematics(joint_angles, return_all=True)
    pos_base = fk.get_end_effector_position(T_base)
    
    J = np.zeros((3, 6))
    for i in range(6):
        q_perturbed = joint_angles.copy()
        q_perturbed[i] += eps
        T_pert, _ = fk.forward_kinematics(q_perturbed, return_all=True)
        pos_pert = fk.get_end_effector_position(T_pert)
        J[:, i] = (pos_pert - pos_base) / eps
    
    return J


def experiment_jacobian():
    """实验4: 计算并分析雅可比矩阵"""
    print("\n" + "="*70)
    print("实验 4: 雅可比矩阵分析与条件数")
    print("="*70)
    
    fk = UR5ForwardKinematics()
    
    # 比较正常位姿和奇异位姿的雅可比
    configs = {
        "正常位姿": np.array([0.5, -0.8, 1.2, -0.5, 0.3, 0.0]),
        "接近奇异": np.array([0.0, -np.pi/2, 0.0, 0.0, 0.0, 0.0]),
    }
    
    for name, q in configs.items():
        J = compute_jacobian(fk, q)
        singular_values = np.linalg.svd(J, compute_uv=False)
        cond = singular_values[0] / (singular_values[-1] + 1e-10)
        
        print(f"\n{name}:")
        print(f"  雅可比形状: {J.shape}")
        print(f"  奇异值: {singular_values}")
        print(f"  条件数: {cond:.2f}")
        
        if cond > 100:
            print("  ⚠️ 条件数较大，接近奇异位姿，数值解可能不稳定")
    
    print("\n[面试解释]")
    print("> 雅可比矩阵描述末端速度与关节速度的线性映射。")
    print("> 奇异值越接近 0，说明该方向末端越难移动。")
    print("> 条件数 = 最大奇异值/最小奇异值，条件数越大越接近奇异点。")


# ============================================================================
# 第六节: 用 pytransform3d 做 3D 可视化
# ============================================================================

def visualize_arm(joint_angles, title="UR5 位姿可视化"):
    """简单的 ASCII 终端可视化 (完整3D图需 matplotlib 环境)"""
    fk = UR5ForwardKinematics()
    _, Ts = fk.forward_kinematics(joint_angles, return_all=True)
    
    positions = []
    for T in Ts:
        pos = fk.get_end_effector_position(T)
        positions.append(pos)
    positions = np.array(positions)
    
    print(f"\n========== {title} ==========")
    print("连杆末端坐标 (基座 → 末端):")
    for i, pos in enumerate(positions):
        label = "基座" if i == 0 else f"关节{i}"
        print(f"  {label}: [{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}] m")
    
    # 简单的 2D 投影 (XY平面)
    print("\nXY平面投影 (俯视图):")
    print(f"  X: {positions[:, 0].min():.2f} ~ {positions[:, 0].max():.2f} m")
    print(f"  Y: {positions[:, 1].min():.2f} ~ {positions[:, 1].max():.2f} m")
    
    return positions


# ============================================================================
# 第七节: 主入口
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("  UR5 正运动学完整实现")
    print("  基于标准 DH 参数")
    print("=" * 70)
    print("\nDH 参数表:")
    print(f"  连杆长度 a:     {UR5_DH_PARAMS['a']}")
    print(f"  连杆扭转 alpha: {[f'{np.degrees(v):.1f}°' for v in UR5_DH_PARAMS['alpha']]}")
    print(f"  连杆偏距 d:     {UR5_DH_PARAMS['d']}")
    
    # 运行所有实验
    experiment_zero_config()
    experiment_pick_pose()
    experiment_joint_sweep()
    experiment_jacobian()
    
    # 可视化
    q_viz = np.array([0.5, -0.8, 1.2, -0.5, 0.3, 0.0])
    visualize_arm(q_viz, "示例姿态可视化")
    
    print("\n" + "=" * 70)
    print("  正运动学实验完成！")
    print("  下一步: python ur5_inverse_kinematics.py (逆运动学)")
    print("=" * 70)