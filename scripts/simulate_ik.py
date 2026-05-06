#!/usr/bin/env python3
"""
逆运动学仿真验证脚本
======================
基于雅可比伪逆的数值 IK，在 MuJoCo 中跟踪圆形轨迹。
演示: 数值IK -> 雅可比伪逆 -> 轨迹跟踪 -> 误差可视化
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import time

try:
    import mujoco
    import mujoco.viewer
    HAS_MUJOCO = True
except ImportError:
    HAS_MUJOCO = False
    print("⚠️  MuJoCo 不可用，仅做数值计算")

# 复用正运动学函数
from simulate_kinematics import (
    OFFICIAL_UR5E_XML, MUJOCO_ACTUATORS, dh_transform, ur5_forward_kinematics,
    ur5_jacobian, UR5_DH
)


def numerical_ik(target_pose, q_init, max_iter=300, tol_pos=1e-4, tol_ori=1e-2,
                 damp=0.05, max_step=0.2, orientation_weight=0.0):
    """
    使用阻尼最小二乘法 (DLS) 求解逆运动学。
    
    算法: q_{k+1} = q_k + J^T (J J^T + λ²I)^{-1} e
    
    参数:
        target_pose: 目标位姿 [x, y, z, roll, pitch, yaw]
        q_init: 初始关节角度 (6,)
        max_iter: 最大迭代次数
        tol_pos: 位置容差 (m)
        tol_ori: 姿态容差 (rad)
        damp: 阻尼系数 λ
        max_step: 单次关节更新最大范数 (rad)
        orientation_weight: 姿态误差权重；0 表示先做稳定的位置 IK
    
    返回:
        q_sol: 解关节角度
        success: 是否收敛
        errors: 每次迭代的误差列表
    """
    q = q_init.copy().astype(np.float64)
    errors = []
    
    # 目标齐次变换矩阵
    pos_tgt = target_pose[:3]
    rpy_tgt = target_pose[3:6]
    
    cr, sr = np.cos(rpy_tgt[0]), np.sin(rpy_tgt[0])
    cp, sp = np.cos(rpy_tgt[1]), np.sin(rpy_tgt[1])
    cy, sy = np.cos(rpy_tgt[2]), np.sin(rpy_tgt[2])
    
    R_tgt = np.array([
        [cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr],
        [sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr],
        [-sp,   cp*sr,            cp*cr]
    ])
    
    T_tgt = np.eye(4)
    T_tgt[:3, :3] = R_tgt
    T_tgt[:3, 3] = pos_tgt
    
    for iteration in range(max_iter):
        # 正运动学
        T_cur, _, _ = ur5_forward_kinematics(q)
        
        # 位置误差
        e_pos = pos_tgt - T_cur[:3, 3]
        
        # 姿态误差 (旋转矩阵李代数近似，小角度下最稳定)
        R_cur = T_cur[:3, :3]
        R_err = R_tgt @ R_cur.T
        e_ori = 0.5 * np.array([
            R_err[2, 1] - R_err[1, 2],
            R_err[0, 2] - R_err[2, 0],
            R_err[1, 0] - R_err[0, 1],
        ])
        
        e = np.concatenate([e_pos, orientation_weight * e_ori])
        
        # 雅可比
        J_pos, J_ori, J = ur5_jacobian(q)
        J_task = J.copy()
        J_task[3:, :] *= orientation_weight
        
        # 阻尼最小二乘法 (DLS): Δq = J^T (J J^T + λ²I)^-1 e
        JJT = J_task @ J_task.T
        delta_q = J_task.T @ np.linalg.solve(JJT + damp**2 * np.eye(6), e)
        step_norm = np.linalg.norm(delta_q)
        if step_norm > max_step:
            delta_q = delta_q / step_norm * max_step
        
        # 更新关节角度
        q = q + delta_q
        q = np.arctan2(np.sin(q), np.cos(q))
        
        # 记录误差
        error_norm = np.linalg.norm(e_pos) + np.linalg.norm(e_ori)
        errors.append(error_norm)
        
        # 收敛判断
        if np.linalg.norm(e_pos) < tol_pos and (
            orientation_weight == 0.0 or np.linalg.norm(e_ori) < tol_ori
        ):
            return q, True, errors
    
    return q, False, errors


def generate_circle_trajectory(center, radius, height, num_points=100):
    """
    生成圆形轨迹的位姿序列。
    
    返回:
        poses: [[x, y, z, roll, pitch, yaw], ...]
    """
    thetas = np.linspace(0, 2*np.pi, num_points)
    poses = []
    for theta in thetas:
        x = center[0] + radius * np.cos(theta)
        y = center[1] + radius * np.sin(theta)
        z = height
        # 末端指向圆心方向
        direction = np.arctan2(
            center[1] - y,
            center[0] - x
        )
        # RPY: 使末端 Z 轴指向下
        roll = np.pi  # 末端翻转
        pitch = 0.0
        yaw = direction
        poses.append([x, y, z, roll, pitch, yaw])
    return poses


def demo_ik_trajectory():
    """演示 IK 轨迹跟踪"""
    print("="*70)
    print("  逆运动学轨迹跟踪演示")
    print("="*70)
    
    # 生成圆形轨迹
    center = np.array([0.4, 0.0])
    radius = 0.08
    height = 0.44
    num_points = 50
    trajectory = generate_circle_trajectory(center, radius, height, num_points)
    
    print(f"\n轨迹参数:")
    print(f"  圆心: ({center[0]:.2f}, {center[1]:.2f})")
    print(f"  半径: {radius:.2f} m")
    print(f"  高度: {height:.2f} m")
    print(f"  采样点: {num_points}")
    
    # 初始关节角度 (home 附近)
    q_current = np.array([0.0, -1.2, 1.5, -1.5, -1.5, 0.0])
    q_solutions = []
    success_count = 0
    ik_errors = []
    
    print(f"\n解算 IK...")
    for i, pose in enumerate(trajectory):
        q_sol, success, errors = numerical_ik(pose, q_current)
        q_solutions.append(q_sol)
        ik_errors.append(errors[-1] if errors else 1.0)
        if success:
            success_count += 1
            q_current = q_sol.copy()
        if (i + 1) % 10 == 0:
            print(f"  进度: {i+1}/{num_points}, 成功率: {success_count}/{i+1}")
    
    print(f"\n✅ IK 解算完成: {success_count}/{num_points} 成功")
    
    # 计算末端执行器位置
    ee_positions = []
    for q in q_solutions:
        T, _, _ = ur5_forward_kinematics(q)
        ee_positions.append(T[:3, 3].copy())
    ee_positions = np.array(ee_positions)
    
    # 可视化
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 3, figure=fig)
    
    # 3D 视图
    ax1 = fig.add_subplot(gs[0, :2], projection='3d')
    traj = np.array([p[:3] for p in trajectory])
    ax1.plot(traj[:, 0], traj[:, 1], traj[:, 2], 'g--', linewidth=2, label='Target')
    ax1.plot(ee_positions[:, 0], ee_positions[:, 1], ee_positions[:, 2], 
             'b-', linewidth=1.5, label='Actual (IK)')
    ax1.scatter(traj[0, 0], traj[0, 1], traj[0, 2], c='g', s=80, marker='o', label='Start')
    ax1.scatter(traj[-1, 0], traj[-1, 1], traj[-1, 2], c='r', s=80, marker='s', label='End')
    ax1.set_xlabel('X (m)')
    ax1.set_ylabel('Y (m)')
    ax1.set_zlabel('Z (m)')
    ax1.set_title('End-Effector Trajectory: IK Tracking')
    ax1.legend()
    
    # 跟踪误差
    ax2 = fig.add_subplot(gs[0, 2])
    ax2.semilogy(ik_errors, 'r-', linewidth=1)
    ax2.set_xlabel('Waypoint')
    ax2.set_ylabel('IK Residual Error')
    ax2.set_title('IK Convergence Error')
    ax2.grid(True, alpha=0.3)
    
    # X-Y 投影
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.plot(traj[:, 0], traj[:, 1], 'g--', linewidth=2, label='Target')
    ax3.plot(ee_positions[:, 0], ee_positions[:, 1], 'b-', linewidth=1.5, label='Actual')
    ax3.set_xlabel('X (m)')
    ax3.set_ylabel('Y (m)')
    ax3.set_title('XY Projection')
    ax3.axis('equal')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 关节角度
    ax4 = fig.add_subplot(gs[1, 1])
    q_array = np.array(q_solutions)
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']
    for j in range(6):
        ax4.plot(np.degrees(q_array[:, j]), color=colors[j], linewidth=1, label=f'J{j+1}')
    ax4.set_xlabel('Waypoint')
    ax4.set_ylabel('Joint Angle (deg)')
    ax4.set_title('Joint Trajectories')
    ax4.legend(loc='upper right', ncol=3)
    ax4.grid(True, alpha=0.3)
    
    # X-Z 投影
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.plot(traj[:, 0], traj[:, 2], 'g--', linewidth=2, label='Target')
    ax5.plot(ee_positions[:, 0], ee_positions[:, 2], 'b-', linewidth=1.5, label='Actual')
    ax5.set_xlabel('X (m)')
    ax5.set_ylabel('Z (m)')
    ax5.set_title('XZ Projection')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 保存图表
    output_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs')
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'ik_trajectory.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n📊 图表已保存: {output_path}")
    plt.show()


def demo_ik_mujoco(scene_path=None):
    """在 MuJoCo 中演示 IK 轨迹跟踪"""
    if not HAS_MUJOCO:
        print("⚠️  MuJoCo 不可用")
        return
    
    if scene_path is None:
        scene_path = OFFICIAL_UR5E_XML
    
    if not os.path.exists(scene_path):
        print(f"❌ 场景文件不存在: {scene_path}")
        return
    
    print(f"\n🚀 启动 MuJoCo IK 轨迹跟踪演示...")
    
    model = mujoco.MjModel.from_xml_path(scene_path)
    data = mujoco.MjData(model)
    
    # 生成轨迹
    center = np.array([0.4, 0.0])
    radius = 0.08
    height = 0.44
    trajectory = generate_circle_trajectory(center, radius, height, 200)
    
    # 初始关节角度
    q_current = np.array([0.0, -1.2, 1.5, -1.5, -1.5, 0.0])
    
    print(f"\n🔧 在 MuJoCo 中运行 IK 跟踪 (按 ESC 退出)...")
    
    with mujoco.viewer.launch_passive(model, data) as viewer:
        traj_idx = 0
        control_timer = 0
        control_interval = 0.02  # 每 20ms 更新一次IK
        
        while viewer.is_running():
            control_timer += model.opt.timestep
            
            if control_timer >= control_interval:
                control_timer = 0
                
                # 求解 IK
                target_pose = trajectory[traj_idx % len(trajectory)]
                q_sol, success, _ = numerical_ik(target_pose, q_current)
                
                if success:
                    q_current = q_sol.copy()
                    # 发送关节位置命令
                    for j in range(6):
                        actuator_id = model.actuator(MUJOCO_ACTUATORS[j]).id
                        data.ctrl[actuator_id] = q_sol[j]
                
                traj_idx = (traj_idx + 1) % len(trajectory)
            
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(model.opt.timestep)


def main():
    """主函数"""
    print("="*70)
    print("  UR5 逆运动学 (IK) 仿真验证")
    print("="*70)
    
    # 基本 IK 测试
    print(f"\n{'='*60}")
    print(f"  测试 1: 单个目标位姿的 IK 求解")
    print(f"{'='*60}")
    
    # 目标位姿: [x, y, z, roll, pitch, yaw]
    test_target = np.array([0.4, 0.0, 0.44, np.pi, 0.0, 0.0])
    q_init = np.array([0.0, -1.2, 1.5, -1.5, -1.5, 0.0])
    
    q_sol, success, errors = numerical_ik(test_target, q_init)
    
    print(f"\n目标位姿: [{test_target[0]:.3f}, {test_target[1]:.3f}, {test_target[2]:.3f}, "
          f"{np.degrees(test_target[3]):.1f}°, {np.degrees(test_target[4]):.1f}°, {np.degrees(test_target[5]):.1f}°]")
    print("求解模式: 位置 IK（orientation_weight=0.0，先保证稳定收敛）")
    print(f"IK {'✅ 收敛' if success else '❌ 未收敛'} (迭代 {len(errors)} 次)")
    print(f"解关节角度 (deg): {np.degrees(q_sol)}")
    
    # 验证
    T_sol, _, _ = ur5_forward_kinematics(q_sol)
    pos_err = np.linalg.norm(T_sol[:3, 3] - test_target[:3])
    print(f"末端位置误差: {pos_err:.6f} m")
    
    # 圆形轨迹演示
    print(f"\n{'='*60}")
    print(f"  测试 2: 圆形轨迹跟踪")
    print(f"{'='*60}")
    
    demo_ik_trajectory()
    
    # MuJoCo 可视化
    if '--view' in sys.argv or '--visualize' in sys.argv:
        demo_ik_mujoco()
    else:
        print(f"\n💡 运行可视化: python scripts/simulate_ik.py --view")


if __name__ == "__main__":
    main()
