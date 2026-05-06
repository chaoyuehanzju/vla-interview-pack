#!/usr/bin/env python3
"""
================================================================================
UR5 逆运动学 (Inverse Kinematics) 数值求解器
================================================================================

本模块实现 UR5 的逆运动学求解，包括:
  - 数值法 IK (基于雅可比伪逆)
  - 阻尼最小二乘法 (Damped Least Squares, DLS)
  - 关节限位处理
  - 奇异点检测与规避
  - 多解对比

面试要点:
  > 逆运动学是已知目标位姿，求一组关节角。
  > 解析法IK: 快、精确，但依赖具体结构
  > 数值法IK: 更通用，依赖初值，可能陷入局部最优
  > 常见数值方法: 雅可比伪逆、阻尼最小二乘、优化法

  在面试中可以这样说:
  > 我不仅理解 IK 的概念，也实际接触过解析法和数值法两种思路。
  > 在我的实验代码里，数值法求解采用了位置雅可比和阻尼最小二乘，
  > 主要是为了在接近奇异位姿时提升稳定性。

运行方式:
  python ur5_inverse_kinematics.py

作者: VLA Learning Project
日期: 2026
================================================================================
"""

import numpy as np
from scipy.spatial.transform import Rotation as R
from .ur5_forward_kinematics import UR5ForwardKinematics, compute_jacobian

# ============================================================================
# 第一节: 逆运动学求解器 (数值法)
# ============================================================================

class UR5InverseKinematics:
    """
    UR5 逆运动学数值求解器。
    
    两种方法:
    1. Jacobian Pseudoinverse (雅可比伪逆) — 基础方法
    2. Damped Least Squares (阻尼最小二乘) — 更稳定
    
    使用方法:
        ik = UR5InverseKinematics()
        success, q, history = ik.solve(target_pos, method='dls')
    """
    
    def __init__(self, fk_solver=None, joint_limits=None):
        """
        Args:
            fk_solver: UR5ForwardKinematics 实例
            joint_limits: dict with 'lower' and 'upper' (弧度)
        """
        self.fk = fk_solver if fk_solver else UR5ForwardKinematics()
        
        # UR5 关节限位 (弧度)
        if joint_limits is None:
            self.joint_limits = {
                "lower": np.array([-2*np.pi]*6),  # 所有关节 ±360°
                "upper": np.array([2*np.pi]*6),
            }
        else:
            self.joint_limits = joint_limits
        
        self.max_iters = 500          # 最大迭代次数
        self.tolerance = 1e-6         # 位置误差容限 (米)
        self.dls_lambda = 0.1         # 阻尼因子
        self.max_step = 0.5           # 单步最大关节变化 (弧度)
    
    def solve(self, target_pos, target_rot=None, q_init=None,
              method='dls', verbose=False):
        """
        逆运动学求解主入口。
        
        Args:
            target_pos: 目标位置 [x, y, z] (米)
            target_rot: 目标旋转矩阵 (3x3) 或 None(仅位置约束)
            q_init: 初始关节角 (6,)，None则随机初始化
            method: 'pseudoinverse' 或 'dls'
            verbose: 是否打印迭代过程
        
        Returns:
            success: bool
            q_solution: (6,) 关节角 (弧度)
            history: list of dict with iteration info
        """
        target_pos = np.asarray(target_pos).flatten()
        assert target_pos.shape == (3,), f"期望三维位置，得到 {target_pos.shape}"
        
        # 初始化
        if q_init is None:
            q = np.zeros(6)
            # 加入小随机扰动避免奇异
            q = q + np.random.randn(6) * 0.1
        else:
            q = np.asarray(q_init).flatten().copy()
        
        history = []
        
        for iteration in range(self.max_iters):
            # 1. 正运动学: 当前末端位姿
            T_current = self.fk.forward_kinematics(q)
            pos_current = self.fk.get_end_effector_position(T_current)
            
            # 2. 位置误差
            delta_p = target_pos - pos_current
            error = np.linalg.norm(delta_p)
            
            # 记录历史
            history.append({
                "iteration": iteration,
                "position_error": float(error),
                "joint_angles": q.copy(),
                "current_position": pos_current.copy(),
            })
            
            if verbose and iteration % 20 == 0:
                print(f"  Iter {iteration:3d} | 误差: {error:.6f} m | "
                      f"当前位置: [{pos_current[0]:.4f}, {pos_current[1]:.4f}, {pos_current[2]:.4f}]")
            
            # 3. 收敛检测
            if error < self.tolerance:
                if verbose:
                    print(f"  ✅ 收敛! Iter {iteration}, 误差 {error:.2e} m")
                return True, q, history
            
            # 4. 计算雅可比
            J = compute_jacobian(self.fk, q)  # (3, 6)
            
            # 5. 根据方法求解关节增量
            if method == 'pseudoinverse':
                # 直接伪逆: Δq = J^+ Δx
                J_pinv = np.linalg.pinv(J)
                delta_q = J_pinv @ delta_p
            elif method == 'dls':
                # 阻尼最小二乘: Δq = J^T (J J^T + λ²I)^{-1} Δx
                JJT = J @ J.T
                I_3 = np.eye(3)
                damping = self.dls_lambda ** 2 * I_3
                delta_q = J.T @ np.linalg.solve(JJT + damping, delta_p)
            else:
                raise ValueError(f"未知方法: {method}，支持 'pseudoinverse' 或 'dls'")
            
            # 6. 步长限制
            step_norm = np.linalg.norm(delta_q)
            if step_norm > self.max_step:
                delta_q = delta_q / step_norm * self.max_step
            
            # 7. 更新关节角
            q_new = q + delta_q
            
            # 8. 关节限位处理
            q_new = np.clip(q_new, 
                           self.joint_limits["lower"], 
                           self.joint_limits["upper"])
            
            q = q_new
        
        # 达到最大迭代次数
        if verbose:
            print(f"  ⚠️ 未收敛! 最大迭代 {self.max_iters}, 最终误差 {error:.4e} m")
        return False, q, history
    
    def solve_multiple_starts(self, target_pos, n_starts=10, method='dls', verbose=False):
        """
        多起点求解，选择误差最小的解。
        
        面试解释:
        > 因为数值 IK 可能陷入局部最优，工业上常采用多起点策略。
        > 用不同的初始猜测求解，选误差最小的那个作为最终解。
        """
        best_q = None
        best_error = float('inf')
        best_history = None
        
        for i in range(n_starts):
            # 多样化的初始猜测
            q_init = np.array([
                np.random.uniform(-np.pi, np.pi),
                np.random.uniform(-np.pi, np.pi),
                np.random.uniform(-np.pi, np.pi),
                np.random.uniform(-np.pi, np.pi),
                np.random.uniform(-np.pi, np.pi),
                np.random.uniform(-np.pi, np.pi),
            ])
            
            success, q, history = self.solve(
                target_pos, q_init=q_init, method=method, verbose=False
            )
            
            final_error = history[-1]["position_error"]
            
            if verbose:
                print(f"  起点 {i+1:2d}: 误差 {final_error:.6f} m {'✅' if success else '⚠️'}")
            
            if final_error < best_error:
                best_error = final_error
                best_q = q
                best_history = history
        
        return best_error < self.tolerance, best_q, best_history


# ============================================================================
# 第二节: 位置+姿态约束的 IK (完整 6D 约束)
# ============================================================================

class FullPoseIK:
    """
    带姿态约束的逆运动学求解器。
    
    同时约束末端位置 (3D) 和姿态 (3D 欧拉角)。
    使用完整的 6x6 雅可比矩阵。
    """
    
    def __init__(self, fk_solver=None):
        self.fk = fk_solver if fk_solver else UR5ForwardKinematics()
        self.max_iters = 500
        self.tolerance_pos = 1e-4     # 位置容限 (米)
        self.tolerance_rot = 1e-3     # 姿态容限 (弧度)
        self.dls_lambda = 0.05
        self.max_step = 0.3
    
    def compute_full_jacobian(self, q):
        """计算完整 6x6 雅可比 (位置 + 姿态)"""
        eps = 1e-6
        T_base = self.fk.forward_kinematics(q)
        pos_base = self.fk.get_end_effector_position(T_base)
        euler_base = self.fk.get_end_effector_euler(T_base)
        
        J = np.zeros((6, 6))
        for i in range(6):
            q_pert = q.copy()
            q_pert[i] += eps
            T_pert = self.fk.forward_kinematics(q_pert)
            pos_pert = self.fk.get_end_effector_position(T_pert)
            euler_pert = self.fk.get_end_effector_euler(T_pert)
            
            J[:3, i] = (pos_pert - pos_base) / eps
            
            # 欧拉角差异需要 wrap 到 [-π, π]
            d_euler = euler_pert - euler_base
            d_euler = np.arctan2(np.sin(d_euler), np.cos(d_euler))
            J[3:, i] = d_euler / eps
        
        return J
    
    def solve(self, target_pos, target_euler, q_init=None, verbose=False):
        """求解完整位姿 IK"""
        target_pos = np.asarray(target_pos).flatten()
        target_euler = np.asarray(target_euler).flatten()
        
        if q_init is None:
            q = np.random.randn(6) * 0.1
        else:
            q = q_init.copy()
        
        for iteration in range(self.max_iters):
            T_current = self.fk.forward_kinematics(q)
            pos_current = self.fk.get_end_effector_position(T_current)
            euler_current = self.fk.get_end_effector_euler(T_current)
            
            delta_p = target_pos - pos_current
            delta_r = target_euler - euler_current
            delta_r = np.arctan2(np.sin(delta_r), np.cos(delta_r))
            
            error_p = np.linalg.norm(delta_p)
            error_r = np.linalg.norm(delta_r)
            
            if verbose and iteration % 50 == 0:
                print(f"  Iter {iteration:3d} | 位置误差: {error_p:.6f} | 姿态误差: {error_r:.6f}")
            
            if error_p < self.tolerance_pos and error_r < self.tolerance_rot:
                if verbose:
                    print(f"  ✅ 收敛! 位置误差 {error_p:.2e}, 姿态误差 {error_r:.2e}")
                return True, q
            
            delta = np.concatenate([delta_p, delta_r])
            J = self.compute_full_jacobian(q)
            
            # 阻尼最小二乘
            JJT = J @ J.T
            damping = self.dls_lambda ** 2 * np.eye(6)
            delta_q = J.T @ np.linalg.solve(JJT + damping, delta)
            
            step_norm = np.linalg.norm(delta_q)
            if step_norm > self.max_step:
                delta_q = delta_q / step_norm * self.max_step
            
            q = q + delta_q
        
        return False, q


# ============================================================================
# 第三节: 可操作度与奇异点检测
# ============================================================================

def compute_manipulability(J):
    """
    计算可操作度指标 μ = sqrt(det(J J^T))
    
    可操作度越大，机械臂在当前位置越灵活。
    可操作度接近0时接近奇异点。
    
    面试解释:
    > 可操作度衡量机械臂从当前位置向各方向移动的能力。
    > 值越大表示越灵活，接近0时某些方向几乎不可移动。
    """
    det = np.linalg.det(J @ J.T)
    if det < 0:
        det = 0  # 数值误差
    return np.sqrt(max(det, 0))


def detect_singularity(fk_solver, q):
    """检测当前位姿是否接近奇异点"""
    J = compute_jacobian(fk_solver, q)
    manipulability = compute_manipulability(J)
    cond = np.linalg.cond(J @ J.T)
    
    is_singular = manipulability < 0.01 or cond > 1000
    return is_singular, manipulability, cond


# ============================================================================
# 第四节: 实验演示
# ============================================================================

def experiment_ik_basic():
    """实验1: 基础 IK 求解 (仅位置)"""
    print("\n" + "="*70)
    print("实验 1: 基础逆运动学求解 (仅位置约束)")
    print("="*70)
    
    fk = UR5ForwardKinematics()
    ik = UR5InverseKinematics(fk)
    
    # 目标: 桌面正前方的抓取位置
    target = np.array([0.4, 0.3, 0.2])
    
    print(f"\n目标位置: [{target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f}] m")
    
    # 方法 A: 雅可比伪逆
    print("\n--- 方法 A: 雅可比伪逆 ---")
    success_a, q_a, hist_a = ik.solve(target, method='pseudoinverse', verbose=True)
    if success_a:
        T_a = fk.forward_kinematics(q_a)
        pos_a = fk.get_end_effector_position(T_a)
        print(f"  解: q = {np.round(np.degrees(q_a), 1)}°")
        print(f"  末端位置: [{pos_a[0]:.4f}, {pos_a[1]:.4f}, {pos_a[2]:.4f}] m")
    
    # 方法 B: 阻尼最小二乘
    print("\n--- 方法 B: 阻尼最小二乘 (DLS) ---")
    success_b, q_b, hist_b = ik.solve(target, method='dls', verbose=True)
    if success_b:
        T_b = fk.forward_kinematics(q_b)
        pos_b = fk.get_end_effector_position(T_b)
        print(f"  解: q = {np.round(np.degrees(q_b), 1)}°")
        print(f"  末端位置: [{pos_b[0]:.4f}, {pos_b[1]:.4f}, {pos_b[2]:.4f}] m")


def experiment_ik_vs_init():
    """实验2: 不同初始猜测的影响"""
    print("\n" + "="*70)
    print("实验 2: 不同初始猜测对 IK 收敛的影响")
    print("="*70)
    
    target = np.array([0.3, -0.2, 0.15])
    
    print(f"目标位置: [{target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f}] m\n")
    
    ik = UR5InverseKinematics()
    
    # 不同初始猜测
    inits = {
        "零位": np.zeros(6),
        "随机1": np.array([np.pi/2, -np.pi/4, np.pi/4, -np.pi/2, -np.pi/4, 0]),
        "随机2": np.array([-0.5, 1.0, -1.2, 0.8, -0.3, 0.6]),
    }
    
    print(f"{'初始猜测':<12} {'是否收敛':>8} {'迭代次数':>8} {'最终误差(m)':>12} {'关节角(°)':>30}")
    print("-" * 75)
    
    for name, q_init in inits.items():
        success, q, hist = ik.solve(target, q_init=q_init, method='dls')
        final_error = hist[-1]['position_error']
        n_iters = len(hist)
        q_deg = np.round(np.degrees(q), 0)
        
        print(f"{name:<12} {'✅' if success else '⚠️':>8} {n_iters:>8} {final_error:>12.6f} {str(q_deg):>30}")


def experiment_singularity():
    """实验3: 奇异点检测"""
    print("\n" + "="*70)
    print("实验 3: 奇异点检测与可操作度")
    print("="*70)
    
    fk = UR5ForwardKinematics()
    
    # 几种不同位姿
    configs = {
        "完全伸直 (近奇异)": np.array([0.0, -np.pi/2, 0.0, 0.0, 0.0, 0.0]),
        "正常工作姿态": np.array([0.5, -0.8, 1.2, -0.5, 0.3, 0.0]),
        "折叠姿态": np.array([np.pi/2, -np.pi/6, np.pi/3, -np.pi/4, -np.pi/3, np.pi/4]),
        "随机姿态": np.random.randn(6) * 0.5,
    }
    
    print(f"\n{'姿态描述':<20} {'可操作度':>12} {'条件数':>12} {'是否奇异':>8}")
    print("-" * 56)
    
    for name, q in configs.items():
        is_sing, manipulability, cond = detect_singularity(fk, q)
        print(f"{name:<20} {manipulability:>12.6f} {cond:>12.1f} {'⚠️ 是' if is_sing else '✅ 否':>8}")


def experiment_multi_start():
    """实验4: 多起点求解"""
    print("\n" + "="*70)
    print("实验 4: 多起点 IK 求解")
    print("="*70)
    
    ik = UR5InverseKinematics()
    
    # 一个比较难求解的位置 (边缘区域)
    target = np.array([0.5, 0.5, 0.5])
    print(f"目标位置: [{target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f}] m (边缘区域)")
    print(f"\n尝试 10 个不同起点:\n")
    
    success, q_best, hist = ik.solve_multiple_starts(target, n_starts=10, verbose=True)
    
    if success:
        print(f"\n✅ 最佳解: q = {np.round(np.degrees(q_best), 1)}°")
        print(f"   最终误差: {hist[-1]['position_error']:.6f} m")
    else:
        print(f"\n⚠️ 未找到精确解，最佳近似误差: {hist[-1]['position_error']:.4f} m")


# ============================================================================
# 第五节: 阻尼因子调优实验
# ============================================================================

def experiment_damping_tuning():
    """实验5: 阻尼因子 λ 的影响"""
    print("\n" + "="*70)
    print("实验 5: 阻尼因子 λ 对收敛的影响")
    print("="*70)
    
    ik = UR5InverseKinematics()
    target = np.array([0.4, 0.2, 0.1])
    
    print(f"目标位置: [{target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f}] m\n")
    print(f"{'λ (阻尼)':>10} {'收敛':>6} {'迭代':>6} {'误差':>10}")
    print("-" * 35)
    
    for lam in [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]:
        ik.dls_lambda = lam
        success, q, hist = ik.solve(target, q_init=np.zeros(6), method='dls')
        err = hist[-1]['position_error']
        n = len(hist)
        print(f"{lam:>10.2f} {'✅' if success else '⚠️':>6} {n:>6} {err:>10.6f}")
    
    print("\n[面试解释]")
    print("> λ 越大，求解越稳定但收敛越慢。")
    print("> λ 越小，收敛越快但可能在奇异点附近发散。")
    print("> 工程上 λ 通常选 0.01~0.5，需要根据具体任务调节。")


# ============================================================================
# 第六节: 主入口
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("  UR5 逆运动学数值求解器")
    print("  支持: 雅可比伪逆 + 阻尼最小二乘法")
    print("=" * 70)
    
    # 简单验证正运动学
    print("\n[前置验证] 正运动学计算可用性:")
    fk = UR5ForwardKinematics()
    T_test = fk.forward_kinematics(np.array([0.5, -0.8, 1.2, -0.5, 0.3, 0.0]))
    pos_test = fk.get_end_effector_position(T_test)
    print(f"  测试姿态末端位置: [{pos_test[0]:.4f}, {pos_test[1]:.4f}, {pos_test[2]:.4f}] m")
    
    # 运行所有实验
    experiment_ik_basic()
    experiment_ik_vs_init()
    experiment_singularity()
    experiment_multi_start()
    experiment_damping_tuning()
    
    print("\n" + "=" * 70)
    print("  逆运动学实验完成!")
    print("  下一步: python ur5_planning.py (路径规划)")
    print("=" * 70)