#!/usr/bin/env python3
"""
阻抗/导纳控制器实现 - 机器人柔顺控制核心

面试要点:
- 阻抗控制 (Impedance): F → 测量力, 输出位置修正 Δx = F / (Ms² + Bs + K)
- 导纳控制 (Admittance): 测量位置 → 输出力/扭矩
- 质量-弹簧-阻尼二阶系统: M(惯性) B(阻尼) K(刚度)
- 应用: 力控装配、人机协作、柔顺抓取
"""
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class ImpedanceParams:
    """阻抗参数: 质量-弹簧-阻尼系统"""
    M: float = 1.0        # 虚拟质量 (kg or N·s²/m)
    B: float = 10.0       # 虚拟阻尼 (N·s/m)
    K: float = 100.0      # 虚拟刚度 (N/m)
    dt: float = 0.001     # 控制周期 (s)


class ImpedanceController:
    """一维阻抗控制器

    将外力/力矩转换为位置修正:
    F_ext = M * ddx + B * dx + K * x
    → 离散化后用双线性变换求解

    支持 6 自由度 (3 平移 + 3 旋转) 分别配置参数。
    """

    def __init__(
        self,
        params: ImpedanceParams = None,
        M: float = None,
        B: float = None,
        K: float = None,
        D: float = None,
        dt: float = None,
    ):
        if params is None:
            params = ImpedanceParams(
                M=1.0 if M is None else M,
                B=10.0 if B is None and D is None else (D if B is None else B),
                K=100.0 if K is None else K,
                dt=0.001 if dt is None else dt,
            )
        else:
            params = ImpedanceParams(
                M=params.M if M is None else M,
                B=params.B if B is None and D is None else (D if B is None else B),
                K=params.K if K is None else K,
                dt=params.dt if dt is None else dt,
            )

        self.M = params.M
        self.B = params.B
        self.K = params.K
        self.dt = params.dt
        self.reset()

    def reset(self):
        """重置内部状态"""
        self._x = 0.0       # 当前位置修正
        self._dx = 0.0      # 当前速度
        self._ddx = 0.0     # 当前加速度

    def step(self, F_ext: float) -> float:
        """根据外力计算位置修正

        Args:
            F_ext: 外力测量值 (N 或 N·m)

        Returns:
            delta_x: 位置修正量 (m 或 rad)
        """
        # 离散阻抗: M*ddx + B*dx + K*x = F_ext
        # 使用半隐式欧拉: 先更新加速度, 再更新速度/位置
        self._ddx = (F_ext - self.B * self._dx - self.K * self._x) / (self.M + 1e-8)
        self._dx += self._ddx * self.dt
        self._x += self._dx * self.dt
        return self._x

    def compute(
        self,
        pos_actual: np.ndarray,
        pos_desired: np.ndarray,
        vel_actual: np.ndarray = None,
        vel_desired: np.ndarray = None,
    ) -> np.ndarray:
        """按常见阻抗控制公式计算弹簧-阻尼力/修正量。

        F = K * (x_d - x) + B * (v_d - v)
        """
        pos_actual = np.asarray(pos_actual, dtype=np.float64)
        pos_desired = np.asarray(pos_desired, dtype=np.float64)
        if vel_actual is None:
            vel_actual = np.zeros_like(pos_actual)
        if vel_desired is None:
            vel_desired = np.zeros_like(pos_desired)
        vel_actual = np.asarray(vel_actual, dtype=np.float64)
        vel_desired = np.asarray(vel_desired, dtype=np.float64)
        return self.K * (pos_desired - pos_actual) + self.B * (vel_desired - vel_actual)


class CartesianImpedanceController:
    """6-DOF 笛卡尔空间阻抗控制器

    分别控制平移 (x, y, z) 和旋转 (rx, ry, rz) 的阻抗行为。
    """

    def __init__(
        self,
        trans_params: ImpedanceParams = ImpedanceParams(),
        rot_params: ImpedanceParams = ImpedanceParams(M=0.1, B=1.0, K=10.0),
    ):
        self.trans_controllers = [ImpedanceController(trans_params) for _ in range(3)]
        self.rot_controllers = [ImpedanceController(rot_params) for _ in range(3)]

    def step(
        self, wrench: np.ndarray, pose_current: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """6-DOF 阻抗控制

        Args:
            wrench: 外力/力矩 (6,) [Fx, Fy, Fz, Mx, My, Mz]
            pose_current: 当前位姿 (7,) [x, y, z, qx, qy, qz, qw]

        Returns:
            pose_corrected: 修正后的目标位姿 (7,)
            delta_pose: 位姿修正量 (6,) [dx, dy, dz, drx, dry, drz]
        """
        delta_pos = np.array([
            self.trans_controllers[i].step(wrench[i])
            for i in range(3)
        ])
        delta_rot = np.array([
            self.rot_controllers[i].step(wrench[i + 3])
            for i in range(3)
        ])

        pose_corrected = pose_current.copy()
        pose_corrected[:3] += delta_pos
        # 简化的旋转修正 (小角度假设): 四元数乘法
        # 实际应用中应使用完整四元数积分

        delta_pose = np.concatenate([delta_pos, delta_rot])
        return pose_corrected, delta_pose

    def reset(self):
        for c in self.trans_controllers + self.rot_controllers:
            c.reset()


class AdmittanceController:
    """导纳控制器

    与阻抗控制器互补:
    - 测量: 位置/速度误差
    - 输出: 力/力矩指令
    - 用于力控场景 (如力控打磨、装配)
    """

    def __init__(self, params: ImpedanceParams):
        self.M = params.M
        self.B = params.B
        self.K = params.K
        self.dt = params.dt
        self.reset()

    def reset(self):
        self._F = 0.0
        self._dF = 0.0

    def step(self, x_desired: float, x_actual: float, dx_actual: float) -> float:
        """根据位置误差输出力指令

        Args:
            x_desired: 期望位置
            x_actual: 实际位置
            dx_actual: 实际速度

        Returns:
            F_command: 力/力矩指令
        """
        # 导纳: M*ddx_err + B*dx_err + K*x_err = F_cmd
        x_err = x_desired - x_actual
        dx_err = -dx_actual  # 简化: 期望速度为0

        F_new = self.M * (x_err / (self.dt**2 + 1e-8)) + self.B * dx_err + self.K * x_err
        self._F = F_new
        return self._F


# ── 演示 ──

def demo_impedance_response():
    """阻抗控制器对外力的响应演示"""
    import matplotlib.pyplot as plt

    imp = ImpedanceController(ImpedanceParams(M=1.0, B=5.0, K=50.0, dt=0.001))

    t = np.arange(0, 2.0, 0.001)
    # 阶跃外力: t=0.5 时施加 10N 的力
    F = np.where((t >= 0.5) & (t < 1.0), 10.0, 0.0)
    x_hist = np.zeros_like(t)

    for i in range(len(t)):
        x_hist[i] = imp.step(F[i])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))
    ax1.plot(t, F, 'r-', label='External Force (N)')
    ax1.set_ylabel('Force')
    ax1.legend()
    ax1.grid(True)
    ax1.set_title('Impedance Controller Response')

    ax2.plot(t, x_hist * 1000, 'b-', label='Position Correction (mm)')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Displacement')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig("outputs/impedance_response.png", dpi=150)
    plt.close()
    print("阻抗控制响应图保存到 outputs/impedance_response.png")


if __name__ == "__main__":
    demo_impedance_response()
