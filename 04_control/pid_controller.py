#!/usr/bin/env python3
"""
PID 控制器实现 - 机器人底层伺服控制基础

包含: 位置PID、速度PID、抗积分饱和、低通滤波
面试要点: P/I/D 三项物理意义、调参方法 (Ziegler-Nichols)、积分饱和处理
"""
import numpy as np
import time
from dataclasses import dataclass, field


@dataclass
class PIDGains:
    """PID 增益参数"""
    Kp: float = 1.0   # 比例增益
    Ki: float = 0.0   # 积分增益
    Kd: float = 0.0   # 微分增益


class PIDController:
    """离散 PID 控制器

    支持:
    - 位置式/增量式输出
    - 抗积分饱和 (anti-windup)
    - 低通滤波微分项
    - 输出限幅
    """

    def __init__(
        self,
        gains: PIDGains = None,
        dt: float = 0.01,              # 控制周期 (s)
        output_limit: tuple = (-np.inf, np.inf),
        anti_windup: bool = True,
        derivative_filter_alpha: float = 0.1,  # 微分低通滤波系数 (0=无滤波)
        kp: float = None,
        ki: float = None,
        kd: float = None,
    ):
        if gains is None:
            gains = PIDGains(
                Kp=1.0 if kp is None else kp,
                Ki=0.0 if ki is None else ki,
                Kd=0.0 if kd is None else kd,
            )
        else:
            gains = PIDGains(
                Kp=gains.Kp if kp is None else kp,
                Ki=gains.Ki if ki is None else ki,
                Kd=gains.Kd if kd is None else kd,
            )

        self.Kp = gains.Kp
        self.Ki = gains.Ki
        self.Kd = gains.Kd
        self.dt = dt
        self.output_min, self.output_max = output_limit
        self.anti_windup = anti_windup
        self.alpha = derivative_filter_alpha

        self.reset()

    def reset(self):
        """重置控制器状态"""
        self._prev_error = 0.0
        self._integral = 0.0
        self._filtered_derivative = 0.0
        self._last_output = 0.0

    def step(self, setpoint: float, measurement: float) -> float:
        """单步 PID 计算

        Args:
            setpoint: 目标值
            measurement: 当前测量值

        Returns:
            control_output: 控制输出
        """
        error = setpoint - measurement

        # P 项
        p_term = self.Kp * error

        # I 项 (带抗积分饱和)
        self._integral += error * self.dt
        if self.anti_windup:
            # 输出限幅时停止积分累积；np.clip 同时兼容标量和向量控制。
            i_term = self.Ki * self._integral
            i_term = np.clip(i_term, self.output_min, self.output_max)
            if self.Ki != 0:
                self._integral = i_term / (self.Ki + 1e-8)
        else:
            i_term = self.Ki * self._integral

        # D 项 (带低通滤波)
        raw_derivative = (error - self._prev_error) / (self.dt + 1e-8)
        self._filtered_derivative = (
            self.alpha * raw_derivative +
            (1 - self.alpha) * self._filtered_derivative
        )
        d_term = self.Kd * self._filtered_derivative

        # 总输出 + 限幅
        output = np.clip(p_term + i_term + d_term, self.output_min, self.output_max)

        self._prev_error = error
        self._last_output = output
        return output

    def compute(self, setpoint, measurement):
        """兼容教学脚本的命名：compute(setpoint, measurement) 等价于 step()."""
        return self.step(setpoint, measurement)

    def set_gains(self, Kp: float = None, Ki: float = None, Kd: float = None):
        """在线调整增益"""
        if Kp is not None: self.Kp = Kp
        if Ki is not None: self.Ki = Ki
        if Kd is not None: self.Kd = Kd


class JointPIDController:
    """多关节 PID 控制器

    为每个关节维护独立的 PID 控制器，适用于机械臂关节空间控制。
    """

    def __init__(self, n_joints: int, gains: PIDGains = PIDGains(), **kwargs):
        self.n_joints = n_joints
        self.controllers = [PIDController(gains, **kwargs) for _ in range(n_joints)]

    def step(self, setpoint: np.ndarray, measurement: np.ndarray) -> np.ndarray:
        """多关节 PID 计算

        Args:
            setpoint: 目标关节位置 (n_joints,)
            measurement: 当前关节位置 (n_joints,)

        Returns:
            torque/velocity commands (n_joints,)
        """
        return np.array([
            self.controllers[i].step(sp, meas)
            for i, (sp, meas) in enumerate(zip(setpoint, measurement))
        ])

    def reset(self):
        for ctrl in self.controllers:
            ctrl.reset()


# ── 调参工具 ──

def ziegler_nichols_tuning(Ku: float, Tu: float, mode: str = "PI") -> PIDGains:
    """Ziegler-Nichols 临界比例度法

    Args:
        Ku: 临界增益 (系统在纯P控制下产生持续振荡时的 Kp)
        Tu: 临界振荡周期 (s)
        mode: 'P', 'PI', 'PID'

    Returns:
        PIDGains
    """
    if mode == "P":
        return PIDGains(Kp=0.5 * Ku)
    elif mode == "PI":
        return PIDGains(Kp=0.45 * Ku, Ki=0.54 * Ku / Tu)
    elif mode == "PID":
        return PIDGains(Kp=0.6 * Ku, Ki=1.2 * Ku / Tu, Kd=0.075 * Ku * Tu)
    else:
        raise ValueError(f"Unknown mode: {mode}")


# ── 演示 ──

def demo_step_response():
    """PID 阶跃响应演示"""
    import matplotlib.pyplot as plt

    # 一阶惯性+纯滞后系统的简单模拟
    def plant(u: float, y_prev: float, dt: float) -> float:
        tau = 0.5  # 时间常数
        K = 1.0    # 增益
        return y_prev + dt * (K * u - y_prev) / tau

    pid = PIDController(
        PIDGains(Kp=3.0, Ki=1.0, Kd=0.2),
        dt=0.01,
        output_limit=(-5, 5),
        anti_windup=True,
    )

    setpoint = 1.0
    y = 0.0
    t, y_hist, sp_hist, u_hist = [], [], [], []

    for i in range(500):
        u = pid.step(setpoint, y)
        y = plant(u, y, 0.01)

        t.append(i * 0.01)
        y_hist.append(y)
        sp_hist.append(setpoint)
        u_hist.append(u)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6))
    ax1.plot(t, sp_hist, 'r--', label='Setpoint')
    ax1.plot(t, y_hist, 'b-', label='Output')
    ax1.set_ylabel('Position')
    ax1.legend()
    ax1.grid(True)
    ax1.set_title('PID Step Response')

    ax2.plot(t, u_hist, 'g-', label='Control Signal')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Control')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig("outputs/pid_step_response.png", dpi=150)
    plt.close()
    print("PID 阶跃响应图保存到 outputs/pid_step_response.png")


if __name__ == "__main__":
    demo_step_response()
