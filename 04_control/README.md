# 04_control - 机器人控制算法

## 文件说明

| 文件 | 描述 |
|------|------|
| `pid_controller.py` | PID 控制器 (位置式、抗积分饱和、低通滤波) |
| `impedance_controller.py` | 阻抗/导纳控制器 (6-DOF 笛卡尔空间) |

## 核心概念

- **PID**: 比例-积分-微分控制，工业标准伺服
- **阻抗控制**: 力→位移修正 (M·ẍ + B·ẋ + K·x = F_ext)
- **导纳控制**: 位移→力输出 (机器人位助力控)

## 演示

```bash
python 04_control/pid_controller.py
python 04_control/impedance_controller.py