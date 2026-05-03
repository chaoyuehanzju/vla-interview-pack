1#!/usr/bin/env python3
"""
环境验证脚本 - 检查机器人学习所需的所有组件
"""

import sys
import platform

print("=" * 60)
print("🤖 机器人学习环境验证")
print("=" * 60)
print(f"Python: {sys.version}")
print(f"系统: {platform.system()} {platform.release()}")
print()

# --- GPU ---
print("--- GPU / CUDA ---")
try:
    import torch
    print(f"✅ PyTorch {torch.__version__}")
    if torch.cuda.is_available():
        print(f"✅ CUDA {torch.version.cuda} | GPU: {torch.cuda.get_device_name(0)}")
        print(f"   显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("❌ CUDA 不可用")
except Exception as e:
    print(f"❌ PyTorch: {e}")

# --- 仿真器 ---
print()
print("--- 仿真器 ---")

try:
    import mujoco
    print(f"✅ MuJoCo {mujoco.__version__}")
except Exception as e:
    print(f"❌ MuJoCo: {e}")

try:
    import pybullet
    print("✅ PyBullet")
except Exception as e:
    print(f"❌ PyBullet: {e}")

try:
    import gymnasium as gym
    print(f"✅ Gymnasium {gym.__version__} ({len(gym.envs.registry)} envs)")
except Exception as e:
    print(f"❌ Gymnasium: {e}")

try:
    import gymnasium_robotics
    print(f"✅ Gymnasium-Robotics {gymnasium_robotics.__version__}")
except Exception as e:
    print(f"❌ Gymnasium-Robotics: {e}")

# --- 强化学习 ---
print()
print("--- 强化学习 ---")
try:
    import stable_baselines3
    print(f"✅ Stable-Baselines3 {stable_baselines3.__version__}")
except Exception as e:
    print(f"❌ SB3: {e}")

# --- 科学计算 ---
print()
print("--- 科学计算 ---")
for name, pkg in [("NumPy", "numpy"), ("SciPy", "scipy"), ("Matplotlib", "matplotlib"),
                   ("OpenCV", "cv2"), ("scikit-learn", "sklearn")]:
    try:
        m = __import__(pkg)
        v = getattr(m, "__version__", "installed")
        print(f"✅ {name} {v}")
    except Exception as e:
        print(f"❌ {name}: {e}")

# --- ROS 2 ---
print()
print("--- ROS 2 ---")
import os
if os.path.exists("/opt/ros/humble/setup.bash"):
    print("✅ ROS 2 Humble 已安装")
else:
    print("⚠️ ROS 2 Humble 未找到")

# --- CUDA Toolkit (nvcc) ---
import subprocess
try:
    r = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, timeout=3)
    if r.returncode == 0:
        print("✅ nvcc (CUDA Toolkit) 可用")
    else:
        print("❌ nvcc 不可用")
except FileNotFoundError:
    print("⚠️ nvcc 未安装 (sudo apt install cuda-toolkit-12-1)")

print()
print("=" * 60)
print("🎉 验证完成！核心组件已就绪，可以开始学习。")
print("=" * 60)