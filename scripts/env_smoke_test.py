#!/usr/bin/env python3
"""Environment smoke test - runs from project root."""
import sys, os, importlib

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

print("=" * 60)
print("🔍 VLA Environment Smoke Test")
print(f"Python: {sys.version}")
print(f"Working Dir: {os.getcwd()}")
print("=" * 60)

# --- Core scientific ---
print("\n--- Core Scientific ---")
for name, pkg in [("numpy","numpy"),("scipy","scipy"),("matplotlib","matplotlib"),
                   ("opencv","cv2"),("h5py","h5py"),("Pillow","PIL")]:
    try:
        m = __import__(pkg)
        print(f"  {name} ✅ {getattr(m,'__version__','')}")
    except: print(f"  {name} ❌")

# --- PyTorch & CUDA ---
print("\n--- Deep Learning ---")
try:
    import torch; print(f"  torch ✅ {torch.__version__} | CUDA={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"    GPU: {torch.cuda.get_device_name(0)} | VRAM: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}GB")
except: print("  torch ❌")

# --- Simulation ---
print("\n--- Simulation ---")
try: import mujoco; print(f"  mujoco ✅ {mujoco.__version__}")
except: print("  mujoco ❌")
try: import pybullet; print(f"  pybullet ✅")
except: print("  pybullet ❌")
try: import gymnasium; print(f"  gymnasium ✅ {gymnasium.__version__}")
except: print("  gymnasium ❌")
try: import gymnasium_robotics; print(f"  gymnasium_robotics ✅")
except: print("  gymnasium_robotics ❌")
try: import stable_baselines3; print(f"  stable_baselines3 ✅ {stable_baselines3.__version__}")
except: print("  stable_baselines3 ❌")

# --- RL/IL extras ---
print("\n--- RL/IL Extras ---")
try:
    import wandb; print(f"  wandb ✅ {wandb.__version__}")
except: print("  wandb ❌")
try:
    import datasets; print(f"  datasets ✅ {datasets.__version__}")
except: print("  datasets ❌")
try:
    import lerobot; print(f"  lerobot ✅ {lerobot.__version__}")
except: print("  lerobot ❌")

# --- Robotics ---
print("\n--- Robotics ---")
try: import ikpy; print("  ikpy ✅")
except: print("  ikpy ❌")
try: import pytransform3d; print("  pytransform3d ✅")
except: print("  pytransform3d ❌")

# --- Project Modules ---
print("\n--- Project Modules ---")
try:
    import importlib
    m = importlib.import_module('05_rl_il')
    print(f"  05_rl_il package ✅ ({dir(m)})")
except Exception as e:
    print(f"  05_rl_il ❌ {e}")

print("\n" + "=" * 60)
print("🏁 Smoke test complete")