# 03_simulation (仿真环境模块)

本模块包含该工作台支持的各类仿真环境测试和依赖脚本，方便在实际部署到真机(Sim-to-Real)前，进行强化学习或模仿学习策略验证。

## 当前支持环境
- **Mujoco**：底层物理引擎
- **PushT (LeRobot 包装)**：Diffusion Policy 和 ACT 的经典 2D 验证环境，需要依赖 `gym-pusht` 或 `lerobot` 的封装。

## 快速安装
```bash
http_proxy=http://127.0.0.1:7897 https_proxy=http://127.0.0.1:7897 pip install mujoco gym-pusht
```