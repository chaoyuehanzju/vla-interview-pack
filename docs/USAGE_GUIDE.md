# 🚀 VLA 仿真学习环境 - 使用指南

## 环境快速验证

```bash
# 使用 vla conda 环境的 Python
/home/ubuntu2204/anaconda3/envs/vla/bin/python scripts/verify_env.py
```

## 已安装组件

| 组件 | 版本 | 用途 |
|------|------|------|
| PyTorch | 2.10.0+cu128 | 深度学习框架 |
| CUDA | 12.8 | GPU 加速 (RTX 4070) |
| MuJoCo | 3.8.0 | 物理仿真引擎 |
| PyBullet | ✅ | 备用仿真器 |
| Gymnasium | 1.2.3 | RL 环境接口 |
| Gymnasium-Robotics | 1.4.2 | 机器人 RL 环境 |
| Stable-Baselines3 | 2.8.0 | RL 算法库 |
| ROS 2 | Humble | 机器人中间件 |

## 仿真脚本

### 1. 正运动学验证
```bash
/home/ubuntu2204/anaconda3/envs/vla/bin/python scripts/simulate_kinematics.py
# 带可视化: --view
```

### 2. 逆运动学 (IK) 求解
```bash
MPLBACKEND=Agg /home/ubuntu2204/anaconda3/envs/vla/bin/python scripts/simulate_ik.py
# 输出图表: outputs/ik_trajectory.png
```

### 3. RRT/RRT* 路径规划
```bash
MPLBACKEND=Agg /home/ubuntu2204/anaconda3/envs/vla/bin/python scripts/simulate_rrt.py
# MuJoCo 可视化: scripts/simulate_rrt.py --view
```

### 4. MuJoCo 场景加载
```bash
/home/ubuntu2204/anaconda3/envs/vla/bin/python -c "
import mujoco
model = mujoco.MjModel.from_xml_path('third_party/mujoco_menagerie/universal_robots_ur5e/ur5e.xml')
print(f'Official UR5e model loaded: {model.nq} dof')
"
```

## 算法仓库 (algos/)

| 算法 | 文件 | 状态 |
|------|------|------|
| Diffusion Policy | algos/diffusion_policy/ | ✅ 已注册 |
| MoGA-Mamba | algos/moga_mamba/ | ✅ 已注册 |
| RRT/RRT* | scripts/simulate_rrt.py | ✅ 可运行 |
| 数值 IK (DLS) | scripts/simulate_ik.py | ✅ 可运行 |
| 正运动学 | scripts/simulate_kinematics.py | ✅ 可运行 |

## 排障记录

### MuJoCo XML 兼容性问题 (3.8.0)
1. **CDATA 包裹**: XML 被 `<![CDATA[...]]>` 包裹 → 已修复
2. **builtin texture**: `builtin="wood"` 已移除 → 使用 rgba 纯色
3. **forcerange**: `forcelimited="true"` 无 forcerange → 已移除
4. **free joint 嵌套**: block 从 table 子节点移出到 worldbody
5. **camera parent**: `parent="ee_site"` 不合法 → 改为固定相机
6. **keyframe qpos 尺寸**: 13 值 vs 19 值 → 已修正

### Conda 激活
```bash
# 不要用 conda activate，直接用绝对路径
/home/ubuntu2204/anaconda3/envs/vla/bin/python <script>
```

### Matplotlib 显示
```bash
# 使用 Agg 后端避免 plt.show() 阻塞
MPLBACKEND=Agg /home/ubuntu2204/anaconda3/envs/vla/bin/python <script>
