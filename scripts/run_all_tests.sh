#!/bin/bash
# 脚本：自动测试所有 Python 模块的 Import 与基础语法验证
# 用途：快速发现缺失包或语法错误

echo "======================================"
echo "🚀 开始运行全局模块 Import 测试..."
echo "======================================"

# 激活环境（如果需要）
# source $(conda info --base)/etc/profile.d/conda.sh
# conda activate vla

# 1. 01_kinematics
echo "--------------------------------------"
echo "📦 测试 01_kinematics 模块"
python -c "import sys; sys.path.append('.'); import importlib; importlib.import_module('01_kinematics.ur5_forward_kinematics')" 2>/dev/null
if [ $? -eq 0 ]; then echo "✅ ur5_forward_kinematics 导入成功"; else echo "❌ ur5_forward_kinematics 导入失败"; fi

python -c "import sys; sys.path.append('.'); import importlib; importlib.import_module('01_kinematics.ur5_inverse_kinematics')" 2>/dev/null
if [ $? -eq 0 ]; then echo "✅ ur5_inverse_kinematics 导入成功"; else echo "❌ ur5_inverse_kinematics 导入失败"; fi

# 2. 02_perception
echo "--------------------------------------"
echo "📦 测试 02_perception 模块"
python -c "import sys; sys.path.append('.'); import importlib; importlib.import_module('02_perception.yolo_detector')" 2>/dev/null
if [ $? -eq 0 ]; then echo "✅ yolo_detector 导入成功"; else echo "❌ yolo_detector 导入失败"; fi

python -c "import sys; sys.path.append('.'); import importlib; importlib.import_module('02_perception.foundation_pose')" 2>/dev/null
if [ $? -eq 0 ]; then echo "✅ foundation_pose 导入成功"; else echo "❌ foundation_pose 导入失败"; fi

python -c "import sys; sys.path.append('.'); import importlib; importlib.import_module('02_perception.depth_anything')" 2>/dev/null
if [ $? -eq 0 ]; then echo "✅ depth_anything 导入成功"; else echo "❌ depth_anything 导入失败"; fi

# 3. 05_rl_il
echo "--------------------------------------"
echo "📦 测试 05_rl_il 模块"
python -c "import sys; sys.path.append('.'); import importlib; importlib.import_module('05_rl_il')" 2>/dev/null
if [ $? -eq 0 ]; then echo "✅ 05_rl_il 包封装 (__init__.py) 导入成功"; else echo "❌ 05_rl_il 包封装导入失败"; fi

python -c "import sys; sys.path.append('.'); import importlib; m = importlib.import_module('05_rl_il'); m.LeRobotDataset; m.BCPolicy" 2>/dev/null
if [ $? -eq 0 ]; then echo "✅ 05_rl_il 核心类导出成功"; else echo "❌ 05_rl_il 核心类导出失败"; fi

echo "======================================"
echo "🎉 全局 Import 测试结束！"
echo "======================================"