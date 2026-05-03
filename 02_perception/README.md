# 02 Perception 感知模块

机器人操作 (Manipulation) 中的三大感知基础能力：

- **目标检测** (Object Detection): 识别场景中的操作对象及其包围框
- **6D 位姿估计** (6D Pose Estimation): 获取目标物体的 3D 位置 + 3D 旋转
- **深度估计** (Depth Estimation): 从 RGB 图生成像素级深度图

## 文件说明

| 文件 | 算法 | 用途 |
|------|------|------|
| `yolo_detector.py` | YOLOv8 | 实时目标检测，获取类别 + 2D 包围框 |
| `foundation_pose.py` | FoundationPose | 6D 位姿估计，无需 CAD 模型的新范式 |
| `depth_anything.py` | DepthAnything V2 | 单目深度估计，任意场景泛化 |

## 安装依赖

```bash
conda activate vla

# YOLOv8
pip install ultralytics

# FoundationPose (需要从 GitHub 安装)
# 见 https://github.com/NVlabs/FoundationPose

# DepthAnything V2 (通过 HuggingFace transformers)
pip install transformers torchvision
```

## 快速测试

```bash
cd 02_perception

# 目标检测
python yolo_detector.py --image ../test_data/scene.jpg --output detections.jpg

# 6D 位姿（需要 FoundationPose 模型权重 + mesh 文件）
python foundation_pose.py --rgb scene.jpg --depth depth.png --intrinsic camera.json

# 深度估计
python depth_anything.py --input scene.jpg --output depth_map.png
```

## 与 LeRobot 集成

感知模块的输出可作为 LeRobot 数据采集 pipeline 的输入，参见 `../04_data_collection/lerobot_converter.py`。

## 面试要点

- **YOLOv8**: Anchor-Free 检测头、CSPDarknet 骨干、多尺度训练
- **FoundationPose**: 统一框架处理未知物体的 6D 位姿，核心在渲染-比对 + 姿态优化
- **DepthAnything**: 通过大规模无标签数据预训练 + 标签数据微调实现泛化