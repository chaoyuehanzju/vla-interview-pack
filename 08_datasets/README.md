# 08_datasets - 数据集管理

## 文件说明

| 文件 | 描述 |
|------|------|
| `dataset_loader.py` | 统一数据集加载接口 (LeRobot/OXE/RoboNet) |

## 支持的数据集

| 数据集 | 格式 | 加载器 |
|--------|------|--------|
| LeRobot | HuggingFace Datasets | `LeRobotLoader` |
| OXE (Open X-Embodiment) | RLDS/TFRecord | `OXEDatasetLoader` |
| RoboNet | TFRecord | `RoboNetLoader` |

## 演示

```bash
python 08_datasets/dataset_loader.py