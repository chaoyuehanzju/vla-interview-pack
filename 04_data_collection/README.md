# 04_data_collection - 示教数据采集与处理

## 文件说明

| 文件 | 描述 |
|------|------|
| `data_collector.py` | 数据采集器 (Episode管理、LeRobot格式导出、键盘遥操作) |

## 核心功能

- **Episode 管理**: 录制多条示教轨迹
- **键盘遥操作**: pygame 实现的 6-DoF + 夹爪控制
- **格式导出**: LeRobot (HF Dataset) 和 OXE (RLDS) 兼容格式

## 演示

```bash
python 04_data_collection/data_collector.py
# 输出: datasets/demo_pick_place/ 下的标准化数据