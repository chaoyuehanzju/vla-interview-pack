# 06_vla - 视觉-语言-动作 (VLA) 模型

## 文件说明

| 文件 | 描述 |
|------|------|
| `openvla_inference.py` | OpenVLA 推理接口 (7B Prismatic VLM + Action Head) |

## 核心概念

- **OpenVLA**: SigLIP+DinoV2 视觉编码 → 7B LLM 融合 → MLP 输出 7-DoF 动作
- **Octo**: 纯 Transformer 多任务策略 (非 VLM)
- **分层 Agent**: 高层 VLM 规划 + 低层 policy 执行

## 模型部署

```bash
# 下载 OpenVLA 权重 (~14GB)
huggingface-cli download openvla/openvla-7b --local-dir weights/openvla-7b

# 推理演示 (stub 模式无需 GPU)
python 06_vla/openvla_inference.py