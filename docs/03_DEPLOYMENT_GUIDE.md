# 📙 03 模型部署详解

> **目标**: 掌握 ONNX 导出、TensorRT 量化、边缘设备部署
> **前置**: PyTorch 基础、GPU 编程概念
> **本讲时长**: 1.5-2 小时

---

## 1. 为什么要模型部署？

```
训练环境 vs 生产环境:

训练:  GPU 服务器, PyTorch/TF, FP32, 大 batch
生产:  Jetson/边缘设备, ONNX/TensorRT, int8, batch=1
       └── 关键约束: 延迟 < 30ms, 功耗 < 15W, 内存 < 4GB

部署目标:
  1. 推理速度 ↑ (实时控制要求)
  2. 模型体积 ↓ (边缘存储有限)
  3. 功耗 ↓ (电池供电机器人)
  4. 跨平台 (x86 ↔ ARM ↔ CUDA)
```

---

## 2. ONNX 导出

### 2.1 什么是 ONNX？

```
ONNX = Open Neural Network Exchange

作用: 统一深度学习模型格式，跨框架互操作

工作流:
  PyTorch Model → torch.onnx.export() → model.onnx
  model.onnx → onnxruntime → 推理 (CPU/CUDA/TensorRT/OpenVINO)
```

### 2.2 PyTorch → ONNX 导出

```python
import torch
import torch.onnx

# 1. 定义/加载你的模型
from 05_rl_il.bc_trainer import BCPolicy
model = BCPolicy(obs_dim=9, act_dim=2, hidden=256)
model.load_state_dict(torch.load("bc_checkpoint.pt"))
model.eval()

# 2. 创建一个虚拟输入 (确定输入 shape)
dummy_input = torch.randn(1, 9)  # (batch=1, obs_dim=9)

# 3. 导出 ONNX
torch.onnx.export(
    model,                          # 模型
    dummy_input,                    # 示例输入
    "bc_policy.onnx",              # 输出文件
    export_params=True,            # 保存模型参数
    opset_version=17,              # ONNX opset 版本
    do_constant_folding=True,      # 常量折叠优化
    input_names=['observations'],   # 输入名
    output_names=['actions'],       # 输出名
    dynamic_axes={                 # 动态维度
        'observations': {0: 'batch'},
        'actions': {0: 'batch'},
    }
)

print("✅ Exported to bc_policy.onnx")
```

### 2.3 ONNX 模型验证

```python
import onnx
import onnxruntime as ort

# 1. 验证 ONNX 模型是否合法
onnx_model = onnx.load("bc_policy.onnx")
onnx.checker.check_model(onnx_model)
print("✅ ONNX model is valid")

# 2. ONNX Runtime 推理 (对比 PyTorch 输出)
# PyTorch 推理
with torch.no_grad():
    torch_out = model(dummy_input).numpy()

# ONNX Runtime 推理
session = ort.InferenceSession("bc_policy.onnx")
onnx_out = session.run(None, {"observations": dummy_input.numpy()})

# 验证一致性
assert np.allclose(torch_out, onnx_out[0], atol=1e-5), "Output mismatch!"
print("✅ ONNX output matches PyTorch")
```

### 2.4 导出注意事项

| 问题 | 原因 | 解决方案 |
|------|------|----------|
| `TracerWarning` | 模型中有动态控制流 | 用 `torch.jit.script` 或重写 |
| 导出失败 | 不支持的 op | 升级 opset, 或用 `torch.onnx.register_custom_op` |
| 性能差 | 没有用 `do_constant_folding` | 开启常量折叠 |
| 动态 shape 失败 | 没设 `dynamic_axes` | 明确标注 batch 维度 |

---

## 3. TensorRT 量化

### 3.1 TensorRT 原理

```
TensorRT = NVIDIA 推理优化引擎

优化技术:
  1. 层融合 (Layer Fusion): Conv+BN+ReLU → 单一 kernel
  2. 精度校准 (Precision Calibration): FP32 → FP16/int8 量化
  3. 内核自调 (Kernel Auto-tuning): 为特定 GPU 选择最优实现
  4. 动态张量内存 (Dynamic Tensor Memory): 减少显存分配开销
  5. 多流执行 (Multi-stream): 并行处理多个请求
```

### 3.2 FP16 精度 (最简单)

```python
import torch
import tensorrt as trt

# 方式1: PyTorch 原生 FP16 (不需要 TensorRT)
model_fp16 = model.half()  # 转换所有参数为 float16
dummy_input_fp16 = dummy_input.half()

with torch.no_grad():
    output = model_fp16(dummy_input_fp16)

# 性能对比 (典型)
# FP32: 10ms → FP16: 5ms (2x 加速)
# 精度损失: < 0.1%
```

### 3.3 INT8 量化 (更激进的优化)

```python
# PyTorch → ONNX → TensorRT INT8 量化
# 步骤:

# 1. ONNX → TensorRT Engine (with INT8 calibration)
import tensorrt as trt

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

def build_engine_int8(onnx_path, engine_path, calib_dataset):
    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)

    with open(onnx_path, 'rb') as f:
        parser.parse(f.read())

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1GB

    # 关键: 开启 INT8 量化
    config.set_flag(trt.BuilderFlag.INT8)

    # 设置 INT8 校准器
    config.int8_calibrator = MyCalibrator(calib_dataset)

    # 构建引擎
    engine = builder.build_serialized_network(network, config)

    with open(engine_path, 'wb') as f:
        f.write(engine)

    return engine


class MyCalibrator(trt.IInt8EntropyCalibrator2):
    """INT8 校准器: 用少量真实数据确定量化范围"""
    def __init__(self, calibration_data):
        super().__init__()
        self.calibration_data = calibration_data
        self.current_index = 0
        # 分配 GPU buffer
        self.device_input = cuda.mem_alloc(
            calibration_data[0].nbytes * len(calibration_data)
        )

    def get_batch_size(self):
        return len(self.calibration_data)

    def get_batch(self, names):
        if self.current_index < len(self.calibration_data):
            batch = self.calibration_data[self.current_index]
            self.current_index += 1
            cuda.memcpy_htod(self.device_input, batch.numpy().ravel())
            return [int(self.device_input)]
        return None

    def read_calibration_cache(self):
        # 可选: 缓存校准结果
        return None

    def write_calibration_cache(self, cache):
        pass


# 2. TensorRT 推理
def infer_trt(engine, input_data):
    """用 TensorRT engine 推理"""
    from cuda import cudart  # pycuda

    runtime = trt.Runtime(TRT_LOGGER)
    engine = runtime.deserialize_cuda_engine(engine)
    context = engine.create_execution_context()

    # 分配输入/输出 buffer
    input_buf = cudart.cudaMalloc(input_data.nbytes)[1]
    output_buf = cudart.cudaMalloc(output_size)[1]

    # 复制输入到 GPU
    cudart.cudaMemcpy(input_buf, input_data.numpy().ravel(),
                      input_data.nbytes, cudart.cudaMemcpyKind.cudaMemcpyHostToDevice)

    # 执行推理
    context.execute_v2([int(input_buf), int(output_buf)])

    # 复制输出回 CPU
    output = np.empty(output_shape, dtype=np.float32)
    cudart.cudaMemcpy(output.ravel(), output_buf,
                      output.nbytes, cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost)

    return output
```

### 3.4 精度-速度权衡总结

```
┌────────────────┬─────────┬──────────┬──────────────┐
│     方法       │  速度   │ 模型大小  │  精度损失     │
├────────────────┼─────────┼──────────┼──────────────┤
│ FP32 (baseline)│  1x     │ 100%     │  0%          │
│ FP16           │ 1.5-2x  │ 50%      │ <0.1%        │
│ INT8 (PTQ)     │ 2-3x    │ 25%      │ 0.1-0.5%     │
│ INT8 (QAT)     │ 2-3x    │ 25%      │ <0.1%        │
│ INT4 (AWQ)     │ 3-4x    │ 12.5%    │ 0.5-2%       │
└────────────────┴─────────┴──────────┴──────────────┘

推荐路径:
  简单模型 (MLP/CNN) → ONNX + INT8 (FP16 就够)
  大模型 (VLA/LLM)  → bitsandbytes int8 或 AWQ int4
```

---

## 4. 边缘设备部署

### 4.1 NVIDIA Jetson 部署

```bash
# Jetson Orin Nano (8GB) 部署示例

# 1. 安装 Jetson 优化版 PyTorch
# 下载地址: https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048
sudo pip install torch-2.1.0-cp38-cp38m-linux_aarch64.whl

# 2. 安装 ONNX Runtime (ARM64)
pip install onnxruntime-gpu  # Jetson 优化版

# 3. 导出并运行
# 在 x86 主机上导出 ONNX → 复制到 Jetson → 推理

# 4. 性能测试
python benchmark.py --model bc_policy.onnx --device cuda --iterations 1000
# 预期: < 5ms latency on Orin Nano
```

### 4.2 Raspberry Pi + Coral TPU 部署

```python
# 边缘 TPU 部署 (Google Coral)
# 适用于: 轻量 CNN 推理 (< 10M 参数)

import tflite_runtime.interpreter as tflite

# 1. PyTorch → TFLite → Edge TPU 编译
# (在 x86 上完成转换)

# 2. 在 Raspberry Pi 上运行
interpreter = tflite.Interpreter(
    model_path="bc_policy_edgetpu.tflite",
    experimental_delegates=[
        tflite.load_delegate('libedgetpu.so.1')
    ]
)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

interpreter.set_tensor(input_details[0]['index'], input_data)
interpreter.invoke()
output = interpreter.get_tensor(output_details[0]['index'])
```

### 4.3 Web 端部署 (浏览器推理)

```python
# ONNX Runtime Web
# 用于: 在线 Demo、可视化展示
# 不需要: GPU 服务器

# 1. 导出 ONNX (同上面步骤)

# 2. 前端 JavaScript 推理
"""
<script src="https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/ort.min.js"></script>
<script>
async function runModel(inputData) {
    const session = await ort.InferenceSession.create('./bc_policy.onnx');
    const input = new ort.Tensor('float32', inputData, [1, 9]);
    const outputs = await session.run({ observations: input });
    return outputs.actions.data;  // action array
}
</script>
"""
```

---

## 5. 推理优化技巧

### 5.1 批处理合并

```python
# ❌ 差: 逐帧推理 (每次都启动 GPU kernel)
for obs in observations:
    action = model(obs)  # GPU kernel launch overhead

# ✅ 好: 批量推理 (一次 GPU kernel 处理多帧)
batch_obs = torch.stack(observations)  # (B, obs_dim)
batch_actions = model(batch_obs)        # 单次 kernel launch
```

### 5.2 异步推理 + 流水线

```python
# 生产者-消费者: 推理和生产解耦
import threading
import queue

class AsyncInferencePipeline:
    def __init__(self, model, max_pending=2):
        self.model = model
        self.pending_buffers = queue.Queue(maxsize=max_pending)

    def predict_async(self, obs):
        """异步推理: 立即返回 Future"""
        future = queue.Queue(maxsize=1)
        self.pending_buffers.put((obs, future))
        # 后台线程处理推理
        return future

    def _infer_loop(self):
        """后台推理线程"""
        while True:
            obs, future = self.pending_buffers.get()
            with torch.no_grad():
                action = self.model(obs)
            future.put(action)
```

### 5.3 模型剪枝

```python
import torch.nn.utils.prune as prune

# L1 非结构化剪枝: 移除不重要的权重
prune.l1_unstructured(
    model.net[0],  # 第一个 Linear 层
    name="weight",
    amount=0.3,    # 移除 30% 权重
)

# 查看稀疏度
sparsity = 100. * float(torch.sum(model.net[0].weight == 0)) / model.net[0].weight.nelement()
print(f"Sparsity: {sparsity:.1f}%")
```

---

## 6. 项目中的部署示例

### 6.1 BC Policy 完整部署流程

```bash
# Step 1: 训练模型
python 05_rl_il/bc_trainer.py --dataset lerobot/pusht --epochs 100 --save checkpoints/bc_pusht.pt

# Step 2: 导出 ONNX
python -c "
from 05_rl_il.bc_trainer import BCPolicy
import torch

model = BCPolicy(9, 2, 256)
model.load_state_dict(torch.load('checkpoints/bc_pusht.pt'))
model.eval()

dummy = torch.randn(1, 9)
torch.onnx.export(model, dummy, 'checkpoints/bc_pusht.onnx',
                  opset_version=17, input_names=['obs'], output_names=['act'])
print('ONNX exported!')
"

# Step 3: 性能测试
python -c "
import onnxruntime as ort
import numpy as np
import time

session = ort.InferenceSession('checkpoints/bc_pusht.onnx')
obs = np.random.randn(1, 9).astype(np.float32)

# Warmup
for _ in range(10):
    session.run(None, {'obs': obs})

# Benchmark
start = time.time()
for _ in range(1000):
    session.run(None, {'obs': obs})
elapsed = time.time() - start
print(f'Avg latency: {elapsed/1000*1000:.2f} ms')
"
```

### 6.2 OpenVLA 量化推理

```bash
# OpenVLA 7B 在 RTX 4070 上的部署方案

# 方案 A: bitsandbytes int8 (推荐)
python -c "
from transformers import AutoModelForVision2Seq
import torch

model = AutoModelForVision2Seq.from_pretrained(
    'openvla/openvla-7b',
    load_in_8bit=True,
    device_map='auto',
    trust_remote_code=True,
)
print(f'VRAM used: {torch.cuda.max_memory_allocated()/1e9:.1f} GB')
"

# 方案 B: AWQ int4 (更节约显存)
# pip install autoawq
# autoawq quantize --model openvla/openvla-7b --bits 4 --output openvla-7b-awq
```

---

## 7. 面试常见部署问题

| 问题 | 回答要点 |
|------|----------|
| "ONNX 是什么？" | 跨框架模型交换格式，定义统一的计算图 IR，通过 onnxruntime 在不同硬件上执行 |
| "为什么不直接用 PyTorch 推理？" | PyTorch 带训练依赖，内存占用大，没做推理优化；ONNX/TensorRT 专为推理设计 |
| "FP16/int8 为什么能加速？" | Tensor Core 对半精度有硬件加速；int8 减少内存带宽占用；层融合减少 kernel launch |
| "如何确定量化精度损失？" | 在测试集上对比量化前后输出分布，KL 散度 < 0.01 可接受 |
| "边缘设备怎么选？" | CNN < 10M 参数 → Coral TPU；中型模型 → Jetson Orin；大模型 VLA → 云端推理或 int4 |

---

**下一讲**: `docs/04_INTERVIEW_SCRIPTS.md` — 面试讲稿与 STAR 项目描述