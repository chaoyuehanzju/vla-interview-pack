# GitHub 优质项目源码阅读路线

> 创建日期：2026-04-29  
> 本地位置：`../../_external_refs/github_interview_repos/`  
> 目标：不是把项目都跑起来，而是把开源项目变成面试素材：知道为什么看、先看哪里、能回答什么问题、能复现什么最小实验。

---

## 1. 已拉取项目总览

| 项目 | 本地路径 | 服务岗位 | 核心价值 |
|---|---|---|---|
| LeRobot | `../../_external_refs/github_interview_repos/lerobot` | 诺因 | 机器人学习数据、训练、评估基础设施 |
| OpenVLA | `../../_external_refs/github_interview_repos/openvla` | 诺因 | VLA foundation model、动作接口、LIBERO 评估 |
| ACT | `../../_external_refs/github_interview_repos/act` | 诺因 | Action Chunking Transformer、模仿学习 baseline |
| Diffusion Policy | `../../_external_refs/github_interview_repos/diffusion_policy` | 诺因 | 扩散式动作生成、receding horizon control |
| Octo | `../../_external_refs/github_interview_repos/octo` | 诺因 | 通用机器人 policy 的开源参考 |
| LangGraph | `../../_external_refs/github_interview_repos/langgraph` | 诺因 / 拓竹 | 状态图 Agent、可控多步工作流 |
| MCP Python SDK | `../../_external_refs/github_interview_repos/mcp-python-sdk` | 诺因 / 拓竹 | 工具协议、client/server、工具治理 |
| vLLM | `../../_external_refs/github_interview_repos/vllm` | 拓竹 | LLM serving、KV cache、并发吞吐 |
| BambuStudio | `../../_external_refs/github_interview_repos/BambuStudio` | 拓竹 | 3D 打印切片软件、参数、模型处理、设备链路 |
| TripoSR | `../../_external_refs/github_interview_repos/TripoSR` | 拓竹 | 图像到 3D 重建，多模态 3D 方向参考 |

这些仓库使用 shallow + sparse checkout 拉取，只保留 README 和关键源码目录，适合面试阅读，不适合作为完整开发环境。

---

## 2. 诺因智能：VLA / 机器人学习源码路线

### 2.1 LeRobot：先看数据链路，再看 policy

优先阅读：

- `README.md`
- `src/lerobot/scripts/lerobot_record.py`
- `src/lerobot/scripts/lerobot_replay.py`
- `src/lerobot/scripts/lerobot_train.py`
- `src/lerobot/scripts/lerobot_eval.py`
- `src/lerobot/common/policies/act/`
- `src/lerobot/common/policies/diffusion/`

你要形成的面试表达：

> 我看 LeRobot 时不会只看模型，而是先看 record、replay、train、eval 这条链路。因为 VLA 或模仿学习能不能落地，第一步是 observation/action schema、时间同步、动作归一化和回放质量。如果数据链路不稳，后面换什么大模型都很难解释失败。

可复现小任务：

1. 画出 `record -> replay -> train -> eval` 的数据流。
2. 找出 policy 输入输出字段。
3. 对比 ACT 和 Diffusion policy 的 action queue / horizon 设计。

### 2.2 ACT：抓住 action chunking 和 temporal ensemble

优先阅读：

- `README.md`
- `policy.py`
- `imitate_episodes.py`
- `detr/models/detr_vae.py`
- `detr/models/transformer.py`

你要形成的面试表达：

> ACT 的核心不是“用了 Transformer”，而是把连续控制任务改成一次预测未来一段 action chunk。它能缓解人类示教中的短时噪声，但部署时要特别关注 chunk 边界抖动、队列 reset 和接触阶段响应滞后。

可复现小任务：

1. 写一个最小 `ActionChunkRunner`。
2. 统计 chunk 边界前后动作 L2 jump。
3. 解释为什么 chunk 太长会降低 reactive behavior。

### 2.3 Diffusion Policy：抓住动作分布与部署延迟

优先阅读：

- `README.md`
- `diffusion_policy/`
- `diffusion_policy/policy/`
- `diffusion_policy/model/`

你要形成的面试表达：

> Diffusion Policy 的价值是更好地表示多峰动作分布，适合复杂操作。但真机部署时不能只看 success rate，要同时看推理延迟、action queue 是否耗尽、queued actions 是否已经过期，以及控制频率和模型速度是否匹配。

可复现小任务：

1. 梳理 observation horizon、prediction horizon、action horizon。
2. 写一个“推理慢导致队列空”的模拟脚本。
3. 比较 Diffusion Policy 和 ACT 的部署风险。

### 2.4 OpenVLA：抓住输入预处理、action unnormalization、评估

优先阅读：

- `README.md`
- `experiments/robot/openvla_utils.py`
- `experiments/robot/robot_utils.py`
- `experiments/robot/libero/run_libero_eval.py`
- `prismatic/conf/vla.py`
- `prismatic/vla/`

你要形成的面试表达：

> OpenVLA 这类模型的价值是把视觉、语言和动作统一起来，但落到目标机器人时最容易踩的不是“模型不会推理”，而是图像预处理、动作 unnormalization、控制频率和机器人本体动作空间不一致。

可复现小任务：

1. 追踪一次 inference 从图像和指令到 action 的路径。
2. 找出 action normalization / unnormalization 的位置。
3. 总结 LIBERO eval 里 success rate 如何统计。

### 2.5 Octo：看通用机器人 policy 的接口设计

优先阅读：

- `README.md`
- `octo/`
- `scripts/`

面试用途：

> Octo 可以作为 OpenVLA 之外的通用机器人 policy 参考。重点不是背模型名，而是比较不同开源 VLA/robot policy 对 observation、task language、action 的接口设计。

---

## 2.6 极佳视界 GigaAI：世界模型 / VLA / Benchmark 源码路线

本轮新增 3 个 GigaAI 相关仓库：

- `../../_external_refs/github_interview_repos/giga-world-0`
- `../../_external_refs/github_interview_repos/giga-brain-0`
- `../../_external_refs/github_interview_repos/giga-world-policy`

### GigaWorld-0：看世界模型如何成为数据引擎

优先阅读：

- `README.md`
- `configs/giga_world_0_video.py`
- `scripts/pack_data.py`
- `scripts/inference.py`
- `giga_world_0/giga_world_0_trainer.py`

你要形成的面试表达：

> GigaWorld-0 的关键不是“视频生成很强”，而是把世界模型变成 VLA 的数据引擎。读源码时我会先看数据如何被 pack、prompt embedding 如何准备、训练配置如何组织、生成结果如何可视化，再反推这些生成数据怎样进入 VLA 训练或评测。

可复现小任务：

1. 准备一个最小 `mp4 + txt prompt` 数据目录。
2. 阅读 `pack_data.py`，画出 raw video 到 packed data 的数据流。
3. 阅读 `inference.py`，总结模型路径、text encoder、VAE、LoRA 参数如何进入推理。

### GigaBrain-0：看世界模型增强 VLA 如何落到训练和部署

优先阅读：

- `README.md`
- `scripts/convert_from_hdf5.py`
- `scripts/compute_norm_stats.py`
- `scripts/train.py`
- `scripts/inference.py`
- `scripts/inference_server.py`
- `scripts/inference_client.py`
- `giga_brain_0/giga_brain_0_loss.py`
- `giga_brain_0/giga_brain_0_transforms.py`

注意：该仓库包含一个 Windows 不允许的文件名，本地保留为可读源码快照，核心 README、configs、docs、scripts 和 `giga_brain_0/` 代码可正常阅读。

你要形成的面试表达：

> GigaBrain-0 很适合准备工程追问，因为它给了 LeRobot 格式转换、norm stats、训练、推理和 server/client。面试时我会从 action schema、delta mask、embodiment id 和 action chunk 讲起，说明我关注的是 VLA 怎么真正接到机器人上，而不是只背论文结论。

可复现小任务：

1. 阅读 `compute_norm_stats.py`，解释为什么动作归一化和 delta mask 对真机安全很关键。
2. 阅读 `inference_server.py` 和 `inference_client.py`，画出部署接口。
3. 设计一个最小 LeRobot 数据 sanity check：图像尺寸、state dim、action dim、时间戳、任务 prompt。

### GigaWorld-Policy：看 action-centered WAM 如何服务动作预测

优先阅读：

- `Readme.md`
- `scripts/compute_norm_stats.py`
- `scripts/compute_t5_embedding.py`
- `scripts/inference_server.py`
- `scripts/inference_client.py`
- `world_action_model/pipeline/wa_pipeline.py`
- `world_action_model/models/transformer_wa.py`

你要形成的面试表达：

> GigaWorld-Policy 把动作预测放到中心位置。训练时用未来视频动态提供约束，但部署时可以优先输出动作，避免为了控制机器人而完整生成未来视频。这条线适合回答“世界模型怎样从数据引擎进一步走向 policy”。

可复现小任务：

1. 阅读 `compute_t5_embedding.py`，解释语言指令如何变成离线 embedding。
2. 阅读 `wa_pipeline.py`，梳理 observation、language embedding、norm stats 到 action 输出的路径。
3. 对比 GigaWorld-Policy 和 Diffusion Policy：一个借用世界模型动态，一个直接建模动作序列分布。

---

## 3. Agent / 工具调用 / 记忆系统源码路线

### 3.1 LangGraph：把 Agent 从“循环 prompt”变成状态图

优先阅读：

- `README.md`
- `libs/langgraph/`
- `libs/langgraph/tests/test_state.py`
- `libs/langgraph/tests/test_pregel.py`
- `libs/langgraph/tests/test_checkpoint_migration.py`

面试表达：

> 我理解 LangGraph 的价值，是把 Agent 的多步执行显式建模成状态图，而不是靠一个 while loop 和 prompt 硬撑。这样更容易做状态持久化、中断恢复、分支控制和日志追踪。迁移到机器人 Agent 时，就对应任务状态、工具观察、失败恢复和重规划。

### 3.2 MCP Python SDK：看工具协议和 client/server 边界

优先阅读：

- `README.md`
- `src/mcp/client/session.py`
- `src/mcp/client/stdio.py`
- `src/mcp/client/streamable_http.py`
- `src/mcp/shared/session.py`
- `src/mcp/types/`

面试表达：

> MCP 的重点不是“又一个 Agent 框架”，而是把工具、资源、提示词以协议形式暴露出来。它让工具接入和模型调用解耦，也更适合做权限治理、工具复用和多客户端接入。

可复现小任务：

1. 写一个本地 MCP tool server，暴露 `search_doc` 和 `calc`。
2. 写一个 client 调工具并记录 trace。
3. 解释 Function Calling、MCP、ReAct 的关系。

---

## 4. 拓竹：大模型推理 / 3D 打印 / 多模态 3D 源码路线

### 4.1 vLLM：从接口看 serving，再深入 KV cache

优先阅读：

- `README.md`
- `vllm/entrypoints/`
- `vllm/sampling_params.py`
- `vllm/forward_context.py`
- `vllm/vllm_flash_attn/`

面试表达：

> vLLM 的价值在于 serving 效率，尤其是高并发请求下的 KV cache 管理、调度和吞吐优化。拓竹如果做产品级大模型助手，不能只关心模型效果，还要关心首 token 延迟、tokens/s、并发吞吐、显存占用和上下文长度。

可复现小任务：

1. 设计一个压测表：并发数、输入长度、输出长度、首 token 延迟、tokens/s。
2. 解释为什么 batch 提吞吐但可能增加单请求等待。
3. 解释 KV cache 为什么吃显存。

### 4.2 BambuStudio：从业务工作流理解 3D 打印

优先阅读：

- `README.md`
- `src/libslic3r/`
- `src/slic3r/`
- `src/slic3r/Utils/`
- `src/slic3r/GUI/`（如果后续需要可扩大 sparse 路径）

面试表达：

> 拓竹的大模型岗位不应该只理解成聊天机器人。BambuStudio 说明真实产品链路里有模型导入、几何处理、切片参数、材料配置、设备通信、打印状态和用户交互。大模型可以切入知识问答、参数推荐、故障诊断、模型社区理解，但必须尊重切片和设备链路的工程边界。

可复现小任务：

1. 梳理 3D 打印用户流程：模型获取 -> 修复 -> 切片 -> 参数 -> 打印 -> 诊断。
2. 找到和 profile、print host、file transfer 相关的代码。
3. 设计一个“失败诊断助手”的输入字段。

### 4.3 TripoSR：图像到 3D 的轻量参考

优先阅读：

- `README.md`
- `run.py`
- `gradio_app.py`
- `tsr/system.py`
- `tsr/models/`

面试表达：

> TripoSR 可以作为图像到 3D 重建方向的轻量参考。拓竹如果要做 AI 辅助模型生成或模型理解，关键不只是生成好不好看，还要考虑 mesh 质量、可打印性、支撑、尺度、孔洞和非流形问题。

---

## 5. 两家公司面试映射

| 面试主题 | 关联项目 | 你要能答 |
|---|---|---|
| VLA 是什么 | OpenVLA、Octo、LeRobot | 输入输出、动作表示、target-domain adaptation |
| 模仿学习 baseline | ACT、Diffusion Policy、LeRobot | chunk、horizon、temporal ensemble、queue |
| 真机部署坑 | LeRobot、ACT、Diffusion Policy | 归一化、joint order、latency、控制频率 |
| Agent Brain | LangGraph、MCP SDK | 状态图、工具协议、记忆、失败恢复 |
| 大模型服务 | vLLM | KV cache、吞吐、延迟、量化、并发 |
| 3D 打印业务 | BambuStudio、TripoSR | 切片流程、模型质量、失败诊断、参数建议 |

---

## 6. 7 天源码阅读安排

| 天 | 主题 | 任务 |
|---|---|---|
| Day 1 | LeRobot 数据链路 | record/replay/train/eval 画流程图 |
| Day 2 | ACT | 读 `policy.py`，写 ActionChunkRunner |
| Day 3 | Diffusion Policy | 梳理 horizon，写 queue underflow 模拟 |
| Day 4 | OpenVLA | 追踪 inference 和 action unnormalization |
| Day 5 | LangGraph + MCP | 写最小工具调用 Agent |
| Day 6 | vLLM | 总结 KV cache、serving 指标和压测方案 |
| Day 7 | BambuStudio + TripoSR | 写打印失败诊断助手设计稿 |

---

## 7. 面试时怎么说“我看过源码”

不要说：

> 我看过 LeRobot、OpenVLA、Diffusion Policy、vLLM。

更好的说法：

> 我看这些项目时会按链路看。比如 LeRobot 我先看 record/replay/train/eval，确认数据 schema 和动作语义；ACT 我重点看 action chunk 和 queue；OpenVLA 我看 inference 里图像预处理和 action unnormalization；vLLM 我看 serving 入口和 KV cache 相关设计。这样读源码不是为了背文件名，而是为了知道真实系统出问题时应该从哪一层排查。
