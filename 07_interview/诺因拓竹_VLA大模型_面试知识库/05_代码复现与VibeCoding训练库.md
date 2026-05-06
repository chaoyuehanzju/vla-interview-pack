# 代码复现与 Vibe Coding 训练库

> 目标：面试现场如果让你“写一下”“复现一下”“搭个小 demo”，你能快速拆解并交付一个最小可运行版本。

---

## 1. 现场写代码的通用流程

```text
1. 复述需求：输入是什么，输出是什么，边界是什么。
2. 先做 MVP：只保留核心路径，不先堆工程。
3. 写可测试函数：避免所有逻辑塞 main。
4. 自测 2-3 个样例：正常、边界、异常。
5. 解释复杂度和下一步扩展。
```

面试时可以直接说：

> 我先写一个最小可运行版本，保证主链路正确；如果后面还有时间，我再补日志、异常处理和性能优化。

---

## 2. 必练任务 1：手写 Multi-Head Attention

### 目标

不用 `nn.MultiheadAttention`，手写一个最小版 MHA，支持 batch 输入和可选 mask。

### 必须讲清楚

- 输入形状：`x: [B, T, C]`
- head 维度：`head_dim = C // num_heads`
- Q/K/V reshape：`[B, H, T, D]`
- 注意力分数：`Q @ K^T / sqrt(D)`
- mask：通常 broadcast 到 `[B, 1, T, T]`

### 参考代码

```python
import math
import torch
from torch import nn


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, dim = x.shape
        qkv = self.qkv(x)
        qkv = qkv.view(bsz, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        scores = q @ k.transpose(-2, -1)
        scores = scores / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        attn = self.drop(attn)
        out = attn @ v
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.proj(out)


if __name__ == "__main__":
    torch.manual_seed(0)
    x = torch.randn(2, 4, 16)
    causal = torch.tril(torch.ones(4, 4)).view(1, 1, 4, 4)
    mha = MultiHeadSelfAttention(embed_dim=16, num_heads=4)
    y = mha(x, causal)
    print(y.shape)
```

面试解释：

> 这段代码最关键的是维度变换。线性层一次性生成 QKV，再拆成多头；attention 在每个 head 内单独做，最后把 head 拼回原 embed 维度。

---

## 3. 必练任务 2：最小 ReAct Agent

### 需求

写一个 Agent loop，能根据模型输出选择工具、执行工具、把观察结果追加到上下文，再继续。

### MVP 结构

```python
TOOLS = {
    "search_doc": search_doc,
    "calc": calc,
}

def agent_loop(question, llm, max_steps=5):
    messages = [{"role": "user", "content": question}]
    for _ in range(max_steps):
        action = llm(messages)
        if action["type"] == "final":
            return action["answer"]
        tool = TOOLS[action["tool"]]
        obs = tool(**action["args"])
        messages.append({"role": "assistant", "content": str(action)})
        messages.append({"role": "tool", "content": str(obs)})
    return "未能在步数限制内完成"
```

要能讲：

- 工具白名单。
- 参数校验。
- max step 防死循环。
- 工具日志 trace。
- final answer 必须基于 observation。

---

## 4. 必练任务 3：Function Calling 参数校验

### 需求

给定模型输出的 JSON，校验工具名和参数是否合法。

### 面试重点

- 不信任模型输出。
- 工具层做 schema 校验。
- 危险工具要二次确认。
- 错误信息返回给模型可用于自我修正。

---

## 5. 必练任务 4：Action Chunk Queue

### 需求

实现一个 action queue：policy 一次输出 `k` 个动作，控制器每步消费一个。

### 伪代码

```python
from collections import deque


class ActionChunkRunner:
    def __init__(self, policy, chunk_size):
        self.policy = policy
        self.chunk_size = chunk_size
        self.queue = deque()

    def reset(self):
        self.queue.clear()

    def select_action(self, obs):
        if not self.queue:
            chunk = self.policy(obs)
            assert len(chunk) == self.chunk_size
            self.queue.extend(chunk)
        return self.queue.popleft()
```

追问回答：

> 这个结构的风险是 chunk 边界可能出现动作跳变，所以真机部署时要监控边界前后动作差值，必要时做 temporal ensemble 或阶段切换时 flush queue。

---

## 6. 必练任务 5：Temporal Ensemble

### 需求

多个历史 chunk 对同一时刻都给出动作预测，用指数权重融合。

### 要点

- 新 chunk 更可信还是旧 chunk 更平滑，要通过权重控制。
- 平滑和响应速度是 trade-off。
- 进入接触阶段或任务切换时，旧 chunk 可能过期。

---

## 7. 必练任务 6：RAG 检索评测

### 需求

给一组问题和标准证据，统计 top-k 检索是否命中。

### 指标

- Recall@k
- MRR
- 答案引用准确率
- 无证据拒答率

面试解释：

> RAG 不能只看最终回答，因为回答好坏混合了检索和生成。我要先单独评估检索命中，再评估生成是否忠实于证据。

---

## 8. 必练任务 7：机器人动作数据校验

### 校验项

- 时间戳单调递增。
- 图像帧和 action 数量匹配。
- action 是否超出关节限位。
- 是否存在长时间重复动作。
- gripper 编码是否一致。

---

## 9. 必练任务 8：Damped Least Squares IK

### 公式

```text
dq = J^T (J J^T + lambda^2 I)^-1 dx
```

解释：

> DLS 是在伪逆 IK 上加阻尼，接近奇异点时更稳定。代价是精度和速度会保守一些。

---

## 10. 必练任务 9：LLM Serving 小压测

### 要统计

- 首 token 延迟。
- tokens/s。
- 并发请求数。
- 显存占用。
- 平均上下文长度。

面试解释：

> 大模型产品落地不能只说“模型效果好”，还要看服务成本和用户等待时间。

---

## 11. 必练任务 10：3D 打印故障诊断助手 MVP

### 输入

- 机型、材料、喷嘴、层高、温度。
- 用户描述。
- 失败图片或日志。

### 输出

- 最可能原因。
- 验证步骤。
- 低风险修复建议。
- 引用来源。

MVP 不需要一开始就做完整多模态，可以先用结构化表单 + RAG 文档 + LLM 生成诊断。

