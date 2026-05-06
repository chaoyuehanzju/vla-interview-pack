# 极佳视界 GigaAI 具身基模专项知识库

> 更新时间：2026-04-30  
> 目标岗位：具身基模预训练、后训练、数据闭环、benchmark、VLA / 世界模型相关研发。  
> 使用方式：先用本文件建立版图，再看 `极佳视界_GigaAI_具身基模面试手册.html` 做论文精讲和背诵。

---

## 1. 面试定位

极佳视界这条线不要按“普通 VLA 岗位”准备，而要按“世界模型 + VLA 基模 + 数据闭环 + 评测体系”准备。

你要给面试官留下的画像：

> 我不是只会背 VLA 论文的人。我能把世界模型为什么能成为数据引擎、VLA 为什么需要预训练和后训练、benchmark 如何反向驱动数据闭环讲清楚，也能落到 LeRobot 格式、动作归一化、inference server、失败样本挖掘这些工程细节。

极佳视界公开技术叙事可抽象成三层：

```text
GigaWorld：世界模型 / 数据引擎
  -> 生成可控、多样、时序一致、物理更可信的具身数据

GigaBrain：通用具身大脑 / VLA policy
  -> 把图像、语言、机器人状态映射到动作或子目标

Maker / 本体 / 场景
  -> 让模型进入真实机器人和真实任务，形成数据、训练、评测闭环
```

面试时最稳的表述：

> 我会把“基模 - 本体 - 场景”理解成一个闭环系统。基模负责泛化，本体决定动作空间和物理约束，场景提供任务分布和失败样本。真正难的不是单点模型效果，而是让数据、训练、评测、部署持续互相喂养。

---

## 2. 岗位能力版图

| 岗位方向 | 面试官想验证 | 你必须讲清楚 | 可落地证据 |
|---|---|---|---|
| 具身基模预训练 | 是否懂大规模 robot / video / language / action 数据如何变成 foundation model | 数据 schema、动作表示、跨本体、预训练目标、scale law、数据混合 | Open X-Embodiment、OpenVLA、Octo、GigaBrain-0 |
| 后训练 / policy adaptation | 是否懂从 base model 到可执行 policy 的适配 | SFT、LoRA、偏好/成功样本、RL、失败恢复、动作归一化 | GigaBrain fine-tune、OpenVLA fine-tune、LeRobot |
| 世界模型 / 数据引擎 | 是否懂“生成数据”如何服务机器人学习 | video world model、3D consistency、sim2real、real2real、view transfer、action-conditioned generation | GigaWorld-0、GigaWorld-Policy |
| 数据闭环 | 是否懂如何从真机失败变成下一轮训练数据 | 采集、清洗、标注、失败聚类、active data、回归测试 | 触觉/机械臂项目 + LeRobot 数据链路 |
| Benchmark | 是否懂评测不是跑分，而是发现短板 | 任务分层、domain randomization、OOD、统计显著性、leaderboard 防作弊 | RoboTwin 2.0、RoboChallenge、LIBERO |
| 代码复现 | 是否能快速读 repo、跑通最小链路 | train/inference、norm stats、server/client、日志、可视化 | 本地 `giga-world-0`、`giga-brain-0`、`giga-world-policy` |

---

## 3. 核心知识图谱

### 3.1 世界模型为什么重要

传统机器人学习的瓶颈是数据：真实机器人采集慢、成本高、危险动作不能随便试，任务和场景覆盖也很有限。世界模型路线的核心想法是：

```text
真实数据少
  -> 学一个能预测/生成物理交互过程的世界模型
  -> 生成更多视角、材质、动作、场景变化
  -> 用生成数据预训练或增强 VLA
  -> 再用真实数据校准和评测
```

面试回答：

> 世界模型对具身智能的价值，不是“视频生成更好看”，而是让数据变成可扩展资产。它可以扩充场景、视角、物体外观和动作过程，缓解真实机器人数据稀缺。但它必须被真实评测约束，否则会生成视觉合理但物理不可执行的数据。

### 3.2 VLA 预训练看什么

VLA 预训练不是把图像、文本、动作塞进 Transformer 就结束。关键问题有五个：

1. 数据格式：不同机器人、相机、控制频率、动作维度如何统一。
2. 动作表示：连续动作、离散 action token、delta action、absolute action、action chunk 怎么选。
3. 任务条件：语言指令、目标图像、子目标、embodied CoT 是否参与训练。
4. 训练目标：next action、action chunk、trajectory token、video/action joint prediction。
5. 泛化验证：新物体、新视角、新场景、新本体、新任务是否提升。

一句话：

> 预训练阶段解决“见多识广”，后训练阶段解决“在当前机器人上稳定干活”。

### 3.3 后训练看什么

后训练是面试容易被追问的点。可以按四类回答：

| 类型 | 做什么 | 适合解决 | 风险 |
|---|---|---|---|
| SFT / imitation fine-tuning | 用目标机器人示教数据继续训练 | 本体适配、任务适配 | 容易过拟合，失败恢复弱 |
| LoRA / adapter | 低成本更新局部参数 | 快速适配，多版本实验 | 表达能力有限，需选层 |
| RL / world model RL | 在仿真或世界模型中优化成功率 | 长程任务、稀疏成功指标 | 奖励设计、sim-to-real 偏差 |
| 偏好 / failure-aware training | 让模型区分好坏轨迹 | 提升鲁棒性和安全性 | 偏好标签质量决定上限 |

面试回答：

> 我会把后训练看作“把基模变成当前机器人可控 policy”的过程。第一步是用目标机器人数据做动作归一化和 SFT，第二步用 benchmark 暴露失败类型，第三步把失败样本聚类回灌训练。如果有世界模型或仿真环境，可以把 RL 放在低风险环境中做，再用少量真机验证。

### 3.4 Benchmark 不是排行榜

Benchmark 的价值是让团队知道模型具体输在哪里。

一个好的具身 benchmark 至少要拆成：

- 任务维度：pick/place、fold、open/close、tool use、mobile manipulation。
- 泛化维度：物体、材质、光照、相机、桌面高度、语言表达。
- 本体维度：单臂、双臂、移动底盘、灵巧手。
- 数据维度：zero-shot、few-shot、synthetic only、synthetic + real。
- 指标维度：success rate、time-to-complete、collision、retry、action smoothness、human intervention。

面试回答：

> 我不会只看平均成功率。平均值可能掩盖短板，所以我会按任务、物体、视角、语言和机器人本体切片，看失败模式是否集中。如果失败集中在视角变化，那是感知/数据问题；如果集中在接触阶段，那是动作表示或控制问题；如果集中在长程任务，那可能是子目标规划和状态维护问题。

---

## 4. 必读论文路线

### 第一组：极佳视界主线

1. **GigaWorld-0: World Models as Data Engine to Empower Embodied AI**  
   作用：回答“为什么世界模型能做数据引擎”。  
   重点：Video + 3D，两条生成链路如何让 VLA 获得更多具身数据。

2. **GigaBrain-0: A World Model-Powered Vision-Language-Action Model**  
   作用：回答“世界模型生成的数据如何训练 VLA”。  
   重点：world model-generated data、RGBD、embodied CoT、真实机器人泛化。

3. **GigaWorld-Policy: An Efficient Action-Centered World-Action Model**  
   作用：回答“世界模型如何直接变成更快的 policy”。  
   重点：action-centered WAM、动作预测和视频生成解耦、部署时可不生成视频。

### 第二组：具身基模底座

4. **Open X-Embodiment / RT-X**  
   作用：跨机器人数据标准化和 X-robot policy 的基本盘。

5. **OpenVLA**  
   作用：开源 VLA 代表，适合讲预训练、微调、动作反归一化、部署。

6. **Octo**  
   作用：通用 robot policy 的接口设计，关注 observation/action/task 的适配。

7. **pi0**  
   作用：flow matching 动作生成路线，适合和 action-centered world-action model 对比。

### 第三组：benchmark / 数据生成

8. **RoboTwin 2.0**  
   作用：大规模双臂数据生成、domain randomization、sim-to-real benchmark。

9. **LIBERO / SimplerEnv / RoboChallenge**  
   作用：面试中补充评测意识，不必死背细节，但要会设计实验。

---

## 5. 本地源码阅读路线

本轮已拉取 3 个 GigaAI 相关仓库：

```text
../../_external_refs/github_interview_repos/giga-world-0
../../_external_refs/github_interview_repos/giga-brain-0
../../_external_refs/github_interview_repos/giga-world-policy
```

### 5.1 GigaWorld-0

优先看：

- `README.md`：理解 Video / 3D 数据引擎主线。
- `configs/giga_world_0_video.py`：训练配置。
- `scripts/pack_data.py`：视频和 prompt 如何打包。
- `scripts/inference.py`：生成链路如何跑。
- `giga_world_0/giga_world_0_trainer.py`：训练 loop。

面试表达：

> 我读 GigaWorld-0 时重点看数据如何进入模型、prompt embedding 如何准备、inference 输出如何可视化。它对岗位的价值是让我能把“世界模型数据引擎”拆成可运行的工程链路。

### 5.2 GigaBrain-0

优先看：

- `README.md`：模型、数据、训练、部署总览。
- `scripts/convert_from_hdf5.py`：HDF5 到 LeRobotDataset。
- `scripts/compute_norm_stats.py`：动作和状态归一化。
- `scripts/inference_server.py` / `inference_client.py`：部署时的 server/client。
- `giga_brain_0/giga_brain_0_loss.py`：训练损失。
- `giga_brain_0/giga_brain_0_transforms.py`：输入输出变换。

注意：该仓库包含一个 Windows 不允许的文件名，本地保留为可读源码快照，README、configs、docs、scripts 和 `giga_brain_0/` 代码可正常阅读。

面试表达：

> GigaBrain-0 的 repo 很适合准备工程追问，因为它不是只有论文页，而是给了数据转换、norm stats、训练、推理、server/client。面试时我会从 LeRobot 数据格式和动作归一化讲起，避免只停留在“VLA 很强”的层面。

### 5.3 GigaWorld-Policy

优先看：

- `Readme.md`：action-centered WAM 思路。
- `scripts/compute_norm_stats.py`：动作统计。
- `scripts/compute_t5_embedding.py`：语言 embedding。
- `world_action_model/models/transformer_wa.py`：模型结构。
- `world_action_model/pipeline/wa_pipeline.py`：推理 pipeline。
- `scripts/inference_server.py` / `inference_client.py`：部署链路。

面试表达：

> GigaWorld-Policy 的关键不是“能生成未来视频”，而是把动作预测放到中心位置。训练时用视频动态提供约束，推理时可以只取动作输出，从而降低部署开销。

---

## 6. 高频问答

### Q1：为什么你对极佳视界感兴趣？

答：

> 我对极佳视界最感兴趣的是它把世界模型、VLA 基模、本体和场景放在同一个闭环里。具身智能如果只做 policy，很容易卡在真实数据稀缺；如果只做仿真或视频生成，又可能离真实控制太远。GigaWorld 到 GigaBrain 这条线正好在解决“如何用世界模型提高数据效率，再用真实 benchmark 约束落地效果”。我之前做过触觉分拣、机械臂 Agent 和 RAG/Agent 系统，所以我希望把机器人闭环经验和大模型工程能力用在这类基模训练、数据闭环和评测体系上。

### Q2：世界模型和 VLA 的关系是什么？

答：

> VLA 是执行模型，目标是从观测和指令输出动作；世界模型更像环境和数据引擎，目标是预测或生成物理交互过程。两者的关系可以是：世界模型生成更多可控数据给 VLA 预训练，也可以在后训练中提供低风险试错环境，还可以在规划时预测动作后果。但世界模型不能脱离真实评测，因为生成数据如果物理不可信，反而会污染 policy。

### Q3：怎么设计一个数据闭环？

答：

> 我会从 benchmark 失败出发，而不是盲目采数据。第一步把失败按任务、物体、视角、动作阶段切片；第二步定位原因，是感知、语言、动作表示、归一化还是控制器问题；第三步对每类失败补数据，例如真实示教、世界模型生成、仿真 domain randomization；第四步重新训练并做回归测试，确保新数据提升目标切片且不伤害旧任务。

### Q4：预训练和后训练如何分工？

答：

> 预训练解决通用性，让模型见过足够多任务、物体、视角和动作模式；后训练解决可执行性，让模型适配当前机器人动作空间、控制频率、相机位置和安全约束。具身模型和语言模型不一样，后训练不能只看 loss，还要看真机成功率、碰撞、重试和动作平滑。

### Q5：如果 benchmark 上成功率很低，你怎么排查？

答：

> 我会先做切片分析：按任务、物体、相机、语言、阶段看失败集中在哪里。然后做三类 sanity check：数据 schema 是否错，包括 joint order、delta/absolute、归一化；观测是否错，包括 crop、相机外参、深度质量；控制是否错，包括频率、延迟、限速、action queue。最后再判断是不是模型能力问题。这样可以避免把工程 bug 误判成模型不行。

---

## 7. 反问问题

1. 目前团队在预训练、后训练、benchmark、数据闭环之间是怎样分工的？
2. GigaWorld 生成数据进入 GigaBrain 训练时，团队最关注哪些数据质量指标？
3. 后训练更偏 SFT / imitation，还是也会用世界模型或仿真做 RL？
4. Benchmark 是更偏内部真机任务，还是会参与公开 leaderboard 和社区评测？
5. 杭州团队和北京团队在模型、数据、平台、机器人本体上的协作边界是什么？

---

## 8. 最后背诵版

> 极佳视界这条线我会围绕“世界模型数据引擎 + VLA 具身大脑 + 本体场景闭环”来准备。GigaWorld 解决数据效率，GigaBrain 解决从观测到动作的泛化执行，benchmark 和真机失败样本负责把模型拉回真实物理世界。我能贡献的点是：我有真实机器人闭环和传感器经验，也做过 Agent/RAG 工程，能把论文里的模型方法落到数据格式、训练配置、动作归一化、inference server 和失败复盘这些工程细节上。
