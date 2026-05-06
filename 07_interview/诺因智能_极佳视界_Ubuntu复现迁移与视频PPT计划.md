# 诺因智能 / 极佳视界 Ubuntu 复现迁移与视频 PPT 计划

生成日期：2026-05-04

目标：把简历里的 VLA、机器人算法、机械臂控制、仿真平台、触觉多模态内容在 Ubuntu 22.04 上跑通，形成“能讲、能演示、能复现、能扩展”的面试材料。最终产物包括：复现代码环境、运行视频、失败案例分析、PPT 讲解稿、面试背诵稿。

## 1. 总体打法

面试准备不要只做“读论文”，要做成一条工程闭环：

1. 本地资料迁移：把 Windows 端已有代码、面试文档、视频素材、触觉仓库搬到 Ubuntu。
2. 最小复现闭环：先跑通 `genkiarm` 里的 PushT / Diffusion Policy / LeRobot 相关脚本，拿到可播放视频。
3. 算法理解闭环：围绕 ACT、Diffusion Policy、OpenVLA/Octo/RT 系列、RAG-Agent-VLA 组织输入输出、训练目标、推理流程、工程难点。
4. 仿真能力闭环：MuJoCo 先做 MJCF、关节、执行器、相机、轨迹录制；Isaac Sim / Isaac Lab 再做机器人导入、相机渲染、domain randomization、视频录制。
5. 项目升级闭环：把“我复现了什么”升级成“我知道公司为什么需要它、我怎么把它接到业务里、失败怎么排查”。
6. 展示闭环：每个模块都产出 30 到 90 秒视频，加一页 PPT，配一段可背诵讲稿。

## 2. 本地资料盘点

### 2.1 面试与讲稿资料

优先复制整个 `秋招` 目录，里面最重要的是：

- `秋招/诺因智能_Agent_VLA学习与项目升级总纲.html`：诺因智能主大纲。
- `秋招/诺因智能_Agent_VLA学习与项目升级_详细背诵面试版.html`：面试可背诵版本。
- `秋招/诺因智能_Agent_VLA论文源码级精读版.html`：论文和源码级理解主材料。
- `秋招/诺因智能_Agent_VLA知识细节手册.html`：名词、技术点、工程细节补充。
- `秋招/诺因智能_算法部署与工程坑点手册.md`：部署与排错讲法。
- `秋招/诺因智能_项目技术深挖手册.md`：项目深挖问答。
- `秋招/简历_韩超越_诺因智能_Agent_VLA定向版.md`：面试自我介绍和项目叙事依据。
- `秋招/SO100_ACT社区复现问题与优化资料.md`：SO100 / ACT 复现坑点。
- `秋招/面试复习_从这里开始.html`、`秋招/面试知识库_互跳总入口.html`：总入口。
- `秋招/极佳视界_VLA准备_项目资料/`：极佳视界 / GigaAI 方向资料，适合准备世界模型、VLA、机器人策略模型。

用途：Ubuntu 端打开 VSCode 后，先把这些文档作为“知识库”，让 Codex/DeepSeek 辅助整理成 PPT 页和逐题讲稿。

### 2.2 VLA / LeRobot / 机械臂复现代码

主线目录：`genkiarm`

本地观察到的关键文件：

- `genkiarm/README.md`：项目定位、安装方式、SO100/ALOHA/LeRobot 相关说明。
- `genkiarm/requirements.txt`、`genkiarm/pyproject.toml`：依赖入口。
- `genkiarm/scripts/train_pusht_sim.py`：PushT 仿真训练入口，适合作为 Diffusion Policy 最小训练闭环。
- `genkiarm/scripts/eval_pusht_sim.py`：PushT 仿真评估入口，适合产出 rollout 视频。
- `genkiarm/scripts/train_aloha_sim.py`：ALOHA/ACT 类任务训练入口。
- `genkiarm/scripts/run_sim_inference.py`：仿真推理入口。
- `genkiarm/scripts/run_demo.py`：演示入口。
- `genkiarm/scripts/policy_bridge.py`：策略桥接层，面试时可讲“算法策略如何接入控制/仿真系统”。
- `genkiarm/.cache/calibration/`：SO100/ALOHA 标定数据，可讲“真实机械臂接入时必须处理零位、关节方向、限位、leader-follower 映射”。
- `genkiarm/outputs/train/pusht_diffusion/eval/videos_step_050000/*.mp4`：已经存在的评估视频，适合立刻做 PPT 素材。

注意：不要复制 `genkiarm/.venv` 和 `genkiarm/lerobot_env` 到 Ubuntu。这是 Windows 环境产物，体积大、不可移植、容易污染 Linux 依赖。

### 2.3 触觉与多模态扩展仓库

主线目录：`tactile_github`

本地观察到的子目录：

- `tactile_github/ViTai-SDK-Release`、`tactile_github/ViTai-SDK-Release-2`：纬钛/触觉传感器 SDK 类材料，可用于理解触觉相机/传感器数据采集、标定、接口。
- `tactile_github/digit-interface`：DIGIT 触觉传感器接口，适合讲 GelSight/DIGIT 类 tactile image 的输入输出。
- `tactile_github/gsrobotics`：GelSight Robotics 方向资料。
- `tactile_github/tacto`：基于渲染的视觉触觉仿真，适合把触觉加入仿真 demo。
- `tactile_github/Taxim`：触觉仿真相关，可和 TACTO 对比。
- `tactile_github/sparsh`：触觉表征学习/预训练方向，适合讲“触觉 encoder 接 VLA policy”。
- `tactile_github/normalflow`：触觉/表面法向/形变相关，适合讲接触几何估计。

极佳视界如果重点偏视觉 VLA / 世界模型，可以把触觉作为“项目扩展亮点”；如果面试官问多模态具身，则触觉是很好的差异化内容。

### 2.4 嵌入式具身智能机械臂课程与项目代码

主线目录：`6、嵌入式具身智能机械臂`

本地观察到的关键内容：

- `具身智能-韩超越-浙江大学-CV-26fall.pdf`：可作为简历/项目背景材料。
- `视频资料/代码/code/README.md`、`README_使用与跑通指南.md`、`PPT讲稿.md`：课程项目说明和演示讲稿。
- `视频资料/代码/code/robot_ai_demo.py`：机器人 AI demo 入口。
- `视频资料/代码/code/01_mcp_deepseek_chat.py`、`deepseek_mcp_integration.py`、`mcp_client.py`、`mcp_server.py`：Agent/MCP/DeepSeek 接入材料。
- `视频资料/代码/code/02_read_all_teacher_angles.py`、`03_gui_read_angles.py`、`04_read_all_student_angle.py`、`05_write_all_student_angle.py`：leader/follower 或示教关节角读取写入逻辑。
- `视频资料/代码/code/audio/`：语音交互、ASR/TTS、DeepSeek 聊天 demo。
- `视频资料/代码/code/websocket_server_example.py`、`ws_bridge.py`：WebSocket 控制桥接材料。
- `视频资料/代码/机械臂运动学.zip`、`urdf_learn.7z`：运动学与 URDF 学习材料。

注意：这个目录里有 `.venv`、日志、缓存、压缩包和多媒体文件。迁移时建议先复制代码与讲稿，再按需复制压缩包和视频。

### 2.5 外部参考代码

目录：`_external_refs/github_interview_repos`

重点：

- `diffusion_policy/`：Diffusion Policy 原始代码结构，包含 dataset、policy、model、workspace、real_world、config 等模块。
- `giga-world-policy/`：和极佳视界/GigaAI 相关度更高，可用于准备“世界模型/VLA/机器人策略模型”问答。

这个目录适合“读源码级输入输出”和准备面试问答，不建议一开始就全部训练，先拿它对照 `genkiarm/scripts` 理解工程结构。

## 3. Ubuntu 端应该复制什么

建议在 Ubuntu 创建统一目录：

```bash
mkdir -p ~/projects/VLA_robot_arm
cd ~/projects/VLA_robot_arm
```

推荐复制：

- `genkiarm/`：主复现仓库，必须复制。
- `秋招/`：面试稿、论文精讲、PPT 文案，必须复制。
- `tactile_github/`：触觉多模态扩展，建议复制。
- `_external_refs/github_interview_repos/diffusion_policy/`：Diffusion Policy 源码级对照，建议复制。
- `_external_refs/github_interview_repos/giga-world-policy/`：极佳视界方向，建议复制。
- `6、嵌入式具身智能机械臂/视频资料/代码/code/`：课程项目代码，建议复制。
- `genkiarm/outputs/train/pusht_diffusion/eval/videos_step_050000/`：已有视频素材，建议复制。

不要复制：

- `.venv/`
- `genkiarm/.venv/`
- `genkiarm/lerobot_env/`
- `6、嵌入式具身智能机械臂/.venv/`
- 任意 `__pycache__/`
- 任意 `.git/`，除非你明确要保留某个独立仓库的 git 历史。
- 大量日志：`*_stdout.log`、`*_stderr.log`、`env_smoke_*.log`、`streamlit_*.log`、`vite_*.log`。
- 含密钥文件：例如 `key.txt`、`.env`、API key 配置文件。

## 4. Windows 到 Ubuntu 的迁移命令

### 4.1 如果 Ubuntu 是 WSL

在 Ubuntu/WSL 里执行：

```bash
mkdir -p ~/projects/VLA_robot_arm
rsync -av --progress \
  --exclude '.git' \
  --exclude '.venv' \
  --exclude 'lerobot_env' \
  --exclude '__pycache__' \
  --exclude '*.log' \
  --exclude 'key.txt' \
  /mnt/e/hcy/claudecodeproject/VLA_robot_arm/genkiarm \
  /mnt/e/hcy/claudecodeproject/VLA_robot_arm/秋招 \
  /mnt/e/hcy/claudecodeproject/VLA_robot_arm/tactile_github \
  /mnt/e/hcy/claudecodeproject/VLA_robot_arm/_external_refs/github_interview_repos/diffusion_policy \
  /mnt/e/hcy/claudecodeproject/VLA_robot_arm/_external_refs/github_interview_repos/giga-world-policy \
  ~/projects/VLA_robot_arm/
```

### 4.2 如果 Ubuntu 是另一台机器

在 Windows PowerShell 里用 `scp`，把 `ubuntu_user` 和 `ubuntu_ip` 改成自己的：

```powershell
scp -r `
  genkiarm `
  秋招 `
  tactile_github `
  _external_refs/github_interview_repos/diffusion_policy `
  _external_refs/github_interview_repos/giga-world-policy `
  ubuntu_user@ubuntu_ip:~/projects/VLA_robot_arm/
```

如果目录太大，先用移动硬盘或压缩包更稳。注意不要把 `.venv`、`lerobot_env`、密钥文件一起带过去。

## 5. Ubuntu 22.04 基础环境

先装系统依赖：

```bash
sudo apt update
sudo apt install -y \
  git git-lfs build-essential cmake ninja-build pkg-config \
  ffmpeg htop tmux unzip zip curl wget \
  python3-dev python3-venv python3-pip \
  libgl1 libglib2.0-0 libegl1 mesa-utils
git lfs install
```

GPU 检查：

```bash
nvidia-smi
python3 --version
```

建议建两个环境：

- `vla-repro`：Python 3.10，用于 LeRobot、ACT、Diffusion Policy、MuJoCo、OpenVLA/Octo 阅读和轻量推理。
- `isaaclab`：Python 3.12，用于 Isaac Sim 6.x / Isaac Lab。不要和 LeRobot 环境混在一起。

Conda 示例：

```bash
conda create -n vla-repro python=3.10 -y
conda activate vla-repro
python -m pip install --upgrade pip setuptools wheel
```

## 6. 第一阶段：先跑通 genkiarm 最小闭环

目标：在 1 天内拿到“代码能跑、视频能出、讲稿能讲”的第一版。

进入目录：

```bash
cd ~/projects/VLA_robot_arm/genkiarm
conda activate vla-repro
pip install -e .
pip install -r requirements.txt
```

优先做三个动作：

1. 阅读 `README.md` 和 `scripts/policy_bridge.py`，搞清楚策略输入输出和工程入口。
2. 运行 PushT 评估脚本，优先复用已有 checkpoint 或脚本默认配置。
3. 把 `outputs/train/pusht_diffusion/eval/videos_step_050000/*.mp4` 剪成 PPT 素材。

面试讲法：

> 我先没有直接追求大模型全量训练，而是把复现拆成数据、策略、仿真、评估四个闭环。第一步选择 PushT/Diffusion Policy，是因为它的输入输出清晰：输入是低维状态或图像观测加历史窗口，输出是一段未来动作序列；训练目标是把专家动作轨迹当作条件去学习去噪过程；推理时通过多步去噪生成 action chunk，再滚动执行。这个任务适合验证我对模仿学习策略、时序动作建模、仿真评估和视频记录的工程理解。

## 7. 第二阶段：ACT / ALOHA / SO100 复现

目标：把简历中的机械臂模仿学习说清楚。

ACT 的核心输入输出：

- 输入：多相机图像、机器人 proprioception，例如关节角、末端位姿、夹爪状态。
- 输出：未来一段动作 chunk，例如未来 10 到 100 步的关节目标或末端控制量。
- 模型：视觉编码器提取图像特征，Transformer 编码当前观测和历史信息，CVAE 或 latent token 建模多模态示教分布，decoder 输出 action chunk。
- 训练：行为克隆损失为主，常见是 L1/L2 action loss，加 KL 正则约束 latent 分布。
- 推理：每隔若干步预测一段动作，可用 temporal aggregation 平滑多次预测。

优点：

- action chunk 减少逐步预测误差累积。
- 对双臂 ALOHA 这类长程操作很实用。
- 模型结构比端到端 VLA 更容易复现和调试。

缺点：

- 对数据质量敏感，示教轨迹抖动会直接学进去。
- 对相机标定、时间同步、关节零位、夹爪状态一致性很敏感。
- 泛化能力主要来自数据覆盖，不是来自语言或世界知识。

工程难点：

- 多相机帧和关节状态时间戳对齐。
- leader/follower 关节方向、零位、限位映射。
- action chunk 长度过长会迟钝，过短会抖。
- 实机部署要做安全限幅、急停、碰撞保护。

面试背诵稿：

> ACT 我会把它理解成“面向机器人操作的时序行为克隆”。普通 BC 每一帧只预测下一步动作，长任务里误差容易滚雪球；ACT 一次预测未来一段动作，相当于让策略在局部时间窗口内形成连续计划。输入端通常是多视角图像和机器人本体状态，输出端是未来若干步关节或末端动作。训练时用专家轨迹监督 action chunk，并用 latent 变量吸收人类示教中的多种可行操作方式。部署时关键不是只看 loss，而是看动作是否平滑、是否延迟、是否能在扰动后回到任务轨迹。

## 8. 第三阶段：Diffusion Policy 复现

目标：把“扩散模型为什么适合机器人动作”讲明白。

Diffusion Policy 输入输出：

- 输入：当前和历史观测，包括图像、低维状态、语言条件可选。
- 输出：未来动作序列，不是单步动作。
- 训练：给专家动作序列加噪，模型学习预测噪声或去噪后的动作。
- 推理：从高斯噪声开始，条件在当前观测上迭代去噪，得到动作 chunk。

优点：

- 能表达多峰动作分布。同一个场景里，绕左边抓和绕右边抓都可能对，扩散模型比单峰回归更自然。
- 动作序列整体生成，轨迹连续性好。
- 和图像条件结合自然，适合视觉操作。

缺点：

- 推理比普通 BC 慢，去噪步数影响延迟。
- 训练和部署超参多，例如 horizon、n_obs_steps、n_action_steps、noise scheduler。
- 实机控制要处理生成动作与控制频率不一致的问题。

源码级阅读路径：

- `diffusion_policy/policy/`：策略接口，关注 `predict_action` 输入输出。
- `diffusion_policy/model/diffusion/conditional_unet1d.py`：动作序列去噪网络。
- `diffusion_policy/model/vision/`：图像 encoder。
- `diffusion_policy/dataset/`：轨迹数据如何切片成 obs/action horizon。
- `diffusion_policy/workspace/`：训练循环、EMA、checkpoint、评估逻辑。
- `diffusion_policy/config/task/`：任务的 horizon、shape、dataset 路径、环境配置。

面试背诵稿：

> Diffusion Policy 的关键不是“把扩散模型搬到机器人上”，而是把机器人控制看成条件动作序列生成。模型输入当前观测，输出未来一段动作；训练时对专家动作序列加噪，让网络学习在观测条件下逐步去噪。这样比直接回归动作更适合处理多解任务，因为机器人操作经常存在多条可行轨迹。工程上我最关注三件事：第一是数据切片，obs horizon 和 action horizon 必须和控制频率匹配；第二是推理延迟，去噪步数要和实时控制折中；第三是部署安全，生成动作必须经过限幅、平滑和异常检测。

## 9. 第四阶段：MuJoCo 入门到可展示

最新官方建议：MuJoCo Python 绑定通过 PyPI 安装，`pip install mujoco` 即可，Python 包自带 MuJoCo library。

安装：

```bash
conda activate vla-repro
pip install mujoco dm_control gymnasium imageio imageio-ffmpeg
python -m mujoco.viewer
```

要掌握的概念：

- MJCF：MuJoCo 的 XML 模型格式，描述 body、joint、geom、site、actuator、sensor。
- `MjModel`：静态模型结构，例如关节数量、body 拓扑、质量、几何体。
- `MjData`：仿真运行时状态，例如 `qpos`、`qvel`、`ctrl`、接触力。
- `mj_step`：推进一步物理仿真。
- actuator：把控制输入映射到关节力矩、位置伺服或速度伺服。
- contact：接触检测与约束求解，是抓取、推拉、碰撞稳定性的关键。

第一版 demo：

1. 写一个两连杆或夹爪 MJCF。
2. 设置 position actuator。
3. 用 Python 控制关节目标。
4. 用 renderer 录制视频。
5. PPT 讲“模型、状态、控制、渲染、评估”五件事。

面试背诵稿：

> 我会把 MuJoCo 当成轻量、可控、适合算法验证的物理引擎。它的核心抽象很清楚：MJCF 描述机器人和场景，`MjModel` 存静态结构，`MjData` 存动态状态，控制器往 `data.ctrl` 写入动作，`mj_step` 推进物理。对 VLA/模仿学习来说，MuJoCo 最适合做快速验证：比如动作空间定义是否合理、轨迹是否平滑、接触是否稳定、控制频率是否匹配。它不一定是最强视觉渲染平台，但非常适合我先把算法闭环跑通。

## 10. 第五阶段：Isaac Sim / Isaac Lab 入门到可展示

截至 2026-05-04，Isaac Lab 官方文档给出的基础要求包括 Ubuntu 22.04、RAM 32GB+、GPU VRAM 16GB+；Isaac Sim 6.x 对应 Python 3.12。建议单独建 `isaaclab` 环境，不要和 `vla-repro` 混用。

建议路线：

1. 先装 NVIDIA 驱动并确认 `nvidia-smi`。
2. 按官方 Quick Install 或 Isaac Sim Pip Package 路线装 Isaac Sim。
3. 再装 Isaac Lab。
4. 跑官方 cartpole、Franka、manipulation 示例。
5. 做一个“机械臂加相机加物块”的演示视频。

Isaac 适合讲的点：

- USD 场景和资产管理。
- 高质量渲染和相机传感器。
- 大规模并行仿真和强化学习。
- domain randomization：随机光照、材质、相机、物体位置，提高 sim2real 泛化。
- ROS 2 / 真实机器人接口扩展。

MuJoCo vs Isaac 面试讲法：

> MuJoCo 我会优先用来做算法和控制闭环，因为它轻量、API 清晰、调试快；Isaac Sim / Isaac Lab 我会用来做更接近真实视觉和大规模数据生成的场景，因为它的 USD 资产、RTX 渲染、传感器和 domain randomization 更强。我的规划是先用 MuJoCo 快速验证策略和控制，再用 Isaac 做视觉数据、复杂场景和展示视频。

## 11. 第六阶段：OpenVLA / Octo / RT 系列扩展

这里不建议一开始全量训练大模型，而是做三件事：

1. 跑通开源推理或最小 LoRA fine-tune。
2. 读懂模型输入输出和 action tokenization。
3. 把它和 ACT / Diffusion Policy 对比成面试稿。

VLA 模型通用输入输出：

- 输入：图像、语言指令、机器人状态可选。
- 输出：离散动作 token、连续动作向量，或通过 action head 解码后的末端/关节控制。
- 训练数据：大规模机器人轨迹，通常包括图像、语言、动作、任务元信息。
- 训练目标：语言/动作 token 预测，或动作回归，或多任务 imitation loss。
- 推理：给定当前图像和指令，模型输出动作，再由控制器执行。

和 ACT / Diffusion Policy 的区别：

- ACT 更像专用机器人行为克隆模型，适合固定平台和固定任务复现。
- Diffusion Policy 更擅长连续动作序列生成和多峰轨迹。
- OpenVLA/RT/Octo 更重视语言泛化和跨任务迁移，但训练成本、部署延迟、数据需求更高。

面试背诵稿：

> 我理解 VLA 的价值在于把视觉感知、语言任务理解和动作生成放进统一模型里。传统模仿学习模型通常只解决某个固定任务，而 VLA 希望用大规模机器人数据学到跨任务、跨场景的操作先验。工程落地时我会非常关注动作表示：如果输出是离散 token，就要处理 token 到连续控制的映射误差；如果直接输出连续动作，就要处理不同机器人 embodiment 的归一化和限幅。我的复现路线是先用 ACT 和 Diffusion Policy 建立机器人策略基本功，再用 OpenVLA/Octo 做语言条件策略扩展。

## 12. 视频与 PPT 产出清单

建议做 8 页 PPT，每页配 30 到 90 秒素材：

1. 个人项目总览：VLA + 机械臂 + 仿真 + 触觉扩展。
2. 本地复现环境：Ubuntu、GPU、conda env、代码结构截图。
3. PushT / Diffusion Policy：训练和评估视频，讲输入输出和去噪动作生成。
4. ACT / SO100 / ALOHA：讲 action chunk、多相机、本体状态、示教数据。
5. MuJoCo：展示 MJCF、关节控制、仿真录屏。
6. Isaac Sim / Isaac Lab：展示机械臂、相机、随机化场景。
7. 触觉多模态扩展：DIGIT/GelSight/TACTO/Taxim/Sparsh，讲 tactile image 到 policy。
8. 面向诺因和极佳视界的项目升级：Agent 记忆、VLA、世界模型、数据闭环、部署坑点。

每页固定讲法：

- 我做了什么。
- 输入是什么。
- 输出是什么。
- 模型/系统中间怎么处理。
- 工程难点是什么。
- 失败案例和排查方法是什么。
- 和公司业务有什么关系。

## 13. GitHub 方案

当前 `e:\hcy\claudecodeproject\VLA_robot_arm` 不是 git 仓库，因此不能直接 `git push`。

建议新建一个干净仓库，只放可公开、可复现、无密钥、无大环境的材料：

```bash
mkdir VLA_robot_arm_repro_pack
cd VLA_robot_arm_repro_pack
git init
```

仓库建议结构：

```text
VLA_robot_arm_repro_pack/
  README.md
  docs/
    interview_plan.md
    ppt_script.md
    paper_notes.md
  scripts/
    env_check.sh
    run_pusht_eval.sh
    record_mujoco_demo.sh
  assets/
    videos/
      eval_episode_0.mp4
  third_party_notes/
    diffusion_policy_reading.md
    giga_world_policy_reading.md
```

必须加 `.gitignore`：

```gitignore
.env
*.key
key.txt
.venv/
lerobot_env/
__pycache__/
*.log
outputs/
checkpoints/
wandb/
*.pt
*.pth
*.ckpt
```

如果要我继续执行 GitHub 推送，需要你给一个目标远程仓库 URL，或者让我初始化一个新仓库并配置 remote。

## 14. DeepSeek V4 API 作为 Ubuntu VSCode / Codex 的辅助模型

截至 2026-05-04，DeepSeek 官方 API 是 OpenAI/Anthropic 兼容格式：

- OpenAI 兼容 `base_url`：`https://api.deepseek.com`
- Anthropic 兼容 `base_url`：`https://api.deepseek.com/anthropic`
- 新模型名：`deepseek-v4-pro`、`deepseek-v4-flash`
- 旧模型名：`deepseek-chat`、`deepseek-reasoner`，官方说明将于 2026-07-24 停用。

Ubuntu 端建议：

```bash
export DEEPSEEK_API_KEY="你的 key"
export OPENAI_API_KEY="$DEEPSEEK_API_KEY"
export OPENAI_BASE_URL="https://api.deepseek.com"
```

Python OpenAI-compatible smoke test：

```python
from openai import OpenAI

client = OpenAI(
    api_key="你的 key",
    base_url="https://api.deepseek.com",
)

resp = client.chat.completions.create(
    model="deepseek-v4-flash",
    messages=[
        {"role": "system", "content": "You are a robotics reproduction assistant."},
        {"role": "user", "content": "用三句话解释 ACT 和 Diffusion Policy 的区别。"},
    ],
)
print(resp.choices[0].message.content)
```

使用建议：

- Codex 主力负责代码、复现、调试、文件组织。
- DeepSeek V4-Flash 负责快速问答、论文段落初稿、PPT 讲稿初稿。
- DeepSeek V4-Pro 负责长文档总结、面试追问模拟、复杂技术对比。
- 不要把 API key 写进仓库；放 `.env` 或 shell 环境变量。

## 15. 4 周执行计划

### Week 1：迁移与最小复现

- Ubuntu 搭好 `vla-repro`。
- 复制 `genkiarm`、`秋招`、`tactile_github`、`diffusion_policy`。
- 跑通 PushT/Diffusion Policy eval。
- 整理第一版视频素材。
- 写 3 页 PPT：项目总览、复现环境、PushT 结果。

验收标准：

- 能在 Ubuntu VSCode 打开代码。
- 能运行至少一个评估脚本。
- 能播放一个策略 rollout 视频。
- 能用 2 分钟讲清楚 Diffusion Policy 输入输出。

### Week 2：ACT / SO100 / ALOHA

- 阅读 `genkiarm/scripts/train_aloha_sim.py` 和 SO100 复现资料。
- 梳理 leader/follower、关节标定、action chunk。
- 做 ACT 与 Diffusion Policy 对比页。
- 准备“如果实机复现失败怎么排查”的问答。

验收标准：

- 能讲清楚 ACT 的训练和推理。
- 能解释 action chunk、temporal aggregation、CVAE latent。
- 能说明实机部署的安全限幅、标定、同步问题。

### Week 3：MuJoCo

- 安装 `mujoco`、`dm_control`。
- 写/运行一个简单 MJCF demo。
- 录制一段关节控制视频。
- 对比 MuJoCo 和 Isaac 的适用场景。

验收标准：

- 能解释 `MjModel`、`MjData`、`qpos`、`qvel`、`ctrl`。
- 能把一个控制动作写进仿真并录屏。
- 能讲清楚接触仿真和 actuator 设置的坑。

### Week 4：Isaac + 触觉扩展 + PPT 总成

- 安装 Isaac Sim / Isaac Lab。
- 跑一个官方 manipulation 示例。
- 做一页触觉扩展：TACTO/Taxim/Sparsh/DIGIT。
- 汇总 8 页 PPT 和 8 段背诵稿。

验收标准：

- 有 Isaac 录屏或官方示例运行截图。
- 能讲 Isaac 的 USD、相机、domain randomization。
- 能把触觉 encoder 接 VLA policy 的思路讲清楚。

## 16. 面向两家公司的叙事重点

### 诺因智能

重点讲：

- Agent + VLA + 机器人执行闭环。
- 记忆系统如何帮助长程任务。
- RAG/Agent 如何和机器人技能库连接。
- ACT/Diffusion Policy 是底层技能策略，VLA 是任务理解与跨任务泛化。
- 工程落地关注数据闭环、部署延迟、安全约束、失败恢复。

一句话定位：

> 我不是只会调大模型 API，而是想把大模型的任务理解、VLA 的动作生成、传统机器人控制和仿真评估接成完整闭环。

### 极佳视界

重点讲：

- 视觉世界模型、VLA、多模态策略。
- 图像/视频理解到动作生成。
- 仿真数据、真实数据、策略训练之间的数据闭环。
- Diffusion Policy / ACT / OpenVLA 的输入输出和工程取舍。
- MuJoCo/Isaac 用于验证和生成视频数据。

一句话定位：

> 我会从可复现的小策略开始，把视觉、语言、动作、仿真和评估逐步接起来，目标是形成能训练、能部署、能解释失败原因的具身智能工程能力。

## 17. 明天开始的 10 个具体动作

1. Ubuntu 建 `~/projects/VLA_robot_arm`。
2. 复制 `genkiarm` 和 `秋招`。
3. 排除 `.venv`、`lerobot_env`、`__pycache__`、日志和 key。
4. 建 `conda create -n vla-repro python=3.10`。
5. 在 `genkiarm` 下 `pip install -e .`。
6. 先打开已有 `outputs/train/pusht_diffusion/eval/videos_step_050000/*.mp4`。
7. 运行或调通 `scripts/eval_pusht_sim.py`。
8. 写第一页 PPT：我的复现闭环。
9. 写第二页 PPT：ACT vs Diffusion Policy。
10. 配置 DeepSeek V4-Flash 做论文和讲稿辅助，但 key 不入库。

## 18. 资料来源

- MuJoCo 官方 Python 文档：`https://mujoco.readthedocs.io/en/3.3.5/python.html`
- Isaac Sim 官方安装文档：`https://docs.isaacsim.omniverse.nvidia.com/latest/installation/index.html`
- Isaac Lab 官方安装文档：`https://isaac-sim.github.io/IsaacLab/develop/source/setup/installation/index.html`
- DeepSeek API 官方文档：`https://api-docs.deepseek.com/`
