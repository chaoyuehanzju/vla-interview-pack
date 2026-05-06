# 韩超越 | 具身智能方向 | 秋招简历（优化版）

---

## 基本信息

**韩超越** | 男 | 中共党员 | 1999年9月
电话：176-6375-0642 | 邮箱：22313003@zju.edu.cn
GitHub：[BeyondHan](https://github.com/BeyondHan) | 主页：[BeyondHan.github.io](https://beyondhan.github.io)

---

## 教育背景

**浙江大学（985/C9）** | 农业机械化工程 硕士 | 2023.09 - 2026.06
- GPA: 3.86/4.0 | 导师：平建峰（杰青）
- 方向：具身智能、机器人多模态感知与自主控制

**西北农林科技大学（985）** | 电子信息工程 学士 | 2019.09 - 2023.06
- GPA: 3.83/4.0 | 专业排名：**1/61** | 加权成绩：91.03/100
- 英语：IELTS 7.0 | CET-6: 593

---

## 研究方向

具身智能、机器人多模态感知与自主控制。具备从**软体执行器设计->触觉传感->视觉定位->机械臂控制->深度学习感知->LLM Agent 智能交互**的全栈项目经验，能够围绕真实任务构建完整的感知-决策-执行闭环系统，兼具算法研究与工程落地能力。

---

## 技能

- **编程语言：** Python、C/C++、MATLAB
- **深度学习：** PyTorch、PaddlePaddle、YOLO、CNN-BiLSTM-Attention
- **机器人开发：** ROS1、URDF、OpenCV、LeRobot、运动学求解、手眼标定、PID控制
- **AI 工具链：** LangChain、Ollama、Whisper、ChromaDB、RAG、MCP
- **嵌入式：** ESP32、STM32、LabVIEW、Proteus、SOP8 MCU
- **建模仿真：** SolidWorks、COMSOL、ABAQUS
- **其他：** Linux、Git、Docker、LaTeX、3D打印（FDM/DIW/SLA）

---

## 科研经历

### 1. 视觉-触觉融合的水果原位感知与自动分拣机器人系统
**硕士核心课题 | 国家自然科学基金项目 | 2023.09 - 至今**

设计并实现了集成自研气动软体末端执行器、磁触觉传感器阵列、深度学习感知与机械臂控制的**感知-决策-执行闭环机器人系统**。

- **软体执行器设计：** 基于 FDM+DIW 增材制造工艺，完成全 3D 打印气动软体抓手的参数化设计与制造，实现柔顺抓取与力控；
- **磁触觉传感器开发：** 设计 1x4 霍尔阵列磁触觉传感器，RF 力预测 R²=0.957、k-NN 接触位置识别准确率 99.77%；
- **深度学习感知：** 构建多通道触觉时序数据集，设计 CNN-BiLSTM-Attention 模型，水果分类准确率 99.26%，猕猴桃成熟度分级准确率 96.88%；
- **视觉定位与手眼标定：** 基于 RGB-D（D435i）+ YOLOv8 实现目标检测与三维抓取位姿生成，完成 Eye-to-Hand 手眼标定；
- **系统集成：** 搭建 UR5 + PLC + ESP32 + 上位机（Ubuntu/Python）自动化分拣平台，88 次连续测试整机成功率 **97.77%**，单周期 18.6s。

---

### 2. 具身智能机械臂全栈控制系统：自然语言驱动的感知-交互-执行系统
**独立开源项目 | GitHub: BeyondHan/Embodied-AI-Robot-Arm | 2024 - 2025**

独立设计并实现了自然语言驱动的具身智能机械臂全栈控制系统，覆盖 URDF 建模、运动学求解、遥操作、PID 控制、视觉感知、语音交互与 LLM 智能控制。

- **LLM 意图解析：** 基于 Ollama（Qwen2.5:3b）本地部署，设计 RSTC 提示词结构与三级意图回退机制（ACTION标签 -> 关节角指令 -> 90+中文关键词匹配）；
- **语音闭环交互：** 集成 Whisper ASR -> LLM 推理 -> Edge-TTS 语音合成，实现语音指令-理解-反馈全链路；
- **3D 可视化与控制：** 基于 Three.js + URDF Loader 构建 6-DOF 机械臂实时渲染引擎，WebSocket 动态同步关节状态；
- **工程架构：** Streamlit + WebSocket Bridge + Three.js 三端分离，支持一键启动部署。

---

### 3. 基于 RAG + ReAct Agent 的智能客服系统
**AI Agent 实践项目 | GitHub: BeyondHan/SmartSweep-RAG-Agent | 2024 - 2025**

构建五层架构智能代理系统，实现 RAG 增强问答、工具调度、动态提示词切换与多轮对话管理。

- **Agent 架构：** 展示层 -> 决策层 -> 中间件层 -> 工具层 -> RAG 数据层，注册 7 个 Function Calling 工具；
- **动态提示词中间件：** 设计 3 层中间件，Agent 可实时热切换 System Prompt，无需重建实例；
- **RAG 管线：** 文档加载 -> 分块 -> ChromaDB 向量存储 -> Top-3 检索 -> LLM 摘要；
- **工程设计：** Factory 模式 Ollama/DashScope 一行切换，涵盖 7 种设计模式。

---

### 4. 基于超低空 UAV 的育种麦田在体、实时产量评估
**国家级大学生创新创业项目 | 第二负责人 | 2020 - 2022**

- 基于 PaddlePaddle 改进 PP-YOLO V2 轻量化检测算法，自建 2000+ 张数据集，mAP 达 **94%**；
- 参与 Pixhawk4 飞控集成与 GPS 辅助航线规划，完成低空多角度图像自动采集；
- 将单块试验田产量评估时间由人工 2 小时缩短至 **3 分钟**，效率提升 40 倍。

---

### 5. 基于 SLAM 技术的智能导航喷药机器人
**省级大学生创新创业项目 | 第二负责人 | 2021 - 2022**

- 完成 Jetson Nano + 激光雷达 + STM32 底盘 + IMU 多传感器硬件集成与底层通信开发；
- 基于 SLAM（Cartographer）实现实时建图、定位与自主路径规划；
- 集成精准喷洒控制模块，完成实机农田环境验证。

---

## 项目实习

### 山主机器人 | 智能农业机器人研发 | 2024.06 - 至今
- 参与杂交水稻制种场景 AI 除杂机器人系统研发，集成双目深度相机与轻量级 ML 模型；
- 实现作物/杂草实时区分（<100ms 延迟），识别准确率 >95%，效率提升超 20 倍；
- 项目获 **CCTV 采访报道**。

---

## 科研成果

**论文：** 5/6 篇（发表/投递）| **专利：** 7/9 项 | **软件著作权：** 3/3 项

### 代表性论文
- **[Q1]** **Han, C.**, et al. (2025). A 3D-Printing Soft Pneumatic Gripper Integrated with Magnetic Tactile Sensor. *Comput. Electron. Agric.* (under review)
- **[Q1]** Ye, Y., **Han, C.**, et al. (2024). Variable-Curvature Soft Gripper for Orientating Broccoli. *Comput. Electron. Agric.* (Online)
- **[Q2]** **Han, C.**, et al. (2023). THz Spectroscopy for Herbal Plants Detection: A Review. *Crit. Rev. Anal. Chem.* (Online)
- **[EI]** **Han, C.**, et al. (2025). Data-Driven Bending Deformation Capture of Soft Actuators. *Discov. Robot.* (Online)
- **[ASABE Oral]** **Han, C.**, Ye, Y. (2025). Damage-less Robotic Kiwifruit Maturity Recognition. *ASABE 2025*.

### 专利（已授权）
- 一种无药自主返航无人机 (CN202121798491.0)
- 一种便携式建筑3D打印机器人 (CN202121080426.4)
- 一种无人机太阳能充电装置 (CN202120473609.6)

---

## 竞赛获奖

| 竞赛 | 奖项 | 时间 |
|------|------|------|
| 中国机器人大赛舞蹈机器人专项赛 | 国家级二等奖 | 2021.07 |
| 机械创新设计大赛 | 国家级二等奖（队长） | 2022.06 |
| 中国机器人大赛 | 国家级三等奖 | 2022.03 |
| 全国大学生数学竞赛 | 陕西省一等奖 | 2021.11 |
| 全国大学生英语竞赛 | 国家级二等奖 | 2020.11 |

---

## 荣誉奖项

- 2026年 浙江大学优秀毕业生（公示）
- 2024年 浙江大学优秀研究生 / 优秀研究生干部
- 2023年 **国家奖学金** | 陕西省优秀毕业生
- 2021年 **校长奖学金**（1%）| 社会实践标兵（2%）
- 2019-2023年 一等专业奖学金（连续4年）

---

## 其他经历

- **浙江大学管理学院 BEST MBA 项目成员** | 2024.09 - 2025.09 | 跨学科创新创业实践，商业计划书路演排名前 10%
- **浙江大学朋辈心理辅导员** | 2023.09 - 至今 | 策划 5+ 场团体辅导，获"朋辈心理之星"称号
- **浙江大学实验室助教** | 2024.03 - 2024.05 | 指导 80+ 名本科生实验操作
