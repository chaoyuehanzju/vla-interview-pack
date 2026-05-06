# UR5e Figure-8 追踪 — 面试级视频生成器 知识点文档

> **用途**: 视频项目面试中的技术问答素材  
> **目标读者**: 具身智能 / 机器人算法 Research Scientist / MLE  
> **日期**: 2026-05-04  

---

## 1. 项目定位 (1 分钟电梯演讲)

> "This is a high-fidelity off-screen rendering pipeline that generates a 60FPS MP4 video of a UR5e robot tracking a figure-8 Lissajous trajectory using damped Jacobian pseudo-inverse IK — all rendered headlessly under MuJoCo 3.8.0 with the official Google DeepMind UR5e digital twin."

**两点核心工程亮点**:
- 零 GUI / 纯离屏渲染 → 适合 CI/CD 自动化生成 Demo 视频
- 使用官方 `mujoco_menagerie` 高保真模型（Mesh + 真实惯量），非手搓 URDF

---

## 2. 架构总览

```
┌──────────────────────────────────────────────────────┐
│                  build_scene_xml()                    │
│  读入 ur5e.xml → 去壳 → 嵌入桌面/红球/摄像机/光照      │
└────────────────┬─────────────────────────────────────┘
                 │
                 ▼
┌──────────────────────────────────────────────────────┐
│              MuJoCo Physics Engine                    │
│  ┌─────────────┐  ┌───────────────┐  ┌────────────┐ │
│  │ mjModel     │  │  mjData       │  │ mjvScene   │ │
│  │ (kinematics)│  │  (state/qpos) │  │ (viz)      │ │
│  └─────────────┘  └───────┬───────┘  └─────┬──────┘ │
│                           │                 │         │
│                    ┌──────▼──────┐   ┌──────▼──────┐ │
│                    │ Figure8IK   │   │ mjr_render  │ │
│                    │ Controller  │   │ (GPU FBO)   │ │
│                    └─────────────┘   └──────┬──────┘ │
└──────────────────────────────────────────────┼──────┘
                                               │
                                               ▼
┌──────────────────────────────────────────────────────┐
│  像素回读 (mjr_readPixels) → RGB → BGR → OpenCV      │
│  VideoWriter (mp4v codec) → ur5e_figure8_tracking.mp4 │
└──────────────────────────────────────────────────────┘
```

---

## 3. 核心技术点详解

### 3.1 Damped Jacobian Pseudo-inverse IK

**公式推导**:

```
末端速度:    v = Kp · (p_target - p_current)          (1)
关节速度:    dq = J⁺ · v                               (2)
阻尼伪逆:    J⁺ = Jᵀ (J Jᵀ + λ² I)⁻¹                 (3)
```

**关键参数**:
| 参数 | 默认值 | 作用 |
|------|--------|------|
| `IK_KP` | 8.0 | 追踪刚度，~5 慢速平滑，~15 快速但可能超调 |
| `IK_DAMPING` | 0.05 | Levenberg-Marquardt 阻尼，避免奇异点爆炸 |
| `IK_MAX_JOINT_VEL` | 3.0 rad/s | 关节速度硬限幅，防止飞车 |

**面试追问**:
> **Q: 为什么用阻尼伪逆而不是直接伪逆？**
>
> 在接近奇异位型（如 elbow 伸直）时，J Jᵀ 的特征值接近 0，直接求逆会产生巨大的关节速度指令，导致机械臂"飞车"。λ 阻尼项等价于在解空间中加了一个"关节速度尽量小"的正则化先验。

---

### 3.2 8 字形 Lissajous 轨迹生成

```
x(t) = Aₓ · sin(ωt)
y(t) = Aᵧ · sin(2ωt)
ω   = 2π · f
```

- `FIG8_FREQ = 0.6 Hz` → 周期 ~1.67s，视频 8 秒内跑 ~4.8 圈
- y 轴乘以 0.7 压缩，避免椭圆化，呈现标准 8 字形

**面试追问**:
> **Q: 为什么用 Lissajous 而不是参数化的 Bezier 曲线？**
>
> Lissajous 是 C∞ 光滑的，速度和加速度均连续，IK 控制器不需要处理曲率突变。Bezier 曲线在各段连接处最多 C² 连续，高阶导数不连续会影响基于 Jacobian 的速度控制（引入 jerk）。

---

### 3.3 离屏渲染 Pipeline (Headless Rendering)

**MuJoCo 渲染栈**:

```
mjv_updateScene()           ← 更新场景图 (body/light/camera)
    │
    ▼
mjr_render(viewport, scene, context)
    │                  └── MjRContext: OpenGL FBO 上下文
    │                     (EGL/Pbuffer 创建无窗口 GPU 上下文)
    ▼
mjr_readPixels(rgb, ...)    ← GPU → CPU 像素回读
    │
    ▼
OpenCV VideoWriter          ← BGR 编码 → .mp4 容器
```

**关键踩坑记录**:
- MuJoCo 3.8 中 `scene.camera` 不可直接赋值，必须通过 `mjvCamera.fixedcamid` 绑定
- `mocap_pos` 使用的是 mocap 内部索引 (`body_mocapid`)，而非全局 body ID
- `<include>` 不允许被含文件携带 `<compiler>/<option>`，改用行级过滤嵌入

---

### 3.4 配置文件化设计模式

所有参数集中在文件顶部的 `[USER CONFIGURATION / 调参区]`：

```python
VIDEO_FPS = 60          # 帧率
FIGURE8_AMPLITUDE = 0.15  # 轨迹大小
IK_KP = 8.0             # 追踪刚度
```

**面试追问**:
> **Q: 为什么不做 CLI argparse？**
>
> 这是一个 Demo 生成器而非生产工具。集中式配置 + 中文注释更适合非技术同事（如 PM、市场）直接改参数生成不同风格的视频，降低沟通成本。

---

## 4. 排障日志 (踩坑记录)

| 问题 | 根因 | 解决方案 |
|------|------|----------|
| XML `<include>` 解析失败 | ur5e.xml 内含 `<compiler>`/`<option>`，MuJoCo 3.x 不允许 | 行级读入 ur5e.xml，过滤掉壳层行 |
| `<weld>` 缺少 body1/body2 | 多余 equality 块未清理 | 删除冗余 `<equality>` 块 |
| `scene.camera` 不可赋值 | MuJoCo 3.8 API 变化，`MjvScene.camera` 变为只读 | 使用 `mjvCamera.fixedcamid` 绑定固定摄像机 |
| `mocap_pos` 索引越界 | `mj_name2id` 返回全局 body ID，而 `mocap_pos` 使用内部索引 | 通过 `model.body_mocapid[id]` 转换 |
| 视频输出无画面 | GL Context 未正确初始化 EGL | 使用 `GLContext(width, height)` + `make_current()` |

---

## 5. 面试常见追问清单

### Q1: 如果末端位置误差很大怎么办？
**A**: 排查三个方向：
1. IK 增益 `Kp` 是否过小 (< 3)
2. 关节是否触限（`jnt_range` 限制导致 dq 被 clip）
3. 奇异位型附近雅可比退化（奇异值检查）

### Q2: 为什么不使用 MuJoCo 的 `mj_inverse` 内置 IK？
**A**: MuJoCo 的 `mj_inverse` 是加速度级别求解器，需要目标加速度作为输入，且依赖 `mj_forward` 计算惯性矩阵 M。对纯运动学追踪任务，速度级别的 Jacobian IK 更轻量且可直接控制收敛速度（通过 Kp）。

### Q3: 如何将这个 pipeline 扩展到 RL/IL 训练？
**A**: 
1. 将 `Figure8Controller` 替换为 Policy Network (e.g. Diffusion Policy)
2. `mj_step()` 仍作为 physics engine forward
3. `render_offscreen_frame()` 作为环境 observation (RGB image)
4. 封装为 `gym.Env`，集成进 `stable-baselines3` 或 Diffusion Policy 训练 loop

### Q4: 为什么不直接在 viewer 里录屏？
**A**: 离屏渲染的优势：
- CI/CD 自动化（不需要 X11 / Wayland）
- 精确帧率控制（不受显示器刷新率限制）
- 可并行批量生成（多 GL Context）
- 抗锯齿可控（`mjOSMESA` 后端）

---

## 6. 输出文件

| 文件 | 说明 |
|------|------|
| `assets/ur5e_figure8_tracking.mp4` | 1080p 60FPS 视频，可直接放入 PPT |
| `03_simulation/ur5e_interview_video_generator.py` | 可配置的一键生成脚本 |
| `docs/INTERVIEW_VIDEO_GUIDE.md` | 本文档 |

---

## 7. 延伸学习路径

1. **Force Control**: 将 IK 位置控制替换为 `mj_forward` + 力控 (`data.ctrl` 驱动 actuator)
2. **Model Predictive Control (MPC)**: 在 IK 外层加 model-based 轨迹优化
3. **Domain Randomization**: 修改 `build_scene_xml()` 随机化光照/纹理/质量，生成域随机化训练数据
4. **Policy Learning**: 用 `03_simulation/test_pusht.py` 为基础，训练 Diffusion Policy 追踪动态目标

---

> "Show me your code, not your slides." — 这部视频就是你的代码的视觉证明。