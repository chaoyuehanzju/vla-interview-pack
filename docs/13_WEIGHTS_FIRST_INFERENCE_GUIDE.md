# 开源权重优先的本地推理与可视化指南

> 更新: 2026-05-05  
> 当前策略: 训练只做 smoke test；主线改为下载开源权重、加载官方 policy、做本地/隔离环境推理、录制可视化素材。

重要更新：如果目标是面试/PPT，不要把 `visualize-demo` 当主成果。真正主成果看：

```text
docs/18_FULL_ROLLOUT_REPRODUCTION_GUIDE.md
outputs/full_rollouts/diffusion_pusht_migrated_cuda/videos/pusht_0/eval_episode_0.mp4
outputs/full_rollouts/act_aloha_transfer_cube_cuda_seed1001/videos/aloha_0/eval_episode_0.mp4
outputs/full_rollouts/smolvla_libero_spatial_task0_cuda/videos/libero_spatial_0/eval_episode_0.mp4
```

---

## 1. 先明确新的主线

```text
开源 checkpoint -> schema 检查 -> 本地 policy load -> 仿真/可视化推理 -> PPT/面试讲解
```

本项目里的轻量训练仍然保留，但只用于证明你理解 BC、ACT、Diffusion、MPC 的输入输出和训练曲线。真正用于面试展示的材料优先来自官方仓库和开源权重。

---

## 2. 已下载并验证的权重

| 模型 | 本地目录 | 状态 | 用途 |
|------|----------|------|------|
| SmolVLA base | `checkpoints/hf/lerobot__smolvla_base` | 已下载，已加载 policy | VLA 基座讲解、schema 学习 |
| SmolVLA LIBERO | `checkpoints/hf/lerobot__smolvla_libero` | 已下载，已完成 LIBERO rollout | LIBERO 仿真/VLA 视频主路线 |
| ACT ALOHA cube | `checkpoints/hf/lerobot__act_aloha_sim_transfer_cube_human` | 已下载，已加载 policy | ACT 经典模型讲解 |
| Diffusion PushT | `checkpoints/hf/lerobot__diffusion_pusht` | 已下载，已加载 policy | Diffusion Policy/PushT 可视化 |

已生成的验证文件：

```text
outputs/model_weights/open_weight_catalog.md
outputs/model_weights/open_weight_catalog.json
outputs/model_weights/act-aloha-cube_policy_load.json
outputs/model_weights/diffusion-pusht_policy_load.json
outputs/model_weights/smolvla-base_policy_load.json
outputs/model_weights/smolvla-libero_policy_load.json
outputs/model_weights/smolvla_base_load.json
outputs/model_weights/smolvla_libero_load.json
outputs/model_weights/tiny_visual_inference.json
```

已整理的官方可视化素材：

```text
outputs/model_weights/official_assets/act_aloha_demo.gif
outputs/model_weights/official_assets/act_training_curves.png
outputs/model_weights/official_assets/diffusion_pusht_replay.mp4
outputs/model_weights/official_assets/diffusion_pusht_training_curves.png
outputs/model_weights/official_assets/smolvla_base_collage.gif
```

补充：SmolVLA load 时会使用 `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` 作为底层视觉语言基座，当前该缓存约 1.9GB，位于：

```text
/home/ubuntu2204/.cache/huggingface/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct
```

---

## 3. 你下一步按这个顺序运行

### 3.1 总自检

```bash
cd /home/ubuntu2204/projects/vla
conda run --no-capture-output -n vla python scripts/verify_all.py
```

目标：确认基础仿真、运动学、规划、控制、可视化没有被依赖安装影响。

### 3.2 查看权重清单

```bash
conda run --no-capture-output -n vla python scripts/model_weight_manager.py catalog --live
```

重点看：

```text
P0: smolvla-base / smolvla-libero / act-aloha-cube / diffusion-pusht
P1: diffusion-pusht-keypoints / OpenVLA-LIBERO
P2: OpenVLA-7B / pi0 / pi0.5 / pi0-FAST
```

### 3.3 检查单个权重大小和文件

```bash
conda run --no-capture-output -n vla python scripts/model_weight_manager.py inspect --model smolvla-libero
conda run --no-capture-output -n vla python scripts/model_weight_manager.py inspect --model diffusion-pusht
conda run --no-capture-output -n vla python scripts/model_weight_manager.py inspect --model openvla-7b
```

注意：`openvla-7b` 约 14GB，`pi0/pi0.5` 约 13GB，不作为 8GB 本机第一推理目标。

### 3.4 下载更多小权重

当前 P0 已下载。后续可以补 keypoint 版本：

```bash
conda run --no-capture-output -n vla python scripts/model_weight_manager.py download --model diffusion-pusht-keypoints
```

大模型必须显式允许：

```bash
conda run --no-capture-output -n vla python scripts/model_weight_manager.py download --model openvla-7b --allow-large
```

这条只在你准备好磁盘、独立环境和更大显存时执行。

---

## 4. 本地 policy load 验证

这一步是“权重复现”的第一验收：不训练，直接加载官方 checkpoint 并打印真实输入输出 schema。

```bash
conda run --no-capture-output -n vla python scripts/model_weight_manager.py load-policy --model act-aloha-cube --device cpu
conda run --no-capture-output -n vla python scripts/model_weight_manager.py load-policy --model diffusion-pusht --device cpu
conda run --no-capture-output -n vla python scripts/model_weight_manager.py load-policy --model smolvla-base --device cpu
conda run --no-capture-output -n vla python scripts/model_weight_manager.py load-policy --model smolvla-libero --device cpu
```

你要重点观察：

| 模型 | 输入 | 输出 |
|------|------|------|
| ACT ALOHA | `observation.images.top` + `observation.state(14)` | `action(14)`，chunk=100 |
| Diffusion PushT | `observation.image(3,96,96)` + `observation.state(2)` | `action(2)`，n_action_steps=8 |
| SmolVLA base | 3 路相机 + `state(6)` | `action(6)`，chunk=50 |
| SmolVLA LIBERO | 3 路相机 + `state(6)` | `action(7)`，chunk=50 |

这些 schema 是你做 PPT 时最该截图/讲解的内容。

---

## 5. 本地可视化推理入口

先跑统一 tiny VLA 接口，验证图像+语言到动作 JSON 的上层链路：

```bash
conda run --no-capture-output -n vla python scripts/model_weight_manager.py visualize-demo
```

输出：

```text
outputs/model_weights/tiny_visual_inference.json
```

再跑 SmolVLA 加载验证：

```bash
conda run --no-capture-output -n vla python 06_vla/unified_vla_inference.py \
  --backend smolvla \
  --model-id checkpoints/hf/lerobot__smolvla_libero \
  --allow-download \
  --output outputs/model_weights/smolvla_libero_load.json
```

这一步不会编造假动作。真实 SmolVLA 推理需要与 checkpoint 匹配的 LIBERO/LeRobot observation，包括图像、state、语言 token 和归一化统计。当前已经接入 LIBERO 完整 rollout，主命令见：

```text
docs/18_FULL_ROLLOUT_REPRODUCTION_GUIDE.md
outputs/full_rollouts/smolvla_libero_spatial_task0_cuda/videos/libero_spatial_0/eval_episode_0.mp4
```

如果你看到“没有响应”，优先检查是不是用了不带 `--no-capture-output` 的 `conda run`。`conda run` 默认会缓存子进程输出，加载模型或联网查询时终端会像卡住；加上 `--no-capture-output` 后会实时显示 `[live]`、`[load-policy]` 等进度。

SmolVLA 还有一个额外依赖：`config.json` 里的 `vlm_model_name` 是：

```text
HuggingFaceTB/SmolVLM2-500M-Video-Instruct
```

如果当前机器无法访问 Hugging Face，且这个 backbone 没有完整缓存，脚本现在会快速停止并写出：

```text
status: blocked
reason: missing_smolvla_backbone_cache
```

这不是项目坏了。先继续 ACT 和 Diffusion Policy 的素材整理；等网络可用后再执行：

```bash
conda run --no-capture-output -n vla python scripts/model_weight_manager.py load-policy \
  --model smolvla-libero \
  --device cpu \
  --allow-backbone-download
```

---

## 6. 直接打开素材

```bash
xdg-open outputs/model_weights/open_weight_catalog.md
xdg-open outputs/model_weights/official_assets/act_aloha_demo.gif
xdg-open outputs/model_weights/official_assets/diffusion_pusht_replay.mp4
xdg-open outputs/model_weights/official_assets/diffusion_pusht_training_curves.png
xdg-open outputs/model_weights/official_assets/smolvla_base_collage.gif
xdg-open outputs/full_rollouts/smolvla_libero_spatial_task0_cuda/videos/libero_spatial_0/eval_episode_0.mp4
```

PPT 放法：

| PPT 页 | 素材 |
|--------|------|
| 经典 IL 对比 | ACT demo + Diffusion PushT replay |
| 训练曲线说明 | ACT/DP 官方 training curves |
| VLA 架构页 | SmolVLA LIBERO rollout + schema JSON |
| 工程复现页 | `open_weight_catalog.md` 表格 |

---

## 7. 训练只保留 smoke

完整训练不作为当前主线。只在你想复习算法时跑：

```bash
conda run -n vla python scripts/reproduce_classic_models.py \
  --episodes 16 \
  --steps 12 \
  --horizon 4 \
  --epochs 2 \
  --batch-size 64 \
  --diffusion-steps 4 \
  --rollout-steps 12 \
  --device cpu \
  --output-dir outputs/classic_models_smoke \
  --checkpoint-dir checkpoints/classic_models_smoke
```

讲解时的定位：

```text
本地训练 smoke 用来解释 BC/ACT/DP/MPC 原理；
官方 checkpoint 用来展示真实 policy 结构、真实参数量和可视化效果。
```

---

## 8. 后续推进顺序

1. 用已下载 ACT/DP/SmolVLA 权重讲清楚 schema、参数量、动作 chunk。
2. 接 LeRobot/PushT 或 LIBERO rollout，生成本机评测视频。
3. 建 `lerobot-src` Python 3.12 环境，跑最新 LeRobot CLI/rollout。
4. 建 `openvla` 隔离环境，只做 OpenVLA server/client 和 LIBERO eval。
5. 建 OpenPI uv 环境，先跑 `pi05_libero`/`pi05_droid` server，再整理 pi0/pi0.5 面试对比。

核心原则不变：

```text
能用官方权重就不长训；能用官方仓库就不重造；本项目只做胶水、自检、可视化和讲解材料。
```
