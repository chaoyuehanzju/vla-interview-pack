# Browser Use、Agent Reach 与 GitHub CLI 操作指南

> 更新: 2026-05-05  
> 目标: 用浏览器自动化和信息检索工具辅助论文/仓库学习、cookie 登录态复用、PPT 资料收集。

---

## 1. 当前安装状态

| 工具 | 状态 | 验证命令 |
|------|------|----------|
| GitHub CLI | 已安装并认证 | `gh auth status` |
| browser-use | 已安装在 `browser-use` conda env | `conda run -n browser-use browser-use doctor` |
| profile-use | 已安装 | `conda run -n browser-use browser-use profile update` |
| Agent Reach | 已安装到 `~/.agent-reach-venv` | `~/.agent-reach-venv/bin/agent-reach doctor` |

---

## 2. browser-use 基础

验证：

```bash
conda run -n browser-use browser-use doctor
```

常用命令：

```bash
conda run -n browser-use browser-use open https://github.com/openvla/openvla
conda run -n browser-use browser-use state
conda run -n browser-use browser-use screenshot outputs/browser/openvla.png
conda run -n browser-use browser-use close
```

可见浏览器：

```bash
conda run -n browser-use browser-use --headed open https://huggingface.co/lerobot/smolvla_base
```

连接已有 Chrome：

```bash
conda run -n browser-use browser-use connect
conda run -n browser-use browser-use state
```

---

## 3. cookie 和登录态处理

原则：

```text
cookie 只保存在本机 profile 或 ~/.browser-use
不打印 cookie 值
不把 cookie JSON 放入项目
不提交 .env、profile、storage_state、cookies
只同步确实需要的浏览器 profile
```

检查 profile：

```bash
conda run -n browser-use browser-use profile list
conda run -n browser-use browser-use profile inspect --browser "Google Chrome" --profile "Default"
```

使用本地登录态打开网页：

```bash
conda run -n browser-use browser-use --profile "Default" open https://huggingface.co
```

如果需要云端 browser-use profile，先登录 cloud，再只同步指定 profile：

```bash
conda run -n browser-use browser-use cloud login "$BROWSER_USE_API_KEY"
conda run -n browser-use browser-use profile sync --browser "Google Chrome" --profile "Default"
```

本项目不需要把 cookie 导出到仓库。若确实要临时导出，也只能放到 home 目录权限受限路径，例如：

```text
~/.browser-use/private/
```

---

## 4. Agent Reach

验证：

```bash
~/.agent-reach-venv/bin/agent-reach doctor
```

当前可用方向：

| 通道 | 用途 |
|------|------|
| GitHub | 读仓库、issue、release |
| Web/Jina Reader | 读论文主页、博客、文档 |
| RSS/Atom | 跟踪更新 |
| 通用网页 | 辅助抓取资料 |

常见可选依赖：

| 缺项 | 用途 | 处理 |
|------|------|------|
| `yt-dlp` | YouTube/Bilibili 视频元数据 | 可单独安装到 Agent Reach 期望环境 |
| `rdt-cli` | Reddit 搜索阅读 | 需要额外认证 |
| `mcporter`/Exa MCP | 小红书/搜索增强 | 后续按需配置 |

建议用法：

```bash
~/.agent-reach-venv/bin/agent-reach github openvla/openvla
~/.agent-reach-venv/bin/agent-reach doctor
```

如果命令名称和版本有差异，先运行：

```bash
~/.agent-reach-venv/bin/agent-reach --help
```

---

## 5. GitHub CLI 工作流

认证状态：

```bash
gh auth status
```

克隆标准仓库：

```bash
gh repo clone openvla/openvla third_party/openvla
gh repo clone Physical-Intelligence/openpi third_party/openpi
gh repo clone huggingface/lerobot third_party/lerobot
```

查看仓库信息：

```bash
gh repo view openvla/openvla --web
gh repo view Physical-Intelligence/openpi
gh issue list -R openvla/openvla --limit 10
```

建议规则：

| 场景 | 做法 |
|------|------|
| 下载官方代码 | 放 `third_party/<repo>` |
| 修改官方代码 | 先做最小 patch，写清楚原因 |
| 需要长期维护 | fork 后新建分支 |
| 大模型权重 | 不进 Git，只放 `checkpoints/` |
| 面试展示 | 引用 commit hash 和官方 README，避免“凭记忆讲” |

---

## 6. 自动化资料收集流程

1. 用 `gh repo view` 确认官方仓库。
2. 用 browser-use 打开 README、model card、docs。
3. 截取架构图或命令页，保存到 `outputs/browser/`。
4. 摘要写入 `docs/09_INTERVIEW_PPT_KNOWLEDGE_SYSTEM.md`。
5. 对每个模型记录：

```text
模型名称
论文/仓库链接
输入输出
训练数据
推理显存
复现命令
失败坑点
面试讲法
```

---

## 7. 自检

```bash
conda run -n browser-use browser-use doctor
~/.agent-reach-venv/bin/agent-reach doctor
gh auth status
```

预期：

```text
browser-use: 基础 CLI、playwright、profile-use 通过；cloudflared 可选
Agent Reach: GitHub/web/RSS 等基础通道可用；视频/社媒通道可后续配置
gh: 已登录 chaoyuehanzju
```

