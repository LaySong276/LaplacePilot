# LaplacePilot 项目开发与协作规范

本文件是 **LaplacePilot** 工作区（`d:\GPTWorkspace\LaplacePilot`）的常驻工程规范，适用于本仓库内的所有开发、测试、打包与发布任务。

---

## 1. 项目概览

- **项目名称**：LaplacePilot（面向 Fate/Grand Order 日服 JP / 国服 CN 的现代化桌面自动化刷本终端）
- **GitHub 仓库**：`LaySong276/LaplacePilot`（主分支 `main`）
- **运行形态**：单进程内嵌桌面应用 — Python 3.12 (`FastAPI` + `uvicorn` + `pywebview` Edge WebView2) + React 19 / TypeScript / Vite / Tailwind CSS 4
- **核心架构**：详见 [docs/ARCHITECTURE.md](./docs/ARCHITECTURE.md)

### 目录职责

| 路径 | 职责 | 是否入库 |
| :--- | :--- | :---: |
| `main.py` | 桌面端入口（FastAPI 后端线程 + MOTW 解锁 + `pywebview` / 浏览器 `--app` 兜底） | 是 |
| `backend/api/` | FastAPI 路由、WebSocket 实时监控广播（`MonitorHub`）与状态管理 | 是 |
| `backend/core/laplace/` | Chaldea 分享链接解码（支持 `?data=` 与 `?id=` 短链）与 `BattlePlan` IR 编译器 | 是 |
| `backend/core/atlas/` | Atlas Academy API 客户端、按需图源拉取与 SQLite 本地缓存索引 | 是 |
| `backend/core/device/` | 通用 ADB 封装、DroidCast 高速截屏与非 16:9 锚点坐标映射 | 是 |
| `backend/core/vision/` | 窄池视觉识别、RapidOCR 离线双语从者名核对与调试叠加层渲染 | 是 |
| `backend/core/engine/` | 5 阶段事件驱动刷本状态机、助战筛选、出卡决策与异常保护 | 是 |
| `backend/core/updater.py` | 基于 GitHub Releases `/releases/latest` 的自动检查与热更新 | 是 |
| `backend/layouts/` | JP / CN `1920×1080` 基准坐标与 ROI YAML 配置 | 是 |
| `backend/assets/` | 通用 UI 模板、`DroidCast` APK、内置 `adb`、离线 OCR 模型、应用图标 `app_icon.ico` | 是 |
| `frontend/` | React + TypeScript + Vite 前端源码与静态资源（`public/app-icon.png`, `favicon.ico`） | 是 |
| `scripts/` | `build_standalone.py`（一键打 EXE + 绿色便携 ZIP）、验证脚本 | 是 |
| `tests/` | `pytest` 单元与集成测试（覆盖 Laplace、Atlas、Device/Vision、Engine、API） | 是 |
| `.github/workflows/` | `release-draft.yml`（草稿云构建）、`publish-draft.yml`（草稿一键转正） | 是 |
| `data/` | 本地运行时数据（`settings.json`、`plans/`、`cache/`、`logs/`） | **严禁** |
| `dist/` / `build/` / `.venv/` | 构建产物与本地虚拟环境 | **严禁** |

---

## 2. 本地开发与必过质量门禁

所有功能改动或修复完成后、提交代码前，**必须**执行以下全部校验并保持全绿：

```powershell
# 1. Python 静态检查（Ruff，line-length=100，Python 3.12）
.\.venv\Scripts\ruff.exe check main.py backend tests scripts

# 2. 后端全量测试（pytest + pytest-asyncio）
.\.venv\Scripts\pytest.exe -q

# 3. 前端 TypeScript 类型检查 + Vite 生产构建
# （若当前 shell PATH 未包含 Node.js，可前置 C:\Program Files\nodejs）
npm.cmd --prefix frontend run build
```

本地需要验证独立桌面包时：

```powershell
# 生成 dist/LaplacePilot/LaplacePilot.exe 及 dist/LaplacePilot-vX.Y.Z-win64.zip
.\.venv\Scripts\python.exe scripts/build_standalone.py
```

---

## 3. 工程红线与安全约束

### 3.1 零个人隐私与敏感信息泄漏
- **严禁提交 `data/` 目录**（包含个人剧本、缓存、日志与 `settings.json`），也不得将其打入任何发布 `.zip`（`build_standalone.py` 已做强制清理，改动打包逻辑时必须保留）。
- **严禁在源码、默认配置、占位文本或教程中硬编码个人设备号、代理端口默认值、本机绝对路径、账号或 Token**（例如不得将 `emulator-5554` 作为输入框默认填写值；仅允许在无连接时引导用户扫描或手动输入）。
- 发布或提交前，确认 `git status` 干净，无 `.env`、临时截图、日志或个人配置混入。

### 3.2 Windows 便携版启动可靠性（三层兜底不可回退）
从 GitHub 下载的 `.zip` 经 Windows 资源管理器解压后会携带 NTFS `:Zone.Identifier`（Mark-of-the-Web），会导致 `.NET Framework` 拒绝加载 `pythonnet` 的 `Python.Runtime.dll`。以下三层保护为硬性保留项，重构启动或打包流程时**不得移除**：
1. `main.py` 启动 `pywebview` 前自动清理 `pythonnet/`、`clr_loader/`、`webview/` 下的 `:Zone.Identifier`；
2. `scripts/build_standalone.py` 在 `dist/LaplacePilot/` 旁自动生成 `LaplacePilot.exe.config`（开启 `<loadFromRemoteSources enabled="true" />`）；
3. `pywebview` 初始化异常时自动降级启动 Edge / Chrome 独立应用窗口（`--app` 模式）。

### 3.3 版本号单一真相与同步规则
每次准备发版时，必须同步更新以下三处版本号（`X.Y.Z` 保持一致，不带 `v` 前缀）：
1. `backend/__init__.py` → `__version__ = "X.Y.Z"`（运行时、打包文件名及自动更新比对的权威来源）
2. `pyproject.toml` → `version = "X.Y.Z"`
3. `frontend/package.json` 与 `frontend/package-lock.json`（顶部及 `packages[""]`）→ `"version": "X.Y.Z"`（避免 GitHub Actions `npm ci` 版本失步）

### 3.4 代码风格与测试要求
- Python 遵循 `pyproject.toml` 中的 `ruff` 配置（`line-length = 100`，类型注解完善，Windows 路径与图片读写使用 Unicode 安全方式如 `np.fromfile` + `cv2.imdecode`）。
- 前端使用 React 19 + TypeScript 严格编译（`tsc -b` 必须 0 错误），界面文案保持简洁中文。
- 涉及核心逻辑（Chaldea 解析、助战筛选、选卡决策、状态机防护、API 变更）必须补充对应的 `pytest` 单测。

---

## 4. Git 提交与 GitHub 固定发布流程

### 4.1 提交信息规范
采用 Conventional Commits：
- `feat: ...` / `feat(vX.Y.Z): ...` — 新功能
- `fix: ...` — 缺陷修复
- `ci: ...` — GitHub Actions 或打包流程变更
- `docs: ...` — 文档与规范更新
- `refactor:` / `chore:` / `test:` — 重构、杂项与测试

### 4.2 两阶段安全发布流程（常规草稿测试流程）
由于线上旧版客户端会自动轮询 GitHub `/releases/latest` 并弹窗提示更新，常规发版（未明确要求「推全量」时）默认遵循 **两阶段发布协议**（完整命令与检查清单见 Skill [github-release](./.agents/skills/github-release/SKILL.md) 及 [docs/RELEASE.md](./docs/RELEASE.md)）：

1. **阶段一：云端草稿构建（Draft Release）**
   - 同步版本号 → 通过全部本地质量门禁 → 提交本地变更，使用 `.\.venv\Scripts\python.exe scripts/release_full.py --draft-only` 推送 `main` 与 `vX.Y.Z` 并等待草稿构建完成。
   - 验证 `/releases/latest` 仍停留在上一正式版，通知用户下载草稿包做本机实测。
2. **阶段二：用户确认后一键转正发布（Promote to Latest）**
   - 收到用户明确确认后，执行固定发布脚本将带 `.zip` 的草稿转正为公开 Latest Release 并完成线上自动更新验活。

### 4.3 「推全量」一键全量发布指令（对本工作区所有新旧会话常驻生效）
在本工作区内，当用户发送 **「推全量」** 时，即明确代表：**将当前版本全量公开发布到 GitHub（无需在对话中再次确认）**。执行时必须严格遵守以下规范：

1. **本地准备（全沙箱内完成）**：
   - 如尚未提交或需要递增版本，先完成 3.3 节版本号四处同步、第 2 节全部本地质量门禁（`ruff`、`pytest`、`npm run build`）以及本地 `git commit`；
   - 如需自定义中文 Release Notes，写入已被 `.gitignore` 忽略的 `data/release_notes.md`（若不写则由脚本自动依据提交历史生成）。
2. **唯一固定联网发布命令（严禁手写多行 PowerShell）**：
   - **严禁**再拼接包含 `$git`、`$reg`、`$env:`、`$notes` 或动态版本号的多行 PowerShell 命令（此类动态命令会破坏客户端的「始终允许」前缀匹配，导致每次发版重复弹审批框）。
   - 必须直接且仅执行以下固定单行命令完成全部联网步骤（GitHub 登录态校验 → 推送 `main` 与 `vX.Y.Z` → 等待草稿构建 → 推送 `publish-vX.Y.Z` 转正 → 清理临时 tag → 线上自动更新闭环验活）：
     ```powershell
     .\.venv\Scripts\python.exe scripts/release_full.py
     ```
3. **鉴权失败立即停止**：
   - 脚本会自动检测系统代理与 GitHub 推送登录态（`GIT_TERMINAL_PROMPT=0`）；若登录态异常会自动中止，如实回报错误并请用户检查 Git / GitHub Desktop 登录态即可。

> 当用户要求「推全量 / 发版 / 构建测试包 / 打草稿 / 发布 GitHub Release / 转正发布」时，必须读取并严格执行 `.agents/skills/github-release/SKILL.md`。
