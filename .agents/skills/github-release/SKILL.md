---
name: github-release
description: >-
  Standard GitHub release runbook for LaplacePilot, including the one-shot
  "推全量" full-release command (`scripts/release_full.py`) as well as two-stage
  Draft (`vX.Y.Z`) and Promote (`publish-vX.Y.Z`) workflows with live auto-update
  verification. Use whenever the user says "推全量", or asks to cut a release,
  build a GitHub draft/test package, push a new version, or publish a tested
  draft to GitHub Releases.
---

# LaplacePilot GitHub 发布流程（支持「推全量」一键直发与两阶段发布）

- **仓库**：`LaySong276/LaplacePilot`（分支 `main`）
- **统一发布脚本**：`scripts/release_full.py`（自动探测 Git、Windows 系统代理、校验 GitHub 登录态、推送 `main` / `vX.Y.Z` / `publish-vX.Y.Z`、轮询 Actions、线上验活）
- **草稿构建工作流**：`.github/workflows/release-draft.yml`（监听 `v*` tag，输出 `draft: true` + Artifact `LaplacePilot-win64-zip`）
- **转正发布工作流**：`.github/workflows/publish-draft.yml`（监听 `publish-v*` tag，读取 tag 注释作为 Release Notes，转正带 `.zip` 的最新草稿、删除重复旧草稿、自动清理远端 `publish-v*` tag）

> [!IMPORTANT]
> **严禁手写多行 PowerShell 推送脚本**（例如带 `$git = ...`、`$reg = ...`、`$env:...`、`$notes = ...` 或动态版本号的命令）。所有涉及向 GitHub 推送 `main`、`vX.Y.Z`、`publish-vX.Y.Z` 以及轮询 Actions / 验活的操作，**必须通过固定单行命令调用 `scripts/release_full.py`**，以确保用户授权一次「始终允许（Always Allow）」后永久免重复审批。

---

## 快捷通道：「推全量」一键全量发布

> **触发条件**：用户在本工作区发送 **「推全量」**。
> **授权约定**：「推全量」本身即视为用户已明确确认将当前版本全量公开发布到 GitHub，**直接执行、不得在聊天中二次确认**。

### 步骤 1：本地版本号同步、质量门禁与提交（沙箱内完成）
1. 确认以下 4 处版本号已同步为目标 `X.Y.Z`（若代码尚未升版，先同步更新）：
   - `backend/__init__.py` → `__version__ = "X.Y.Z"`
   - `pyproject.toml` → `version = "X.Y.Z"`
   - `frontend/package.json` 及 `frontend/package-lock.json`（顶部与 `packages[""]`）→ `"version": "X.Y.Z"`
2. 确认未将个人设备号、本机路径、代理配置、Token 或 `data/` 目录纳入暂存区。
3. 运行本地全量质量门禁（全部通过后才可提交与发布）：
   ```powershell
   .\.venv\Scripts\ruff.exe check main.py backend tests scripts
   .\.venv\Scripts\pytest.exe -q
   npm.cmd --prefix frontend run build
   ```
4. 如有未提交变更，在本地完成 `git add` 与 `git commit`（`frontend/tsconfig.tsbuildinfo` 如因构建变脏，脚本会自动还原）。

### 步骤 2：（可选）写入中文 Release Notes
如需撰写更贴合本次改动的高质量中文 Release Notes，先将其写入已被 `.gitignore` 忽略的 `data/release_notes.md`（发布成功后脚本会自动删除该临时文件；若不写，脚本会自动根据上一正式 tag 到 `HEAD` 的提交记录生成标准模板）：

```markdown
## LaplacePilot vX.Y.Z

### 本次更新
- **功能/修复 1**：简要说明用户可感知的变化。
- **功能/修复 2**：...

### 使用方式
- **已有旧版用户**：打开软件后点击弹窗中的「立即下载并重启更新」，将在保留 `data/` 剧本与配置的前提下自动升级。
- **新用户**：下载下方 `LaplacePilot-vX.Y.Z-win64.zip` 解压后双击 `LaplacePilot.exe` 运行。
```

### 步骤 3：执行唯一固定全量发布命令（出沙箱联网）
严格按原样执行以下**零参数固定命令**（`BypassSandbox: true`，不要拼接任何额外变量或参数）：

```powershell
.\.venv\Scripts\python.exe scripts/release_full.py
```

脚本会自动依次完成：
1. 校验 4 处版本号一致、工作区干净且位于 `main` 分支、无 `data/` 等隐私文件入库；
2. 自动探测本机 Git（`PATH` / `Program Files\Git` / GitHub Desktop 内置 Git）与 Windows 系统代理；
3. 以非交互模式（`GIT_TERMINAL_PROMPT=0`）运行 `git push --dry-run origin main` 校验 GitHub 登录态——若登录态异常则立即报错退出；
4. **阶段一**：推送 `main` 与 `vX.Y.Z` 标签并等待 `Build Windows Draft Release` 完成（若 `vX.Y.Z` 已指向当前 `HEAD` 且草稿构建已成功，则自动复用）；
5. **阶段二**：创建并推送带 Release Notes 的 `publish-vX.Y.Z` 临时标签、立即删本地临时标签，并等待 `Publish Draft Release` 完成（若当前版本已是线上 Latest Release 则自动跳过重复转正）；
6. **线上闭环验活**：调用 `backend.core.updater.check_github_update()` 验证旧版本检测到更新、当前版本无更新，输出 `LIVE RELEASE & AUTO-UPDATE VERIFIED!`。

### 步骤 4：向用户交付结果
汇报正式 Release 页面链接、`.zip` 文件名与体积以及自动更新验活结论。

---

## 常规两阶段发布（仅在用户明确要求「先打草稿/测试版」时使用）

- **仅执行阶段一（构建 Draft 测试包，不公开）**：
  完成本地门禁与提交后，运行：
  ```powershell
  .\.venv\Scripts\python.exe scripts/release_full.py --draft-only
  ```
  完成后向用户交付草稿 Release 页面（`https://github.com/LaySong276/LaplacePilot/releases`）与 Actions Artifact 入口，等待用户实测反馈。
- **仅执行阶段二（用户验收草稿后转正）**：
  可选写入 `data/release_notes.md`，然后运行：
  ```powershell
  .\.venv\Scripts\python.exe scripts/release_full.py --promote-only
  ```
  （或直接执行 `.\.venv\Scripts\python.exe scripts/release_full.py`，脚本会自动复用当前 `HEAD` 已构建成功的草稿并完成转正与验活。）

---

## 故障排查速查

- **GitHub 登录态校验失败**：脚本会在推送前直接中止并输出 stderr；请用户检查 GitHub Desktop 或 Windows 凭据管理器中的 GitHub 登录态，不得尝试绕过鉴权。
- **Draft Release 构建失败**：通过脚本打印的 Actions URL 查看失败 step（常见原因：`frontend/package-lock.json` 与 `package.json` 失步导致 `npm ci` 报错，或新增后端依赖未写入 `pyproject.toml`）。
- **需要提前做无副作用自检**：运行 `.\.venv\Scripts\python.exe scripts/release_full.py --dry-run`。
- **需要本地打独立包排查启动问题**：运行 `.\.venv\Scripts\python.exe scripts/build_standalone.py`，产物位于 `dist/LaplacePilot/LaplacePilot.exe` 与 `dist/LaplacePilot-vX.Y.Z-win64.zip`。
