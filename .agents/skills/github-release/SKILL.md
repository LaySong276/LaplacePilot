---
name: github-release
description: >-
  Standard two-stage GitHub release runbook for LaplacePilot: bump versions, run
  local quality gates, trigger Windows cloud Draft Release via `vX.Y.Z` tag for
  safe pre-release testing, promote the tested Draft to public Latest Release via
  `publish-vX.Y.Z` tag, and verify live auto-update checks. Use whenever the user
  asks to cut a release, build a GitHub draft/test package, push a new version,
  or publish a tested draft to GitHub Releases.
---

# LaplacePilot GitHub 两阶段发布流程

本仓库采用 **「云端草稿构建 → 用户实测确认 → 一键转正发布」** 的两阶段 GitHub Release 流程，确保新版本在未经本机实测前绝不触发旧版用户的自动更新弹窗。

- **仓库**：`LaySong276/LaplacePilot`（分支 `main`）
- **草稿构建工作流**：`.github/workflows/release-draft.yml`（监听 `v*` tag，输出 `draft: true` + Artifact `LaplacePilot-win64-zip`）
- **转正发布工作流**：`.github/workflows/publish-draft.yml`（监听 `publish-v*` tag，读取 tag 注释作为 Release Notes，转正带 `.zip` 的最新草稿、删除重复旧草稿、自动清理远端 `publish-v*` tag）
- **Windows Git 路径**：若 `git` 不在 PATH 中，使用 `C:\Program Files\Git\cmd\git.exe`

---

## 阶段一：构建测试草稿包（Draft Release）

> 适用场景：用户要求「打包发测试版」「推一个新版本草稿」「修复后重打 `vX.Y.Z` 草稿」。

### 步骤 1：版本号同步与隐私自检
1. 同步更新以下 3 处版本号为目标 `X.Y.Z`（不带 `v`）：
   - `backend/__init__.py` → `__version__ = "X.Y.Z"`
   - `pyproject.toml` → `version = "X.Y.Z"`
   - `frontend/package.json` 及 `frontend/package-lock.json`（顶部与 `packages[""]`）→ `"version": "X.Y.Z"`
2. 确认未将个人设备号、本机路径、代理配置、Token 或 `data/` 目录纳入暂存区。

### 步骤 2：本地全量质量门禁（全部通过后才可打 tag）
```powershell
.\.venv\Scripts\ruff.exe check main.py backend tests scripts
.\.venv\Scripts\pytest.exe -q
$env:PATH = "C:\Program Files\nodejs;$env:PATH"; npm.cmd --prefix frontend run build
```

### 步骤 3：提交并推送 `vX.Y.Z` 标签触发云端构建
- **首次打该版本 tag**：
  ```powershell
  $git = "C:\Program Files\Git\cmd\git.exe"
  & $git status --short
  & $git add <changed-files>
  & $git commit -m "feat(vX.Y.Z): <summary>"
  & $git tag -a vX.Y.Z -m "LaplacePilot vX.Y.Z"
  & $git push origin main
  & $git push origin vX.Y.Z
  ```
- **同一版本草稿修复重打（覆盖移动 tag）**：
  ```powershell
  $git = "C:\Program Files\Git\cmd\git.exe"
  & $git add <changed-files>
  & $git commit -m "fix: <summary>"
  & $git tag -f -a vX.Y.Z -m "LaplacePilot vX.Y.Z"
  & $git push origin main
  & $git push origin :refs/tags/vX.Y.Z
  & $git push origin vX.Y.Z
  ```

### 步骤 4：监控云端构建并确认未误发全量
1. 轮询 `https://api.github.com/repos/LaySong276/LaplacePilot/actions/runs?per_page=5`，匹配最新提交 SHA 对应的 `Build Windows Draft Release` 任务，等待 `status == "completed"` 且 `conclusion == "success"`（通常约 1~2 分钟）。
2. 请求 `https://api.github.com/repos/LaySong276/LaplacePilot/releases/latest`，**硬性确认**当前公开最新版本仍停留在上一正式版（不是刚打的草稿 `vX.Y.Z`）。
3. 向用户交付两个测试下载入口并等待用户实测反馈：
   - **草稿 Release**：`https://github.com/LaySong276/LaplacePilot/releases`（登录后可见顶部 `Draft` 标签项；若重打过，选时间最新的一条）
   - **Actions Artifact（直下）**：本次运行页底部的 `LaplacePilot-win64-zip`

---

## 阶段二：草稿转正全量发布（Publish to Latest）

> **前置硬性条件**：必须收到用户明确确认（例如「没问题，发布 vX.Y.Z」），严禁未经用户确认擅自触发转正。

### 步骤 1：准备中文 Release Notes 并推送 `publish-vX.Y.Z` 临时标签
`publish-draft.yml` 会读取 annotated tag 的消息体作为正式 Release 正文。建议模板：

```markdown
## LaplacePilot vX.Y.Z

### 本次更新
- **功能/修复 1**：简要说明用户可感知的变化。
- **功能/修复 2**：...

### 使用方式
- **已有旧版用户**：打开软件后点击弹窗中的「立即下载并重启更新」，将在保留 `data/` 剧本与配置的前提下自动升级。
- **新用户**：下载下方 `LaplacePilot-vX.Y.Z-win64.zip` 解压后双击 `LaplacePilot.exe` 运行。
```

执行推送并立即清理本地临时标签（远端临时标签会由 CI 自动删除）：
```powershell
$git = "C:\Program Files\Git\cmd\git.exe"
$notes = @"
## LaplacePilot vX.Y.Z
...
"@
& $git tag -f -a publish-vX.Y.Z -m $notes
& $git push origin publish-vX.Y.Z
& $git tag -d publish-vX.Y.Z
```

### 步骤 2：等待转正工作流完成并实测自动更新链路
1. 轮询 `https://api.github.com/repos/LaySong276/LaplacePilot/actions/runs?per_page=5`，确认 `Publish Draft Release` 运行完成且 `conclusion == "success"`（通常 15~30 秒）。
2. 使用项目内置更新检查器执行线上闭环验活（将 `PREV_VER` 与 `NEW_VER` 替换为实际版本号）：
   ```powershell
   .\.venv\Scripts\python.exe -c "
   import asyncio
   from backend.core.updater import check_github_update

   async def verify():
       old = await check_github_update('LaySong276/LaplacePilot', current_version='PREV_VER')
       cur = await check_github_update('LaySong276/LaplacePilot', current_version='NEW_VER')
       print('OLD ->', old.has_update, old.latest_version, old.asset_name, round(old.asset_size / 1048576, 1), 'MB', old.html_url)
       print('CUR ->', cur.has_update, cur.latest_version)
       assert old.has_update is True and old.latest_version == 'NEW_VER'
       assert old.asset_name == 'LaplacePilot-vNEW_VER-win64.zip' and old.download_url
       assert cur.has_update is False

   asyncio.run(verify())
   print('LIVE RELEASE & AUTO-UPDATE VERIFIED!')
   "
   ```
3. 向用户汇报正式 Release 页面链接、`.zip` 文件名与体积以及自动更新链路验证结果。

---

## 故障排查速查

- **Draft Release 构建失败**：通过 Actions `jobs_url` 查看失败 step（常见原因：`frontend/package-lock.json` 与 `package.json` 失步导致 `npm ci` 报错，或新增后端依赖未写入 `pyproject.toml`）。
- **转正提示 `No Draft release found for tag vX.Y.Z`**：确认阶段一的 `vX.Y.Z` 构建已成功完成且未在 GitHub 页面手动删掉对应草稿。
- **需要本地打独立包排查启动问题**：运行 `.\.venv\Scripts\python.exe scripts/build_standalone.py`，产物位于 `dist/LaplacePilot/LaplacePilot.exe` 与 `dist/LaplacePilot-vX.Y.Z-win64.zip`。
