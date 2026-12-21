# LaplacePilot 开发、打包与 GitHub 发布手册

本文档固化了 LaplacePilot 的日常开发校验、隐私自检、本地独立打包与 GitHub 两阶段自动发布流程。

---

## 一、环境准备

- **Python**：3.12+（使用工作区根目录下独立 `.venv`）
- **Node.js**：22+（用于 `frontend/` React + Vite 构建）
- **Git**：已配置推送至 `https://github.com/LaySong276/LaplacePilot.git`

初始化开发环境：

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -e ".[dev]" pyinstaller
npm.cmd --prefix frontend install
```

---

## 二、日常开发与提交前检查清单

每次提交前依次执行：

1. **代码规范检查（Ruff）**：
   ```powershell
   .\.venv\Scripts\ruff.exe check main.py backend tests scripts
   ```
2. **后端单测与集成测试（Pytest）**：
   ```powershell
   .\.venv\Scripts\pytest.exe -q
   ```
3. **前端类型检查与生产构建**：
   ```powershell
   npm.cmd --prefix frontend run build
   ```
4. **隐私与干净工作区检查**：
   - `git status --short` 中不应出现 `data/`、`.env`、`dist/`、`build/` 或临时日志；
   - 源码与 UI 占位文案中不硬编码个人设备号、代理端口默认值或本机绝对路径。

---

## 三、本地独立打包与冒烟验证

```powershell
.\.venv\Scripts\python.exe scripts/build_standalone.py
```

脚本会自动完成：
1. 构建 `frontend/dist`；
2. 通过 PyInstaller 打包 `dist/LaplacePilot/LaplacePilot.exe`（内嵌 `app_icon.ico`、布局配置、UI 模板、内置 `adb`/`DroidCast` 与离线 RapidOCR 模型）；
3. 自动生成 `dist/LaplacePilot/LaplacePilot.exe.config`（`<loadFromRemoteSources enabled="true" />` 防止 Windows MOTW 拦截 `.NET` DLL）；
4. 清理残留 `data/` 与 `.update_staging/`，压缩生成绿色便携包 `dist/LaplacePilot-vX.Y.Z-win64.zip` 并打印 SHA-256 校验值。

---

## 四、GitHub 两阶段发布流程

为避免未经实测的新包直接触发线上老版本客户端的自动更新弹窗，本项目固化了两套 GitHub Actions 工作流：

```mermaid
flowchart LR
    A["1. 同步版本号 & 本地全量门禁"] --> B["2. 推送 main + vX.Y.Z tag"]
    B --> C["release-draft.yml\n云端构建 Windows ZIP\n生成 Draft Release (对外不可见)"]
    C --> D["3. 开发者下载 Draft ZIP\n本机实测验收"]
    D -->|发现问题| E["修复提交 + 覆盖重推 vX.Y.Z tag"]
    E --> C
    D -->|验收通过| F["4. 推送带更新日志的\npublish-vX.Y.Z tag"]
    F --> G["publish-draft.yml\n草稿转正为 Latest Release\n清理旧草稿 & 临时 tag"]
    G --> H["5. 自动更新接口验活\n旧版弹窗升级 / 新版静默"]
```

### 4.1 发版前版本号同步

更新以下 3 处版本号保持一致（例如 `0.1.2`）：
- `backend/__init__.py`：`__version__ = "0.1.2"`
- `pyproject.toml`：`version = "0.1.2"`
- `frontend/package.json` 及 `frontend/package-lock.json`（顶部与 `packages[""]`）：`"version": "0.1.2"`

### 4.2 阶段一：触发云端 Draft Release

```powershell
git add -A
git commit -m "feat(v0.1.2): <简述更新内容>"
git tag -a v0.1.2 -m "LaplacePilot v0.1.2"
git push origin main
git push origin v0.1.2
```

若本机实测发现问题，修复提交后重打同版本草稿：

```powershell
git add -A
git commit -m "fix: <修复说明>"
git tag -f -a v0.1.2 -m "LaplacePilot v0.1.2"
git push origin main
git push origin :refs/tags/v0.1.2
git push origin v0.1.2
```

构建完成后，登录 GitHub 前往 [Releases](https://github.com/LaySong276/LaplacePilot/releases)（`Draft` 项，仅本人可见）或对应 Actions Run 的 `Artifacts` 下载 `LaplacePilot-v0.1.2-win64.zip` 进行实测。

### 4.3 阶段二：草稿转正为正式 Latest Release

实测确认无误后，用 annotated tag 携带正式 Release Notes 触发 `publish-draft.yml`：

```powershell
$notes = @"
## LaplacePilot v0.1.2

### 本次更新
- ...

### 使用方式
- **已有旧版用户**：打开软件后点击弹窗中的「立即下载并重启更新」即可保留 `data/` 自动升级。
- **新用户**：下载下方 `LaplacePilot-v0.1.2-win64.zip` 解压后双击 `LaplacePilot.exe` 运行。
"@
git tag -f -a publish-v0.1.2 -m $notes
git push origin publish-v0.1.2
git tag -d publish-v0.1.2
```

工作流完成后（约 15~30 秒）：
- 最新带 `.zip` 的草稿自动变为公开 Latest Release，同版本重复旧草稿与远端 `publish-v0.1.2` 标签会自动清理；
- 可使用 `backend.core.updater.check_github_update('LaySong276/LaplacePilot', current_version='0.1.1')` 验证线上自动更新返回正常。
