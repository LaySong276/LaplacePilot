# LaplacePilot

面向 Fate/Grand Order（日服 JP / 国服 CN）的现代化桌面自动化刷本终端。

## 核心特性

- **Chaldea 战斗模拟一键导入**：直接粘贴 [Chaldea Laplace](https://chaldea.center/laplace) 分享链接，自动还原编队、御主礼装、技能轴、换人及指令卡 / 宝具出卡策略，无需手动逐项录入。
- **Atlas Academy 按需图源缓存**：根据导入队伍动态拉取所需从者头像（全再临阶段）、礼装、技能图标与御主礼装并本地缓存，无需打包全量图库。
- **双重助战防误选**：左侧头像全再临图像初筛 + 本地离线 ONNX OCR（内置日/中双语轻量模型，零联网 / 零 AI 依赖）复核从者名，配合自动切换职阶栏与刷新冷却期防误触。
- **智能进本校验与安全保护**：支持御主礼装 / 助战 / 己方编队按需校验，识别「データ更新 / 数据更新」及满羁绊自动停机弹窗，支持缺卡「伤害最大化」或「停机弹窗」策略。
- **独立免依赖分发与自动更新**：内置 `adb`、`DroidCast` 与离线 OCR，解压绿色 `.zip` 即可运行；支持从 GitHub Releases 自动检查新版本、下载更新包并在保留 `data/` 目录的前提下覆盖重启。

## 快速使用（绿色便携版）

1. 前往本仓库 [Releases](https://github.com/LaySong276/LaplacePilot/releases) 页面下载最新的 `LaplacePilot-vX.Y.Z-win64.zip`。
2. 解压到任意不含中文特殊权限限制的目录，双击 `LaplacePilot.exe` 启动。
3. 首次打开会弹出聚光灯点击引导，按步骤连接模拟器、粘贴 Chaldea 分享链接即可开刷。

## 特殊技能选项

导入带有技能分支的分享链接后，在「剧本精调」的回合时间轴中核对每次施放的选项。例如泳装莉莉丝（Rider）三技能的「付与する」会赋予宝具后自身即死效果，「付与しない」则不会。可逐次修改并保存。

- 分享记录不足时，请手动确认受影响的选项。旧剧本如果只有默认选项，或导入时无法定位全部分支，请检查 Atlas 同步结果并重新导入。
- 战斗中支持识别带有两个或三个不同文字按钮的弹窗。程序需要连续两帧确认全部按钮，无法确认时会停机提示。纯图标弹窗暂不支持。

## 本地开发与打包

```bash
# 后端依赖
python -m venv .venv
.\.venv\Scripts\pip install -e ".[dev]"

# 前端依赖与构建
npm --prefix frontend install
npm --prefix frontend run build

# 启动桌面端
.\.venv\Scripts\python main.py

# 一键构建独立文件夹与绿色便携 ZIP
.\.venv\Scripts\python scripts/build_standalone.py
```

更多项目规范、本地校验与 GitHub 两阶段发布流程，参见 [AGENTS.md](./AGENTS.md) 与 [docs/RELEASE.md](./docs/RELEASE.md)。

## 致谢

- [Chaldea / Laplace](https://chaldea.center/) 提供的战斗模拟与分享编码格式
- [Atlas Academy DB](https://apps.atlasacademy.io/db) 提供的公开游戏元数据与图源 API
- [RapidOCR](https://github.com/RapidAI/RapidOCR) 提供的轻量离线 ONNX 文字识别引擎
