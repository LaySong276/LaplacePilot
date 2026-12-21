# 现代 FGO 自动化刷本框架 — 架构设计文档与模块规范

> 项目名称：**LaplacePilot**（工作目录：`d:\GPTWorkspace\LaplacePilot`）  
> 目标：参考并升级 BBchannel 经实战验证的刷本闭环，以 **独立桌面现代 UI + Chaldea Laplace 链接一键导入编译 + Atlas Academy DB 按需拉取 + 通用 ADB/DroidCast（支持日服 JP / 国服 CN）** 重构一套低维护、高颜值、可扩展的新一代刷本框架。

---

## 一、核心升级对比（vs. BBchannel）

| 维度 | BBchannel（现状） | 本框架（升级设计） |
| :--- | :--- | :--- |
| **打法录入** | 手动逐回合点选 `roundX_turnY`，写 400+ 行扁平 JSON | 粘贴 **Chaldea Laplace 分享链接**，一键解码并编译为实战容错策略 |
| **从者/礼装数据** | 本地打包数千张图片 + 预计算哈希表 + 硬编码特殊从者/礼装表 | **Atlas Academy DB API 按需拉取** + 本地磁盘缓存；新从者零更新直接识别 |
| **技能目标/换人判定** | 依赖本地 `master_info.json` 与代码硬编码 | 自动解析 Atlas `skills[].functions` 元数据推导目标类型/换人/弹窗行为 |
| **UI 形态** | Python 3.6 + Tkinter/PySide2 传统窗体 | **pywebview (Edge WebView2) + React + Tailwind CSS + shadcn/ui** 独立桌面端 |
| **设备连接** | Airtest（重依赖，旧版 JavaCap/Yosemite）+ 模拟器专用 DLL | **轻量 ADB + DroidCast 截屏 + MaaTouch/ADB 触控**（兼容雷电/蓝叠/MuMu/真机），保留驱动扩展位 |
| **指令卡识别精度** | 全图鉴池匹配，易受字体/分辨率/灵基差异影响 | **动态 3 从者窄池匹配**（仅加载当前出场 3 人的全灵基/灵衣素材），更快更准 |
| **可维护性与调试** | 单文件 4000 行 `FGObattle.py`，报错只存单张 PNG | 清晰分层 + **YAML 布局配置（JP/CN 分离）** + 实时画面识别框叠加 + 翻车帧回放 |

---

## 二、总体系统架构

采用 **单进程内嵌前端（桌面态） / 前后端分离（开发态）** 架构：Python 作为主程序启动 FastAPI + WebSocket 服务，并由 `pywebview` 拉起 Windows 原生 Edge WebView2 窗口承载现代 Web UI，无需在用户机器上安装 Node.js 或 Chromium 浏览器。

```mermaid
flowchart TD
    subgraph DesktopApp["独立桌面应用 (pywebview / Edge WebView2)"]
        UI["React + TypeScript + Tailwind + shadcn/ui"]
    end

    UI <-->|"REST API + WebSocket 实时推流"| API["FastAPI 本地服务层"]

    subgraph Core["Python 3.12 核心引擎"]
        Laplace["1. Laplace 模块\n链接解码 + 实战策略编译器"]
        Atlas["2. Atlas 模块\nAPI 按需拉取 + 本地缓存 + 特征构建"]
        Engine["3. BattleEngine\n5 阶段事件驱动状态机 + 容错恢复"]
        Vision["4. Vision 模块\n窄池匹配 + 数值识别 + 调试叠加框"]
        Device["5. Device 模块\nADB + DroidCast + 锚点坐标映射"]
    end

    API --> Laplace
    API --> Atlas
    API --> Engine
    API --> Device

    Laplace -->|"查询从者/礼装/技能元数据"| Atlas
    Engine --> Vision
    Engine --> Device
    Vision -->|"读取按需缓存素材与特征"| Atlas
    Device <-->|"ADB / HTTP 帧流"| Android["安卓模拟器 / 真机 (JP / CN)"]
    Atlas <-->|"HTTPS 按需查询"| AtlasCloud["api.atlasacademy.io\nassets.atlasacademy.io"]
```

> [!TIP]
> **为什么首选 `pywebview` 而非 Electron / Tauri？**  
> 本项目重度依赖 Python（OpenCV、NumPy、ADB、轻量推理），`pywebview` 直接复用 Windows 10/11 系统自带的 Edge WebView2，打包体积小、与 Python 引擎同进程零通信损耗；同时前端是纯标准 React 应用，未来若需要换 Tauri v2 壳几乎零成本迁移。

---

## 三、五大核心模块规范

### 模块 1：Chaldea Laplace 解码与实战策略编译器 (`core/laplace`)

#### 1.1 分享链接解码协议
支持直接粘贴完整分享链接（如 `https://link.chaldea.center/laplace/share?data=G...&questId=...`）或纯 `data` 字符串：
1. 提取 `data` 查询参数；
2. 检查版本/压缩前缀：首字符 `G` → 去掉首字符，执行 `urlsafe_b64decode` → `gzip.decompress` → UTF-8 JSON 解析；
3. 校验并反序列化为原始模型 `LaplaceShareData`：
   - `quest`: `{ id, phase, enemyHash }`
   - `team`: `{ mysticCode: { mysticCodeId, level }, onFieldSvts[3], backupSvts[3] }`
   - `actions[]`: 顺序动作数组（`type == "skill"` / `type == "attack"` 等）

#### 1.2 从“确定性模拟回放”到“随机发牌实战”的编译规则
Laplace 记录的是一次**确定性模拟**，实战中发牌、暴击星分布、补刀回合都存在随机性。编译器将 `LaplaceShareData` + Atlas 技能元数据编译为标准中间表示 **`BattlePlan`（IR）**：

1. **波次与回合切分**：
   - 每次 `type == "attack"` 结束一个 Turn；
   - 默认按顺序映射至 `Turn 1, 2, 3...`（用户可在 UI 一键标注哪几回合属于第 1/2/3 面，或根据 `quest` 波次自动推断）。
2. **技能轴精确还原与元数据增强**：
   - `svt` 存在（`0..2`）→ 从者技能 `(slot=svt, skill_idx=skill)`；
   - `svt` 缺失 → 御主礼装技能 `(master_skill_idx=skill)`；
   - 结合 Atlas Academy 返回的该技能 `functions`：
     - 若 `funcTargetType` 含 `ptOne` / `ptOneOther` → 自动标记 `needs_ally_target = True`，使用 `options.playerTarget`；
     - 若 `funcType == "changeOrder"` → 自动标记为**换人技能**，并在编译期同步追踪 `servant_slots` 站位变更；
     - 若 `options.enemyTarget` 相对上一动作发生变化 → 自动插入一条 `TargetEnemyAction(enemy_idx)`；
     - 特殊二段选择技能（如宇宙凛选色、库库尔坎选星、红A选宝具色等）由独立可扩展注册表 `special_skills.yaml` 描述选项映射，而非硬编码在主流程中。
3. **出卡轴语义化编译（解决随机发牌问题）**：
   每回合 `attacks[3]` 编译为 `CardPlan`，包含 **主策略 + 多级自动降级**：
   - **宝具槽（`isTD: true`）**：锁定对应从者的宝具，并保留它在 1/2/3 卡中的位置意图（例如“先平A后宝具”或“首卡染色”）。
   - **暴击/输出指令卡（`isTD: false, critical: true`）**：编译为“优先匹配该 `svt` + `cardType`（`1=Arts / 2=Buster / 3=Quick`）且暴击率高的卡”；实战若未发到，按以下降级链自动选牌：
     1. 同从者 + 同色卡（不限暴击率）
     2. 同从者 + 任意色卡（按暴击率与倍率排序）
     3. 其他从者高暴击 / 伤害最高卡（沿用并升级 FGO 真实倍率公式 `PLACE × COLOR × WEAK + EX + CHAIN`）
   - **普通填充卡（`isTD: false, critical: false`）**：编译为“若无强指定需求，默认优先同从者同色，否则按**不触发同从者连携（省动画/防过量鞭尸）**或**最高 NP 回收/最高伤害**自动选牌”，支持在 UI 切换模式（`省时防连携` / `最高伤害` / `优先蓝卡回NP`）。
4. **助战条件自动推导**：
   - 扫描 `onFieldSvts` 与 `backupSvts`：若存在 `supportType != "none"` 的槽位，自动生成 `AssistFilter`（目标 `svtId`、最低技能等级 `skillLvs`、被动等级 `appendLvs`、宝具等级 `tdLv`、礼装 `ceId` 与是否满破 `ceLimitBreak`）；
   - 若所有槽位均为 `"none"`（很多玩家在 Laplace 里懒得勾选助战标记），UI 会高亮提示“请点击一位从者设为助战（或选择仅礼装/任意）”，一键点击即自动生成 `AssistFilter`。

---

### 模块 2：Atlas Academy DB 按需拉取与特征缓存 (`core/atlas`)

#### 2.1 双服（JP / CN）查询路由策略
Atlas Academy API 按服务器分支提供数据（`JP` / `CN` / `NA` / `TW` / `KR`）：
- **核心端点**：
  - 从者：`GET https://api.atlasacademy.io/nice/{region}/servant/{svtId}`
  - 礼装：`GET https://api.atlasacademy.io/nice/{region}/equip/{ceId}`
  - 御主礼装：`GET https://api.atlasacademy.io/nice/{region}/MC/{mysticCodeId}`
  - 关卡：`GET https://api.atlasacademy.io/nice/{region}/quest/{questId}/{phase}`
- **路由与中文名策略**：
  - 当前设备为 **CN 服**：优先请求 `CN` 节点，拿到原生简体中文名、国服技能文本与素材；
  - 当前设备为 **JP 服**：请求 `JP` 节点获取最新完整数据与素材；同时异步尝试查询 `CN` 节点同名 ID 以补全中文显示名（若为日服独占新从者/礼装未实装国服，则回退日文名 / `?lang=en` 英文名，并允许用户自定义别名）。

#### 2.2 按需素材下载与本地缓存目录
导入一条 Chaldea 链接时，仅下载本场战斗涉及的实体（通常 3~6 名从者 + 1~3 张礼装 + 1 套御主礼装，总计几十张小图，并发下载仅需 1~2 秒），按版本缓存在本地：

```text
data/cache/
├── index.sqlite                  # 实体元数据索引、ETag、最后使用时间、别名表
└── assets/
    ├── servant/{svtId}/
    │   ├── meta.json             # 技能 functions、职阶、配卡、宝具色
    │   ├── faces/                # extraAssets.faces 全灵基(1~4) + 灵衣变体（助战头像 & UI）
    │   ├── commands/             # extraAssets.commands 全灵基 + 灵衣（战斗指令卡归属）
    │   ├── narrow/               # extraAssets.narrowFigure（编队确认界面）
    │   └── skills/               # 技能图标（UI 动作时间轴展示）
    ├── equip/{ceId}/
    │   ├── meta.json
    │   └── equipFace.png         # 助战礼装识别模板
    └── mc/{mcId}/
        ├── meta.json             # 御主技能目标类型 / 换人判定
        └── skills/               # 御主技能图标
```

#### 2.3 静态通用 UI 素材最小集 (`assets/ui/{jp,cn}/`)
不再打包任何从者/礼装素材，本地只维护几十 KB 的通用框架 UI 模板：
- 战斗阶段标志：`attack`、`back`、`next`、`battle_finish`、`connecting`、`reconnect`
- 助战与编队控件：`list_update`、`scrollbar`、`full_equip_star`、`friend_badge`、`start_quest`
- 战斗内状态图标：`buster/arts/quick`、`weak/resist`、`skill_cd/seal`、`bond_max`
- 体力与苹果：`ap_recovery`、金/银/铜/蓝/彩苹果图标

---

### 模块 3：设备连接、高速截屏与坐标适配 (`core/device`)

#### 3.1 `DeviceDriver` 抽象层与主力实现
参考 BBchannel 的“截屏与触控解耦”思想，定义统一接口 `DeviceDriver`，首发专注打磨通用性最强的 **ADB 体系**：
- **截屏通道（按速度优先级自动降级）**：
  1. **DroidCast**（首选）：自动检测/安装 `DroidCast.apk`，通过 `adb forward` 启动本地 HTTP 帧服务，单帧获取延迟约 25~60ms，兼容雷电、蓝叠、MuMu、夜神及安卓真机；
  2. **`adb exec-out screencap`**（零安装兜底）：无需安装任何 APK，适合受限设备快速调试。
- **触控通道**：
  1. **MaaTouch / MiniTouch**（首选）：通过 ADB 守护进程注入多点触控事件，支持平滑滑动（助战翻页无惯性过冲）且点击延迟 < 15ms；
  2. **`adb shell input`**（零依赖兜底）。
- **扩展预留**：`DeviceDriver` 接口保持纯净，后续如需增加 MuMu 12 IPC / 雷电 IPC 只需新增驱动类，零改动上层业务。

#### 3.2 配置化的非 16:9 坐标与 ROI 映射 (`layouts/jp.yaml`, `layouts/cn.yaml`)
借鉴 BBchannel `FGOdevice.getOffset` 的成功经验（以 `1920×1080` 为设计基准，区分左锚点、右锚点、居中锚点、宽屏黑边/刘海屏自适应），但**将所有坐标点与识别区域抽离为声明式 YAML 文件**，按 `JP` / `CN` 分开维护：

```yaml
# 示例：layouts/jp.yaml 片段
base_resolution: [1920, 1080]
anchors:
  attack_btn:    { pos: [1705, 905], anchor: bottom_right }
  skill_slots:   { rects: [...],     anchor: bottom_center }
  np_gauges:     { rects: [...],     anchor: bottom_center }
  command_cards: { rects: [...],     anchor: center }
  wave_indicator:{ rect: [1310, 15, 1410, 60], anchor: top_right }
```

#### 3.3 全局守护中间件（Watchdog）
独立于战斗逻辑，挂载在截屏/等待周期中：
- **网络异常**：检测到 `connecting` / `reconnect` 自动点击重试并延长当前步骤超时计时；
- **卡死检测**：连续 $N$ 秒帧差分（MSE / `TM_SQDIFF_NORMED`）低于阈值 → 保存前后帧快照到 `logs/stuck/` → 可选强杀并重启 FGO（通过 `adb shell am force-stop` + `am start` 对应 JP/CN 包名）；
- **闪退检测**：`adb shell dumpsys activity top` 监测顶层包名，闪退后自动重启并恢复战斗中断提示。

---

### 模块 4：混合视觉识别与事件驱动战斗引擎 (`core/vision`, `core/engine`)

#### 4.1 识别策略全面升级
1. **指令卡从者归属（窄池高精度识别）**：
   - 每回合只需要在 **当前场上 3 名从者** 的 `commands/`（或 `faces/`）缓存模板中做 3 选 1 匹配（配合助战角标检测处理“双光狐/双C呆”同名从者区分），并用线程池并行处理 5 张卡。
2. **数值识别（NP / 暴击星率 / 面数 / 助战技能等级）**：
   - 优先使用轻量数字识别管线（预处理二值化 + 字符分割 + 轻量 ONNX 分类模型 / 精调模板双校验），显著降低对字体微调和分辨率缩放的敏感度；
   - 面数识别保留 BBchannel 的**帧对比降级机制**（若数字被任务提示条短暂遮挡，通过比对上一回合波次 ROI 是否变化推断是否切面）。
3. **实时调试叠加层（Debug Overlay）**：
   - 所有识别器输出统一的 `DetectionBox(label, rect, score, extra)`，后端按需绘制在实时预览流上推送前端，肉眼即可验证“为什么选了这张卡 / 为什么没认出助战”。

#### 4.2 5 阶段事件驱动状态机 (`BattleEngine`)

```mermaid
stateDiagram-v2
    [*] --> DetectStage: 启动 / 断点续刷
    DetectStage --> SelectAssist: 助战界面
    DetectStage --> ConfirmTeam: 编队界面
    DetectStage --> WaitBattle: 加载界面
    DetectStage --> BattleTurn: 战斗界面

    SelectAssist --> ConfirmTeam: 命中目标助战
    SelectAssist --> SelectAssist: 翻页 / 刷新列表

    ConfirmTeam --> WaitBattle: 校验编队通过 -> 出击
    WaitBattle --> BattleTurn: 检测到 Attack 稳定帧

    BattleTurn --> CastSkills: 读取面数 & 技能CD & NP
    CastSkills --> SelectCards: 技能释放完毕 -> 点 Attack
    SelectCards --> WaitTurnEnd: 识别5卡 -> 按策略出卡
    WaitTurnEnd --> BattleTurn: 出现下一回合 Attack
    WaitTurnEnd --> Settlement: 检测到结算界面

    Settlement --> EatApple: 连续出击 & AP不足
    EatApple --> SelectAssist: 补体成功
    Settlement --> SelectAssist: 连续出击 & AP充足
    Settlement --> [*]: 达目标次数 / 掉落达标 / 满羁绊停止
```

- **稳定帧机制取代死等 `sleep`**：等待页面切换（如选卡动画、释放技能后恢复、宝具动画结束）采用高频轻检测 + 连续 2 帧一致判定，在保证不点空的前提下压缩单局周回时间。
- **结构化可观测性**：每局记录 `RunRecord`（耗时、每回合实际释放技能与选卡、是否触发降级补刀、掉落统计），出错时自动保存最近 5 帧截图与状态上下文便于排障。

---

## 四、独立桌面 UI 交互设计 (`frontend/`)

视觉风格采用 **深色迦勒底终端风**（深海蓝灰背景 `#0B1020`、卡片微玻璃质感、Buster 红 / Arts 蓝 / Quick 绿语义徽章），自定义无边框标题栏，左侧窄导航切换 4 个核心页面：

1. **作战室（Chaldea 导入与剧本工作台）**
   - 顶部一键粘贴 Chaldea 分享链接输入框 + “解析并拉取 Atlas 素材”按钮；
   - **队伍卡片区**：6 人编队网格，自动显示从者立绘、礼装缩略图、技能/宝具等级、御主礼装；点击任意槽位可切换“设为助战”并配置筛选门槛；
   - **可视化回合时间轴**：按 `Turn 1 / Turn 2 / Turn 3` 分组卡片展示每一步技能图标（带目标指向箭头）与出卡组合（宝具/色卡/暴击徽章），支持点击任意回合微调降级策略、断连携开关、或追加补刀兜底规则；
   - 支持本地保存为多套剧本预设（JSON），随时一键切换。
2. **监控台（刷本运行与实时调试）**
   - 左侧：启停控制、目标次数、当前进度、苹果策略（金/银/铜/蓝/彩 + 顺延开关）、满羁绊/目标掉落停机开关；
   - 中间：实时设备画面流 + 一键开启 **识别框叠加模式（ROI / 置信度可视化）**；
   - 右侧：结构化实时事件流日志 + 周回统计（平均单局耗时、已完成次数、预计剩余时间）。
3. **设备中心（ADB / DroidCast 管理）**
   - 一键扫描已连接的模拟器/真机、手动添加端口、服务器选择（`JP` / `CN`）；
   - 连接自检面板（自动检测分辨率、DPI、屏幕旋转、DroidCast 截屏帧率与延迟、一键测试截图）。
4. **资料缓存管理（Atlas Cache）**
   - 查看已按需缓存的从者/礼装列表、磁盘占用、强制刷新单个从者素材（例如新灵衣实装时）、配置代理（国内直连 `atlasacademy.io` 较慢时可配本地 HTTP/SOCKS 代理）。

---

## 五、项目目录规划 (`d:\GPTWorkspace`)

```text
d:\GPTWorkspace/
├── pyproject.toml                # Python 3.12 依赖管理 (uv / pip)
├── main.py                       # 桌面端入口：启动 FastAPI + pywebview 窗口
├── backend/
│   ├── api/                      # REST 路由 + WebSocket 实时推流
│   ├── core/
│   │   ├── laplace/              # Chaldea 链接解码器 & 实战策略编译器 & IR Schema
│   │   ├── atlas/                # Atlas Academy 异步客户端、SQLite 索引、素材缓存
│   │   ├── device/               # DeviceDriver 抽象、ADB、DroidCast、MaaTouch、坐标映射
│   │   ├── vision/               # 模板/pHash/颜色/数字识别引擎 & 调试叠加绘制
│   │   └── engine/               # 5 阶段刷本状态机、选卡评分器、Watchdog 恢复
│   ├── layouts/                  # jp.yaml / cn.yaml 锚点与 ROI 配置、special_skills.yaml
│   └── assets/ui/                # 极少量通用静态 UI 模板 (jp / cn)
├── frontend/                     # React + Vite + TypeScript + Tailwind + shadcn/ui
│   ├── src/
│   │   ├── pages/                # Workbench / Monitor / Devices / Cache
│   │   ├── components/           # 编队卡片、回合时间轴、实时画面叠加组件
│   │   └── stores/               # Zustand 全局状态 + WS 客户端
└── tests/                        # 单元测试（含真实 Chaldea 链接解码与编译测试）
```

---

## 六、分阶段实施路线图

- **阶段 1（M1）：核心数据链路闭环**
  - 初始化工程骨架（`pyproject.toml` + 目录结构）；
  - 实现 `core/laplace`（解码 + 编译器）与 `core/atlas`（CN/JP 按需拉取、缓存、技能元数据推导、代理支持）；
  - 用你提供的真实 Chaldea 链接跑通完整端到端测试：链接 → `BattlePlan` → 拉取 3 名从者、2 张礼装、阿特拉斯院制服的元数据与图片。
- **阶段 2（M2）：现代桌面端 UI 与作战室闭环**
  - 搭建 React + Vite + Tailwind 前端与 FastAPI 接口，接入 `pywebview` 独立窗口；
  - 完成“作战室”全功能：粘贴 Chaldea 链接 → 可视化编队卡片与 Turn 1~3 时间轴 → 策略微调与剧本持久化。
- **阶段 3（M3）：ADB / DroidCast 驱动与视觉识别调试闭环**
  - 实现 `core/device`（ADB 自动发现、DroidCast 截屏、MaaTouch/ADB 触控、非 16:9 坐标映射）与 `jp.yaml` / `cn.yaml`；
  - 实现 `core/vision` 窄池指令卡/助战/NP 识别，并在 UI 监控台接入“实时画面 + 识别框叠加”供实机联调校准。
- **阶段 4（M4）：5 阶段刷本状态机与完整周回闭环**
  - 落地助战筛选、编队确认、回合技能/出卡执行、结算/吃苹果/满羁绊/掉落停机、断网/卡死/闪退恢复；
  - 实机测试并输出 Windows 打包脚本。

---

> [!IMPORTANT]
> 请审阅以上架构与模块规范，若有需要调整的地方（例如代理需求、是否需要预留 MuMu IPC、UI 交互细节、或想调整阶段优先级）请直接告诉我；确认无误后我们立即开始 **阶段 1（M1）** 的编码落地！
