# LaplacePilot 羁绊计算与礼装自动筛选流程技术交接文档

> **适用版本**：`v0.1.26+`（含冠位戴冠战 P0+P1+P2 全自动配队与冠位三礼装闭环）  
> **文档目标**：完整说明「自动最优羁绊礼装」功能的数据源、视觉识别、游戏内筛选器控制、联合形态 + 冠位三礼装弹窗全自动配装求解算法、API/前端联动与实机避坑约束，供后续会话直接承接延伸开发。

---

## 1. 功能定位与架构总览

本功能允许玩家在自动配队时勾选任意非助战槽位交由系统接管，系统会在**真实设备/模拟器上实时检视全队从者与玩家礼装 Box**，在严格遵守 **剩余可用 COST 上限**、**未占用礼装池**、**满绊剔除** 和 **前排/指定位 ATK 优先** 的前提下，自动计算全局羁绊收益最大化的礼装组合并逐槽装入队伍。

### 端到端流程图

```mermaid
flowchart TD
    A[编队确认页<br/>Team Confirmation] --> B[阶段0: パーティ編集<br/>一键解除全队概念礼装]
    B --> C[阶段1: 检视全队 6 槽<br/>剧本从者 + 空位蹭羁绊从者识别]
    C --> C1[本地头像缓存命中 ~5ms<br/>未命中则长按进详情页 OCR]
    C1 --> C2[按需拉取并缓存 nice_servant<br/>获取全再临阶段 + 灵衣特性]
    C2 --> D[阶段2: 进入礼装 Box<br/>筛选器勾选 5★(+4★) + 絆アップ]
    D --> E[阶段3: 翻页扫描玩家 Box<br/>128×128 box_face 匹配 + 满破判定]
    E --> F[阶段4: OCR 读取 TOTAL COST<br/>计算羁绊礼装可用 COST 预算]
    F --> G[阶段5: 联合形态 2D 背包 DP 求解<br/>最大化总羁绊 + ATK 槽位分配 + 形态提示]
    G --> H[阶段6: 保持筛选器逐槽装备<br/>COST 溢出自动降预算重算 → 決定保存]
    H --> I{post_sync_action}
    I -->|stop_and_notify| J[停在编队确认页并弹窗<br/>展示配装结果 + 形态调整提示]
    I -->|start_battle| K[终态复核后直接进入自动刷本]
```

### 核心代码索引

| 模块 | 文件路径 | 核心职责 |
| :--- | :--- | :--- |
| **羁绊目录 & 求解器** | `backend/core/engine/bond_ce.py` | 常驻羁绊礼装目录解析、从者特性与多形态提取、DNF 特性匹配、联合形态 2D 背包 DP 求解、ATK 槽位分配 |
| **自动配队 & Box 筛选** | `backend/core/engine/team_builder.py` | `TeamVision`（界面/筛选器/礼装方图/详情页/COST 识别）与 `TeamFormationBuilder`（一键清礼装、空位识别、筛选扫描、逐槽装备与复核） |
| **Atlas 数据同步** | `backend/core/atlas/service.py`、`backend/core/atlas/client.py`、`backend/core/atlas/analyzer.py` | 拉取 `nice_equip.json`、`basic_servant.json`、`nice/{region}/servant/{id}`、下载 `equip_face`（`150×68`）与 `box_face`（`128×128`） |
| **离线 OCR 引擎** | `backend/core/vision/ocr.py` | `LocalOcrEngine`（RapidOCR ONNXRuntime）、`TOTAL COST` 与槽位 `COST 16+12` 预处理解析、从者名模糊匹配 |
| **基准坐标与 ROI** | `backend/layouts/jp.yaml`、`backend/layouts/cn.yaml` | `team_total_cost`、`box_total_cost`、`box_filter_*`、`ce_box_grid` 等 `1920×1080` 锚点坐标 |
| **API 与状态管理** | `backend/api/app.py`、`backend/api/state.py`、`backend/core/laplace/models.py` | `AutoTeamConfig` 持久化、`/api/engine/bond-ce/preview` 理论最优预览、`TeamFormationBuilder` 生命周期与 WebSocket 广播 |
| **前端配置与展示** | `frontend/src/components/AutoTeamPanel.tsx`、`frontend/src/types/api.ts` | 槽位勾选（替换/满绊/ATK 优先）、4★开关、基础羁绊输入、理论/实测结果卡片与琥珀色形态调整提示 |
| **自动化测试** | `tests/test_bond_ce.py`、`tests/test_team_builder.py` | 礼装解析、特性纠偏、联合形态互斥/提示、筛选器防误点、详情页加载等待、一键清礼装防解散单测 |

---

## 2. 数据层与本地缓存契约

所有运行时数据均落在 `data/cache/`（严格不入库、不打入发布包），通过 Schema 版本号控制平滑升级：

### 2.1 常驻羁绊礼装目录（`bond_ce_catalog_{jp,cn}.json`）
- **当前版本**：`BOND_CE_CATALOG_SCHEMA_VERSION = 2`（低于该版本时自动触发一次刷新）。
- **来源**：Atlas Academy `export/{region}/nice_equip.json`，筛出 `rarity in (4, 5)`、含 `funcType == "servantFriendshipUp"` 且无 `EventId`（排除限时活动礼装）的常驻礼装（日服当前共 **60 张**：22 张 5★ + 38 张 4★）。
- **内置兜底**：`BUILTIN_BOND_CE_SPECS` 内置常用 5★/4★ 羁绊礼装元数据及中文译名，离线时可降级使用。
- **双图源资产**（`backend/core/atlas/analyzer.py` → `extract_equip_assets`）：
  - `category="equip_face"`（`extraAssets.equipFace.equip`，`150×68`）：仅用于编队页横幅槽位复核。
  - `category="box_face"`（`extraAssets.faces.equip`，`128×128`）：**礼装 Box 扫描与选卡的唯一主力模板**（与游戏内礼装列表网格图源一致）。

### 2.2 全从者目录（`servant_directory_{jp,cn}.json`）
- **当前版本**：`SERVANT_DIRECTORY_SCHEMA_VERSION = 3`（TTL 7 天，低于 v3 自动刷新）。
- **用途**：供空位蹭羁绊从者做 OCR 名称反查（含真名解放别名表 `SERVANT_TRUE_NAME_ALIASES`）、保留真实灵衣名称字典 `costume_names`（仅收集 `costumeCollectionNo > 0` 的真实灵衣），以及离线时的特性兜底。
- **追增特性补全**：因 `basic_servant.json` 缺少 `traitAdd`，目录构建时额外调用 `basic/{region}/servant/search?trait={tid}` 补全 `SUPPLEMENTAL_TRAIT_ADD_IDS = (2821 兽科, 2654 活在当下, 2883 FSN)`。

### 2.3 空位从者按需权威元数据（`index.sqlite`）
- 剧本内指定的从者在导入 Chaldea 链接时已缓存完整 `nice/{region}/servant/{svt_id}`。
- 空位蹭羁绊从者识别出 `svt_id` 后，`TeamFormationBuilder._hydrate_empty_slot_profile()` 会调用 `AtlasService.ensure_servant_meta()` 按需拉取并永久缓存其 `nice/{region}/servant/{svt_id}`（每名约 15 KB）。
- **设计目的**：消除 `basic_servant.json` 缺少 `ascensionAdd.individuality` 与 `search?trait=2821` 混入灵衣限定兽科的 14 人边界误差，使**全队 5 名从者 100% 统一走 `nice_servant` 权威特性与多形态解析**。

### 2.4 空位从者头像自学习缓存
- 路径：`data/cache/team_portraits/{jp,cn}/svt_{svt_id}.png`（归一化 `118×155` 队内头像裁剪）。
- 首次识别空位新从者需长按进详情页 OCR，识别成功后自动保存队内当前再临/灵衣立绘切片；后续再遇同一从者约 **5 ms 零点击直接命中**。

---

## 3. 实机执行与视觉识别流水线

### 阶段 0：配装前一键清零全队概念礼装
- 入口：`TeamFormationBuilder._clear_all_party_ces()`。
- **背景**：若原队伍已佩戴部分礼装，礼装 Box 会出现半透明「装備中」遮罩，既干扰识图，又可能在新旧交替瞬间触发临时 `TOTAL COST` 溢出。
- **流程**：
  1. `TeamVision.detect_party_edit_button()` 通过 OCR + 紫红色按钮轮廓自动兼容「已保存编队确认页 `x≈561`」与「改过从者后的未保存编队页 `x≈518`」两种位置。
  2. 打开「パーティ編集」弹窗后等待缩放动画稳定，点击 `detect_party_edit_clear_ces_button()` 定位的「パーティの概念礼装をすべて解除」（严格排除含 `解散` 的按钮）；若首击被动画吞掉导致弹窗未切换，1.2s 后自动重试一次。
  3. 检测到「概念礼装選択解除」二次确认框（同样带硬性 `解散` 拦截守卫）后点击「決定」返回编队页，将 `all_party_ces_cleared = True` 传递给羁绊配装阶段。
  4. 若任一步未识别到预期弹窗，通过 `_dismiss_party_modal()` 多级定位 `キャンセル`（同时兼容二次确认框 `(664, 900)` 与父级菜单 `(960, 849)`）彻底关净弹窗，再安全降级为逐槽替换模式。

### 阶段 1：全队从者检视（剧本从者 + 空位蹭羁绊从者）
- 遍历 `slot 0..5`（跳过助战位）：
  - 剧本指定槽位：直接读取 `AtlasCacheStore` 中的 `nice_servant`。
  - 剧本留空但游戏内已上阵从者（`battle_vision.is_team_slot_loaded()` 为真）：
    - 若用户勾选了该槽「满绊不计收益」，则跳过计分；
    - 否则先用 `identify_live_empty_slot_servant()` 查本地头像缓存与已缓存从者模板；
    - 未命中则执行 `_inspect_empty_slot_via_detail()`：长按该槽位打开从者详情页 → `_wait_servant_detail_ready()` 优先检测左上角 `閉じる` 图标并等待右下角 `Loading/Connecting` 消失 → 提取右上角带黑描边的白字姓名条与职阶/COST 条（细长条统一上下补 `+80px` 暗边避免 DBNet 漏检短名如 `リリス`） → 反查全从者目录 → 保存学习头像 → `_close_servant_detail_to_team()` 仅点左上角关闭 `(60, 62)`（最多重试 3 次，绝不点 `box_back_btn (135, 64)` 避免误触圣肖像全屏放大） → 若误进从者列表则识别 `box_filter.png` / 标题后安全退回。
    - 识别到 `svt_id` 后调用 `_hydrate_empty_slot_profile()` 补齐 `nice_servant`。

### 阶段 2：游戏内礼装筛选器控制
- 入口：`TeamFormationBuilder._apply_bond_ce_box_filter()`。
- **流程**：
  1. 点击首个目标槽位礼装进入礼装 Box，打开筛选器弹窗，点击「初期設定に戻す / 重置」并拉回顶部。
  2. **星级勾选**：根据 `bond_include_4star` 选择 `[5]` 或 `[5, 4]`。
     - 通过 `find_filter_rarity_button()`（OCR 或顶部固定坐标）定位后，用 `is_filter_button_blue()` + `is_filter_button_toggled_from_blue()` 验证按钮从蓝底切为橙金色选中态，**绝不二次盲点导致反选取消**。
  3. **羁绊词条勾选**：直接拖滚动条到筛选器最底部，再逐页向上扫描 `find_ce_filter_bond_target()`：
     - 兼容 PP-OCR 常见误读（如 `絆アップ` 误识为 `件アップ`，并结合邻近锚点如 `魔術礼装EXP` 消歧，同时合并两行换行按钮文字防止碎片误命中）。
     - **关键实机细节**：FGO 礼装筛选器的「効果」区是 `[☐] 絆アップ` 复选框结构，点击文字本身无效！代码通过 `find_filter_checkbox_left_of_rect()` 定位文字左侧小方框点击，并通过点击前后方框区域像素差异校验确认勾选生效，最后点击「決定」。
  4. **筛选器保持不退化**：全清礼装后不再对空槽做无意义的卸下操作；后续逐槽装备 `_pick_ce_by_id_for_slot()` 优先复用当前已开启的 `5★+絆アップ` 筛选器，仅在筛选器意外失效时重套羁绊筛选，不再回退慢速全量 `最大進化済み` 扫描。

### 阶段 3：礼装 Box 扫描与满破判定
- 入口：`TeamFormationBuilder._scan_owned_bond_ces_in_box()` + `TeamVision.scan_bond_ces_on_page()`。
- **模板裁剪（关键经验）**：
  - 使用 `128×128` `box_face` 时，`_build_ce_box_crops()` 裁取 **`[y=0.22..0.54, x=0.14..0.88]`** 的干净卡面带——严格避开顶部 `NEW! Lv.100/100` 角标与底部 `COST 12 / 4 颗突破菱形 / ★★★★★` 叠加层。
  - 多尺度按 6 列大图 `1.85` 优先（其次 `1.65 / 2.00 / 1.45 / 1.30 / 1.0`），同时做 `TM_CCOEFF_NORMED` 相关性 + BGR 颜色 MAE 校验 + 全局跨礼装空间 NMS（单张物理卡片最多归属 1 张礼装）。
- **满破判定（`_check_ce_mlb_status()`）**：
  - 检测卡片右下第 4 颗突破菱形区域（`x=78%..97%, y=62%..79%`）的亮黄绿色 HSV 像素。
  - 若卡片位于当前页底行且被裁剪（`card_y1 + 0.77 * card_h > frame_h - 4`），明确返回 `None`（不确定），翻到下一页完整露出后再覆写为准确满破状态，彻底消除“底行半截卡被当成额外非满破副本”的重复计数 Bug。
- **翻页终止条件**：必须连续检测到网格视觉签名 `is_grid_unchanged()` 为真才停止翻页，不因滚动条提前贴底而漏扫末页。

### 阶段 4：实机 `TOTAL COST` 读取
- ROI 坐标（`backend/layouts/{jp,cn}.yaml`）：
  - 编队页 `team_total_cost: [1355, 992, 1625, 1076]`（严格排除左侧自动苹果/茶壶 `OFF` 与 `残りX日` 文字）。
  - 礼装 Box `box_total_cost: [345, 145, 705, 235]`。
- 解析策略（`LocalOcrEngine.read_cost_fraction()`）：
  1. 优先用 `_preprocess_cost_roi()` 提取高对比白字/红字前景并反转加 `40px` 纯白留白，走 `read_line()` 单行高速识别（约 5ms，避免 DBNet 把 `115/115` 劈成 `11` + `5/115`）；
  2. 兜底走 `read_boxes()` 并按同行从左到右无缝拼接再匹配 `(\d{1,3})\s*/\s*(\d{2,3})`；
  3. 若进 Box 淡入首帧未读到，在筛选器生效后静止的 Box 画面上补读一次 `read_total_cost(..., on_box_screen=True)`。
- 可用预算计算：`available_budget = (max_cost - cur_cost) + releasable_ce_cost`（全清礼装后 `releasable_ce_cost = 0`，避免对空槽 `COST 3+0` 误读）。

---

## 4. 羁绊收益与联合形态最优求解算法

全部逻辑集中在 `backend/core/engine/bond_ce.py`：

### 4.1 特性提取与多形态建模
- **`extract_servant_trait_ids(meta, limit_count)`**：
  1. 优先取 `ascensionAdd.individuality.ascension[str(limit_count)]`（Atlas 中它是该阶段的完整替换表），若为空则取基础 `traits`；
  2. 叠加永久追增特性 `traitAdd`（仅 `eventId == 0` 且 `limitCount in (-1, limit_count)`）；
  3. 职阶防御性补全（`CLASS_NAME_TO_TRAIT_IDS`）；
  4. 灵衣兜底：**严格校验 `int(v.get("costumeCollectionNo") or 0) > 0`** 才加 `2780（持有灵衣）`（普通 1/2/3 破模型 `costumeCollectionNo == 0` 绝不误标）。
- **`extract_servant_bond_forms(meta, default_limit_count, costume_names)`**：
  - 提取该从者全部**物理可切换战斗形象**：默认再临阶段（排第 1，`is_default=True`）、其余再临阶段（`0=第1阶段`, `1/2=第2阶段`, `3=第3阶段`，相同特性自动合并文案如 `第1~2阶段`）、以及 `ascensionAdd.individuality.costume` 中的全部灵衣形态（`is_costume=True`，带真实灵衣名如 `穿戴灵衣「刺し穿つバニー」`）。
  - 全量 481 名日服从者核验结果：459 人仅 1 套羁绊形态，仅 22 人有 2~3 套形态。

### 4.2 礼装条件匹配（DNF：析取范式）
- `BondCeEffect.trait_groups: tuple[tuple[int, ...], ...]` 表示 **OR of ANDs**：
  - `()`：全队通用；
  - `((300, 303),)`：需同时满足 秩序 **AND** 善（如「检查报告」）；
  - `((304,), (203,))`：满足 恶 **OR** 星之力 之一即可（如「异星之神」）；
  - `((301, 2858), (2801200,))`：(混沌 **AND** 七骑) **OR** 所罗门(Pretender)（如「迦勒底之人」）。
- 单卡边际羁绊收益：
  $$\text{gain}(c) = k \times \left(\text{base\_bond} \times \frac{\text{rate\_permille}}{1000} + \text{add\_flat}\right)$$
  其中 $k$ 为当前具体形态下命中条件的非助战、非满绊在场从者人数。

### 4.3 联合形态与冠位 0 COST 奖励槽精确求解（`optimize_bond_ces()`）
1. **形态投影去重**：将每位计分从者的 `forms` 投影到当前目录所有礼装实际引用到的 `relevant_tids` 上去重（绝大多数从者直接坍缩为 1 个默认形态）。
2. **合法形态笛卡尔积枚举**：对队伍中各从者的具体战斗形态做笛卡尔积（上限 64 组，实战中通常为 1~4 组），确保**每个从者同场只处于唯一一种真实战斗形象**，从数学上根绝“美游同时吃善与恶”这类互斥重算 Bug。
3. **单组 3D 0/1 背包动态规划（支持戴冠战 0 COST 冠位奖励槽）**：
   - 状态 `dp[k_norm][k_free][cost] = (gain_milli, atk_tier_sum, atk_max_sum, -norm_cost_sum)`，约束普通槽选卡数 $k_{\text{norm}} \le |\text{target\_slots}|$、冠位奖励槽选卡数 $k_{\text{free}} \le |\text{grand\_reward\_slots}|$ 且普通槽总 COST $\le \text{available\_cost\_budget}$；冠位奖励槽（`slot_kind="grand_reward"`, `cost_free=True`）不消耗队伍 COST 且全额享受 ATK/HP 与羁绊加成。
   - 同时支持 `blacklisted_ce_ids`（用户显式保护/排除礼装，无论持有几张均不选用）与 `excluded_ce_ids`（非替换槽及未优化冠位已占用副本扣减）。
   - 自动精准权衡百分比礼装（5★ 12 COST）、固定 +50 肖像礼装（4★ 5 COST）以及 0 COST 冠位奖励槽的全局组合。
4. **跨形态全局比较键**：
   ```python
   global_rank = (
       gain_milli,         # 1. 总羁绊收益最大（最高优先级）
       -costume_switches,  # 2. 平局不要求穿戴灵衣
       -asc_switches,      # 3. 平局优先保持默认第3阶段，不无谓打扰玩家
       atk_tier_sum,       # 4. 纯ATK(2) > 双维ATK(1) > 纯HP(0)
       atk_max_sum,        # 5. ATK 满级数值更高
       -norm_cost_sum,     # 6. 同收益同 ATK 时更省普通槽 COST
   )
   ```
5. **COST 可行 ATK 槽位分配**：在保持普通槽总 COST $\le \text{available\_cost\_budget}$ 的所有合法 `(free_subset, norm_subset)` 划分中，按 `(是否用户指定 ATK 优先位, 是否前排 0..2, 冠位奖励槽优先, 槽位号)` 联合优化 ATK 分配（例如优先将 12 COST 纯 ATK 2000 礼装放入冠位 0 COST 奖励槽，同时将轻 COST 礼装留给普通槽）。
6. **冠位戴冠战 P0+P1+P2 实机全自动配队与三礼装弹窗协议（[team_builder.py](../backend/core/engine/team_builder.py)、[compiler.py](../backend/core/laplace/compiler.py)）**：
   - **助战位固定 1 号位自动归一化**：FGO 冠位戴冠战强制将 `+SUPPORT` 锁定在左起第 1 位（Slot 0）；`LaplaceCompiler.compile()` 及启动接口内置 `normalize_grand_duel_support_slot()`，在导入或启动助战位于 2/3 号位的戴冠战作业时自动对调 `Slot 0 ↔ 助战位`，并原子重映射全部技能、友方目标、换人前排位与选卡/优先级槽位。
   - **冠位从者安全避让（Grand Safe Relocation）**：实机检出本账号自出冠位（`verify_team_grand()`）占用剧本要求上阵其他从者的槽位时，`build_team_sync_plan()` 在选人前自动通过「配置変更」把自出冠位挪至非剧本后排空位（优先空槽，其次最右后排），确保绝不尝试在从者 Box 强行覆盖必选冠位；若账户冠位与剧本 `is_grand` 槽位不同，自动将 0 COST 冠位奖励槽优化重绑定到实机冠位槽。
   - **冠位三礼装弹窗全自动操作（P2）**：
     - 标定 `概念礼装選択` 弹窗三张静态礼装卡 ROI（`grand_ce_{normal,bond,reward}_card`）与点击点（`normal (586, 465)` / `bond (960, 465)` / `reward (1335, 465)`、`キャンセル (661, 845)`、`決定 (1260, 845)`）；
     - 优先使用 `_inspect_grand_slot_via_modal()`（约 0.6s 一次读清三槽当前礼装与满破态，无弹窗时降级至约 7s 轮播采样 `_sample_grand_slot_ces()`）；
     - `_pick_grand_sub_ce_by_id()` 支持自动操作冠位「通常礼装 / 絆礼装 / 報酬アップ礼装」三类子界面（含子 Box 筛选、翻页、转移确认、返回三槽弹窗并点击 `決定` 提交写回 `冠位編成`）；
     - 支持在 UI 中同时勾选冠位「奖励 0C」与「通常」双羁绊，并由 `_sync_optimal_bond_ces()` 自动完成全部普通槽与冠位奖励槽（0 COST）的配装与终态复核。
   - **冠位零误伤保护与 `装備中` 补扫**：含自出冠位时自动跳过「一键解除全队礼装」以保护 `冠位編成`；跳过全清后自动将编队页/冠位弹窗识别到的队内目标槽羁绊礼装补充并入 `owned_ces`，同时支持未遮挡上半带（`y=0.16..0.38`）匹配兜底；未参与替换的固定冠位礼装严格启用 `exclude_in_party=True` + `allow_steal_confirm=False`，拒绝扒走固定礼装。
7. **形态调整提示生成（`form_hints`）**：仅当获胜形态中某从者非默认形态且确实带来了 `extra_bond_gain > 0` 时，记录 `slot / svt_id / name / recommended_form / is_costume / triggered_ces / extra_bond_gain`，同步透出到：
   - 前端预览与实测卡片（琥珀色提示框）；
   - 实时监控日志（`⚠️ 形态调整提示`）；
   - 配队完成弹窗（`alert_detail`，灵衣场景额外注明「若未解锁该灵衣则加成不生效」）。

---

## 5. 配置项与前后端接口契约

### 5.1 剧本持久化配置（`AutoTeamConfig` / `TeamSyncConfig`）
- `auto_bond_ce: bool`：是否开启自动最优羁绊礼装。
- `bond_ce_slots: list[int]`：允许自动替换羁绊礼装的通常礼装槽位列表（`0..5`，不含助战位，可叠加勾选冠位槽实现双羁绊）。
- `bond_grand_reward_slots: list[int]`：纳入 0 COST 联合求解并自动装备的自出冠位「奖励提升槽（報酬アップ枠）」列表（`0..5`）。
- `bond_full_slots: list[int]`：标记为已满绊、不计入羁绊收益的槽位列表。
- `bond_atk_priority_slots: list[int]`：用户显式指定优先分配高 ATK 礼装的槽位列表。
- `bond_excluded_ce_ids: list[int]`：用户排除/保护的礼装 ID 列表（不自动分配或占用，如挂好友的午茶）。
- `bond_prefer_frontline_atk: bool`：前排槽位（`0..2`）是否自动优先于后排拿高 ATK 礼装。
- `bond_include_4star: bool`：是否将 4★ 羁绊礼装（+50 肖像 / 5 COST、FSN +10%、英灵极点 +2%）纳入筛选与求解。
- `bond_base_points: int | None`：手动覆盖关卡基础羁绊（留空时依次取 `plan.quest.bond` → 缓存关卡数据 → 默认 `1318`）。
- `post_sync_action: "stop_and_notify" | "start_battle"`：配队复核完成后的动作（停机弹窗通知 vs 直接开刷）。

### 5.2 预览与运行接口
- `POST /api/engine/bond-ce/preview`：基于剧本缓存与理想满破池快速预览理论最优配装（返回 `BondOptimizationResult`，含 `assignments / counted_servants / form_hints / warnings`）。
- `POST /api/engine/team-sync/start`：启动 `TeamFormationBuilder`，通过 WebSocket 持续广播 `team_sync_status`（携带实测 `bond_optimization`）与 `alert`（完成弹窗或异常停机弹窗）。

---

## 6. 实机踩坑与不可破坏的工程红线

后续扩展功能时，**务必保留**以下经真实模拟器反复验证过的硬性约束：

1. **绝不用 `equip_face`（150×68）替代 `box_face`（128×128）扫礼装 Box**：前者对 `来自ＮＦＦ的爱` 等卡仅 `0.785`，后者配合 `[y=0.22..0.54, x=0.14..0.88]` 干净带可达 `0.92~0.98`。
2. **绝不直接点「効果」区筛选文字本身**：FGO 的 `[☐] 絆アップ` 必须点左侧复选框并校验像素变化；星级按钮必须确认蓝→橙金变化且禁止对已变色按钮重试二次点击。
3. **绝不把 `basic_servant.json` 的 `costume.id > 0` 当灵衣**：必须用 `costumeCollectionNo > 0`，否则全游戏 334 名从者会被误打 `2780（持有灵衣）`。
4. **从者详情页返回绝不点 `box_back_btn (135, 64)`**：该坐标在详情页会点到左侧圣肖像触发全屏放大，必须固定点左上角 `閉じる (60, 62)`。
5. **RapidOCR 细长文字条必须上下补留白**：从者详情页姓名条/职阶条（`+80px` 暗边）和 `TOTAL COST`（`+40px` 纯白边）缺留白会大幅触发 DBNet 漏检或数字拆行；同时 `read_line()` 需兼容 `rapidocr-onnxruntime` 返回的 2 元组和 3 元组。
6. **一键清礼装必须保留 `解散` 硬性拦截与多级 `キャンセル` 退出**：FGO 弹窗弹出时编队页底部的 `クエスト開始` 依然可见，不能仅靠 `is_stage("team")` 认为弹窗已关闭。

---

## 7. 后续延伸功能的推荐切入点

供下一会话规划延伸功能时直接对接：

1. **按「满绊距离 / 目标羁绊」自动换后排蹭羁绊从者**：
   - 可复用 `TeamVision.read_servant_detail_identity()` 的详情页 OCR（详情页中右侧直接显示 `絆Lv. X/Y` 与 `NEXT 数值`）+ 现有从者 Box 筛选/识别流水线。
2. **羁绊礼装黑名单 / 已解锁灵衣偏好设置**：
   - 在 `AutoTeamConfig` 中新增 `bond_excluded_ce_ids` 或 `bond_allow_costume_forms` 字段，`optimize_bond_ces()` 已原生支持 `excluded_ce_ids` 与 `ServantBondForm.is_costume` 过滤。
3. **活动加成礼装 / 掉落礼装与羁绊礼装混合求解**：
   - 可沿用 `optimize_bond_ces()` 的 2D 背包框架，将单卡价值向量扩展为 `(主目标权重, 羁绊收益, ATK 档位, -COST)`，筛选器只需将 `絆アップ` 词条抽象为可配置词条列表。
4. **实机自动识别从者当前穿戴的再临阶段 / 自动切灵衣**：
   - 可在详情页点击「バトルキャラ」标签读取当前选中再临/灵衣，或通过 `form_hints` 引导半自动/全自动切换战斗形象。
5. **多套队伍（PARTY I~XV）跨队对比与历史配装缓存**：
   - `TeamFormationBuilder` 已将实测 `bond_optimization`（含完整 `counted_servants`、`assignments`、`form_hints`）挂载在 `TeamSyncStatus`，可直接持久化到 `data/plans/` 作为每套剧本的最近实测快照。
