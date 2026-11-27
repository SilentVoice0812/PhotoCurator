# PhotoCurator

Windows 桌面端 **照片评分 · 分类 · 点评 · 筛选导出** 工具。

按照片题材自动选择评分体系，用本地可解释算法给出多维度分数与扣分原因，
可选调用 MiniMax 大模型做语义点评与参数级后期建议，最后安全地把入选照片
复制/移动到目标目录。

```
源目录 ──> L0 扫描/解码/EXIF/哈希/缩略图/SQLite缓存
              │
              ├─> L1 确定性算法（合焦·曝光·噪声·白平衡·水平线）──┐
              ├─> L2 本地维度（画质·构图·美学）+ CLIP 分类       ├─> L3 归一化融合
              └─> L2 CLIP zero-shot 分类 ──> 权重模板 W(cat) ──┘        │
                                                                        ▼
                                              总分 0~100 + 四维明细 + 扣分原因
                                                                        │
                                        （可选）L4 MiniMax M3 点评 / 后期建议
                                                                        │
                                                                        ▼
                                       GUI 评审 → dry-run 预览 → 复制/移动 + 报告
```

## 快速开始

### 环境准备

```bash
# 建议 Python 3.11（方案锁定版本）；3.13 实测可用
python -m venv .venv
.venv/Scripts/pip install -r requirements.lock
.venv/Scripts/pip install -e .
```

### 命令行（无需 GUI）

```bash
photocurator --version

# 1. 扫描源目录（首次会建立缓存）
photocurator scan D:\Photos\2026

# 2. 本地评分 + 分类 + 连拍去重
photocurator score D:\Photos\2026

# 3. 全流程（含大模型点评）
set MINIMAX_API_KEY=sk-xxx
photocurator run D:\Photos\2026 --llm --top-n 30

# 4. 导出（先预览）
photocurator export D:\Photos\2026 --target D:\Photos\2026\like --min-score 70 --dry-run
photocurator export D:\Photos\2026 --target D:\Photos\2026\like --min-score 70 --mode copy

# 5. 检查大模型端点
photocurator llm-check
```

### 图形界面

```bash
# 浏览器模式
photocurator serve --port 8760     # 打开 http://127.0.0.1:8760

# Windows 桌面窗口（pywebview + WebView2）
pip install pywebview
photocurator desktop
```

前端开发模式：

```bash
cd web && npm install && npm run dev   # http://localhost:5273，/api 已代理到 8760
```

## 核心特性

| 需求 | 实现 |
|---|---|
| 选源/目标路径、复制或移动 | 默认输出到源目录下的 `like/`；移动=先复制校验→原图移入**回收站**（可还原） |
| 照片分类 | CLIP ViT-B/32 zero-shot + 启发式几何证据**混合策略**；OpenCV Zoo YuNet 人脸检测做「有没有人脸」硬门控，避免橙红花瓣/晚霞因肤色同色被误判人像；有真实人脸时禁止判成建筑/微距/街拍，满屏绿植判为风景而非微距；置信度不足时标「待确认」而非强行归类 |
| 按分类选评分系统 | 9 类权重模板（风景重构图 30%、人像重技术 35%、cos/街拍重美学 35%、花草重构图构图/美学），多标签按置信度混合 |
| 多维度评分 | 四维：技术 / 画质 / 构图 / 美学，各维度用**独立信号**，相关系数 0.07~0.41 |
| 点评 + 后期建议 | 本地模板化规则（离线可用）+ 大模型参数级建议（`曝光 +0.3EV`、`裁切 4:5`）；AI 点评改为在右侧详情面板按单张触发，不再开局批量点评全部照片 |
| 本地优先 + 可选大模型 | L1/L2 全量离线跑；L4 默认关闭，按需单张调用，缓存命中不重复计费 |
| 可配 API Key | 界面填 `base_url` + `api_key` + `model`，7 个服务商预设；默认只存服务端内存，可勾选「记住 API Key」写入本机 `settings.json`（0600 权限），重启后 AI 点评可直接用 |
| 右键菜单与浏览 | 照片列表右键：图片详细信息 / 全屏预览原图 / 勾选 / 排除（右键即显示详情，无需单独菜单项）；全屏预览对齐 Windows 照片查看器：滚轮以光标为中心缩放、放大后按住拖动、双击还原、ESC 退出、←→ 切换 |
| 历史评分 / 收藏 | 启动默认展示**历史评分**（全库已评分照片，跨目录）；缩略图心形按钮一键收藏，收藏视图单独入口；两者均分页加载（60 张/页），照片再多也不会一次性载入导致卡顿 |
| 列表排序 | 按分数 / 名称 / 大小 / 拍摄时间排序，可切换升序降序；排序与分页、分类过滤可叠加 |
| 筛选维度 | 最低分 + **拍摄日期区间**（起止日期）+ **图片格式**（多选下拉：JPG/PNG/HEIC/WebP/TIFF + 27 种 RAW：NEF/CR3/ARW/RAF/ORF/RW2/DNG…，「全部 RAW」聚合）；列表与导出清单共用同一套筛选条件 |
| RAW 底片 | 装 `rawpy` 后可解码 NEF/CR3/ARW 等 27 种 RAW 并生成缩略图；**同目录同主文件名的 JPG 与 RAW 只展示 JPG**（底片不解码不入库），无同名 JPG 时才展示 RAW；RAW 底片可由导出区按文件名单独匹配导出 |
| 相似组堆叠 | 连拍/相似组在缩略图里叠成一张卡片（顶部为最高分），点「☰ N 张相似」或右键「展开相似组」查看全部成员，点击某张设为该组导出代表；按分数阈值导出时默认只导出组内最优 |
| 目标目录 | 只在第 04 步导出区设置；默认取源目录下的 `like/` 子目录，未选源目录时留空（不再出现 "None"） |
| 导出区整合 | 第 04 步一张卡片收拢「复制/移动 · 选取范围 · 目标目录 · RAW 底片目录 · XMP/报告勾选 · 预览清单」；导出范围跟随当前视图（本次扫描 / 历史评分 / 收藏），跨目录导出自动加目录前缀避免同名覆盖；RAW 底片按主文件名匹配、始终复制（不移动、不写 XMP） |
| 单张 AI 点评进度 | 点评期间详情面板显示阶段文案（上传中 / 模型分析中）与实时已等待秒数，完成或失败自动收起 |
| 人工覆写 | 可强制保留/排除、改判类别、**手工覆写总分**（0–100），覆写立即作用于排序与导出 |
| 分类标签计数 | 按全库 assessments 分组统计，不随当前分类过滤变化（点进某分类后其他分类数量保持正确） |
| 图片详细信息 | 文件大小、像素尺寸、拍摄时间、机身/镜头、焦距与等效焦距、光圈、快门、ISO、曝光补偿/模式、测光、白平衡、闪光灯、色彩空间、机身序列号；快门次数能读则显示，未写入则标注「未记录」 |
| Git 版本控制 | 本地 git 仓库，分支 `main`，按 Phase 打 tag |

## 安全设计

- 默认 **复制**，原图不动；`move` 模式走 **Windows 回收站**（`Microsoft.VisualBasic.FileIO`），可还原；
- 全流程 **dry-run 先行**，界面先出清单再执行；
- 同名文件自动加后缀，**绝不覆盖**；
- 保留相对目录结构；导出 `report.csv` / `report.json` / XMP sidecar（Lightroom / darktable / digiKam 可读）；
- 任何测试都不修改或删除样本原图。

## 项目结构

```
photo-curator/
├── photocurator/
│   ├── cli.py                 # 命令行入口
│   ├── config.py              # 运行配置（API Key 只从环境变量读）
│   ├── desktop.py             # Windows 桌面壳（pywebview）
│   ├── pipeline/
│   │   ├── scanner.py         # L0 扫描/解码/EXIF/哈希/缩略图
│   │   ├── orchestrator.py    # 管线编排（断点续跑）
│   │   ├── dedup.py           # pHash 连拍分组
│   │   └── exporter.py        # 复制/移动/dry-run/XMP/报告
│   ├── scoring/
│   │   ├── deterministic.py   # L1 五个确定性算子
│   │   ├── dimensions.py      # 本地画质/构图/美学维度
│   │   ├── classifier.py      # CLIP + 启发式分类
│   │   ├── models.py          # pyiqa 封装（优雅降级）
│   │   ├── templates.py       # 分类权重模板
│   │   └── fusion.py          # 归一化 + 批内分位数 + 融合
│   ├── llm/
│   │   ├── provider.py        # OpenAI 兼容 Provider
│   │   ├── prompts.py         # Prompt + JSON Schema
│   │   ├── imageprep.py       # 图片压缩（10MB 限制）
│   │   └── cache.py           # 缓存/限流/成本统计
│   ├── storage/db.py          # SQLite
│   └── server/api.py          # FastAPI
├── web/                       # React + TypeScript 前端
├── demo/photos/               # 19 张演示图库
├── tests/                     # 71 个测试
├── docs/技术方案与开发计划.md
└── MODEL_POLICY.md
```

## 验收状态

| Phase | 验收标准 | 状态 |
|---|---|---|
| P0 工程初始化 | CLI 可运行、git 干净、敏感文件不入库 | ✅ |
| P1 文件管线 | 二次扫描重复计算 = 0 | ✅ 实测 19/19 复用 |
| P2 确定性算法 | 模糊/过曝召回 ≥ 90%，单张 < 100 ms | ✅ |
| P3 本地模型层 | 缺失依赖可优雅降级 | ✅ 降级到启发式分类 |
| P4 融合与去重 | 四维有区分度、连拍组只出 1 张 | ✅ 维度间相关 0.07~0.41 |
| P5 大模型层 | JSON 合法率 100%、断网不中断 | ✅ 真实照片 19/19 成功，JSON 全部合法 |
| P6 GUI + 导出 | 原图不被修改、无覆盖丢失 | ✅ 实测 19 张原图完好 |
| P7 打包交付 | 纯净机器双击运行 | ✅ PyInstaller onedir，exe 启动实测通过（API + 静态资源 200） |

### Windows 桌面版打包

```bash
pip install pyinstaller pywebview
pyinstaller photocurator.spec --noconfirm --clean
# 产物：dist/PhotoCurator/  （双击 PhotoCurator.exe 即可运行）
```

- onedir 布局，`PhotoCurator.exe` 约 13 MB、整个目录约 210 MB（主要是 OpenCV/NumPy 运行时），无需安装 Python。
- 排除了 `torch` / `open_clip` / `pyiqa` / `onnxruntime`（约 700 MB）——它们是可选模型层，
  代码里惰性导入，缺失时自动降级为启发式分类，主流程不受影响。
- 前端 `web/dist` 打进 `_internal/web/dist`，实测 `/`、`/assets/*`、`/api/*` 全部 200。
- 数据目录默认 `~/.photocurator/`（数据库 + 缩略图 + 模型缓存），与 exe 位置解耦。
- 「浏览」按钮调用 pywebview 原生文件夹对话框（打包版不含 tkinter）；选源目录后目标目录自动派生为 `源目录/like`，可手改。
- 扫描/评分按**每张照片**上报进度，列表实时刷新并显示「发现中 / 评分中 / 已评分」；任务结束后显示汇总条。`source/like/` 会被扫描器跳过，避免导出结果被二次导入。
- pHash 改为纯 numpy DCT 实现，不再依赖被打包排除的 scipy；缩略图生成优先于哈希，且 `/api/thumb/{id}` 会在旧记录缺图时按需补生成。
- SQLite 写入对 locked/busy 做短时重试；桌面启动器用文件锁阻止同一数据目录被多个实例同时打开。

### 真实照片大模型点评实测（MiniMax-M3）

- 素材：`D:\NIKON\test`，19 张尼康 Z50_2 JPEG
- 命令：`photocurator review D:\NIKON\test --top-n 19` → **19/19 成功**，无 429、无 JSON 解析失败
- 输出完整性：19/19 六字段齐全，四维分数无 `null`；`comment` 中位 85 字，`issues` 3~5 条，后期建议 6~12 条
- 成本：54,238 tokens（输入 19,876 / 输出 34,362），按 ¥4.2/1M 估算约 ¥0.23
- 缓存：同参数复跑 19/19 命中，0 次新请求
- 分类一致性：本地与大模型 13/19 一致。车展 2 张因 Prompt 缺少 `vehicle` 枚举被判为 `general`，
  已将类别枚举与本地模板对齐并升级为 `review-v2`，复测均正确识别为 `vehicle`；其余差异为
  花丛/街拍、人像/cos 等语义边界，属正常分歧。

## 已知限制

1. **分类准确率受素材影响大**。19 张合成演示图上混合策略 69%；
   尼康 Z50_2 真实照片上，加入「车辆」「花草」类别、CLIP 高置信阈值降到 0.50、
   YuNet 人脸检测门控后，花草 4/4 不再误判人像，车辆 2/2 正确，人像 6/6 正确。
   后续又补上「有真实人脸禁止判建筑/微距/街拍」与「满屏绿植判风景而非微距」，
   泼水人像由建筑改判人像、树林/湖泊由微距改判风景。
   剩余混淆集中在场景语义边界，可用人工改判覆写。
2. **本地评分是相对排序，不是绝对审美真相**。批内分位数会让同批照片必然出现 0/100 的极端维度，
   适合「从一批里挑最好的」，不适合给单张照片打绝对分。
3. pyiqa 未安装时模型层降级为本地维度，感知质量分精度下降；
4. 大模型点评依赖联网，MiniMax-M3 单张实测 12~49 秒（19 张共 6分43秒，约 2.9k tokens/张）；
   Prompt 版本为 `review-v2`，缓存命中不重复计费；Token Plan 额度耗尽时会明确报错并降级；
5. 本工具**不做非破坏式编辑**，后期建议是文字，不自动改图。

## 许可

本项目代码 MIT。第三方组件与模型权重的许可详见 [MODEL_POLICY.md](MODEL_POLICY.md)。
