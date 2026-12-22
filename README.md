# PhotoCurator

简体中文 | [English](README.en.md)

Windows / macOS 桌面端 **照片评分 · 分类 · 点评 · 筛选导出** 工具。

按照片题材自动选择评分体系，用本地可解释算法给出多维度分数与扣分原因，
可选调用 MiniMax 大模型做语义点评与参数级后期建议，最后安全地把入选照片
复制/移动到目标目录。

```mermaid
flowchart TD
    A[源目录] --> B[L0 扫描 / 解码 / EXIF / 哈希 / 缩略图 / SQLite 缓存]
    B --> C[L1 确定性算子<br/>合焦 · 曝光 · 噪声 · 白平衡 · 水平线]
    B --> D[L2 维度与分类<br/>画质 · 构图 · 美学 + 题材模板]
    C --> E[L3 归一化 + 分类权重融合]
    D --> E
    E --> F[逐张临时分<br/>评分过程中即可看到星星]
    F --> G[整批融合写回<br/>总分 0~100 + 四维 + 扣分原因]
    G --> H[phash 相似组去重<br/>组内只导出最优]
    H --> I{勾选大模型?}
    I -->|是| J[L4 MiniMax 点评<br/>四维分 + 文字建议]
    J --> K[按用户权重与本地分融合]
    I -->|否| L[GUI 评审]
    K --> L
    L --> M[dry-run 预览 → 复制/移动 + 报告]
```

> 评分全流程的原理、公式、参数与落库结构见下方 **[评分流程详解](#评分流程详解)**。
> 用了哪些模型、哪些随安装包、哪些要联网下载、出处与许可，见 **[模型清单](#模型清单哪些随包哪些要下载)**。

## 快速开始

### 下载预编译版（推荐，无需部署环境）

不想装 Python / Node 的普通用户直接用桌面版：打开
[GitHub Releases 最新版](https://github.com/SilentVoice0812/PhotoCurator/releases/latest)，按系统选一个：

| 系统 | 架构 | 下载（v1.1.0） |
|---|---|---|
| Windows 10/11 | x64 | `PhotoCurator_v1.1.0_Windows_x64.zip`（[直链](https://github.com/SilentVoice0812/PhotoCurator/releases/download/v1.1.0/PhotoCurator_v1.1.0_Windows_x64.zip)） |
| macOS | Apple Silicon（M1/M2/M3/M4） | `PhotoCurator_macOS_arm64.dmg`（[直链](https://github.com/SilentVoice0812/PhotoCurator/releases/download/v1.1.0/PhotoCurator_macOS_arm64.dmg)）或同名 `.zip` |
| macOS | Intel | `PhotoCurator_macOS_x86_64.dmg`（[直链](https://github.com/SilentVoice0812/PhotoCurator/releases/download/v1.1.0/PhotoCurator_macOS_x86_64.dmg)）或同名 `.zip` |

macOS 不确定芯片：点左上角苹果菜单 →「关于本机」，Apple Silicon 选 `arm64`，Intel 选 `x86_64`；不要用 Rosetta 跨架构运行，选对应版本即可。

- **Windows**：先解压整个 zip，再进入 `PhotoCurator` 文件夹双击 `PhotoCurator.exe`。
  不要单独把 exe 拷走用：同目录的 `_internal/` 里有运行时和前端页面，缺了打不开。
- **macOS**：双击 dmg，把 `PhotoCurator.app` 拖进「应用程序」；用 zip 则解压后双击 `PhotoCurator.app`。
  安装包**未签名**，首次打开可能被 Gatekeeper 拦：右键点应用 →「打开」→ 再点「打开」；
  或终端执行 `xattr -dr com.apple.quarantine /Applications/PhotoCurator.app` 后正常打开。

数据存在 `~/.photocurator/`，与安装位置无关；卸载直接删应用/解压目录即可，照片和评分不会丢。

说明：

- Windows 10/11 x64 依赖 WebView2（Win11 / 装了 Edge 的 Win10 通常已自带）。
  若首次启动提示缺少 WebView2，安装 [Microsoft Edge WebView2 Runtime](https://developer.microsoft.com/microsoft-edge/webview2/) 后重试。
- macOS 版基于 macOS 15 SDK 构建，使用系统 WKWebView，不需要额外运行时。
- 缩略图列表以**真实文件为准**：原图被删除/移走后该记录自动从列表和相似组展开区消失，不会留下黑块（评分记录仍保留在历史库里，需要排错时可用 `/api/photos?include_missing=true` 查看）。
- 相似组展开后点击某张缩略图 = **置顶为该组代表**（顶部显示「顶」），同时自动作为导出候选；置顶结果会保存，重开仍在。
- 默认**完全离线可用**：本地评分、分类、去重、导出不需要联网，也不需要 API Key。
- **界面语言**：右上角 `中 / EN` 按钮可在中文 / 英文间即时切换，选择会保存在本机（翻译缺失时自动回退中文）。
- **AI 点评双语**：AI 点评会同时返回中文与英文两套文案（整体点评、问题清单、后期建议），
  切换界面语言后点评内容会跟着切换。Prompt 升级为 `review-v6`；**旧缓存**（v5 及更早、
  只有中文）仍会显示中文并自动回退，对这类照片点一次「重新 AI 点评」即可拿到中英双语结果。
- AI 点评与 pyiqa 学术画质模型是**可选增强**：在设置里填 MiniMax 兼容的 `base_url` / `api_key` / `model` 才启用 AI；
  pyiqa（MUSIQ / CLIP-IQA+）可在设置里一键下载，失败会自动降级为本地算法分，不影响主流程。
  macOS 上使用 pyiqa 需要本机有 Python 3，可用环境变量 `PHOTOCURATOR_PYTHON=/path/to/python3` 指定解释器。
- 校验完整性（可选）：Windows 用 `certutil -hashfile PhotoCurator_v1.1.0_Windows_x64.zip SHA256`，
  macOS 用 `shasum -a 256 PhotoCurator_macOS_arm64.dmg`；结果与 Release 页对应 `.sha256` 文件一致即可。

需要改代码或跑 CLI 时再按下面的源码方式准备环境。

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
| 照片分类 | CLIP ViT-B/32 zero-shot + 启发式几何证据**混合策略**（分类器 v12）；OpenCV Zoo YuNet 人脸检测做「有没有人脸」硬门控（0.7 未命中用 0.6 兜底）；**v12 人体分割**：OpenCV Zoo PP-HumanSeg（6 MB，`cv2.dnn` 即可运行，约 10 ms/张）提供「画面里有没有人」的硬证据，补上背身/蒙面/全身远景这三类 YuNet 必然漏检的盲区；**EXIF 方向统一**：颜色统计与人脸框坐标都按 EXIF 转正后再采样（Nikon 照片 89% 带 orientation=6/8，此前漏处理导致发区/妆容特征全部错位）；**花卉硬排除**：大片绿背景 + 花瓣色块时禁用肤色连通块兜底；CLIP 的 Cos 语义过宽，启发式无 Cos 证据时拒绝其覆写；置信度不足标「待确认」 |
| Cos 照 vs 人像 | 在 **623 张漫展 Cos + 1067 张车展人像**上重新标定的证据积分判据：① 非自然发色（蓝/紫/粉假发）；①b **银白/浅灰假发**（发区极亮但低饱和）；①c **额前亮发带**（`hair_bright_ratio`，紧贴额头窄带抗背景稀释；亮发>0.65 时降门槛）；①e **v11 极高非自然色+中低反差**（暗光漫展黑发 Cos 常见，`contrast>0.55` 门控防误伤红棕染发模特）；①f **头饰+戏服细节**；② 妆容（仅在低反差布光下采信）；③ 鲜艳戏服 + 细节；④ **场景一致性**；⑤ **v12 背身 cos**：人物掩码占比 ≥0.15 且头部区域（人物外接框顶部 22%）高饱和非自然色 ≥0.25 时判 Cos——该特征不依赖人脸框，是背身/蒙面 cos 唯一可靠的戏服证据。**v12 CLIP 独立二分扶回**：把「cos vs 普通人像」从 9 分类 softmax 里拆出来单独跑、并改用**人物区域裁剪图**作输入，`clip_cos` 的 AUC 达 0.907（9 分类置信度仅 0.663）；`clip_cos ≥ 0.80` 且有人脸 + 中低反差时扶回被判成人像的 cos。**v11 CLIP 满置信放行**：CLIP 判 Cos ≥0.95 + 启发式 ≥2 分 + 中低反差时采纳 CLIP（40 张车展实测 CLIP 误判 Cos 置信度全部 ≤0.90，与漫展真 Cos 的 1.00 满分可分）。**教训**：中等饱和非自然色在漫展 Cos(中位0.39) 与车展人像(中位0.37) 分布重叠，单独加分会把人像误判 8%→29%。注意打包版不含 CLIP（torch 体积），只走启发式路径。评测工具见 `tools/` |
| 分类效果（v12 弱标签评测） | 用目录名做弱标签（`COMIC-*`/`P2`/`20261205` = 漫展应多为 cos，其余为日常摄影）在真实图库 1227 张上实测：**漫展 cos 召回 85.0% → 92.2%**，**漫展误判为场景 1.8% → 0.4%**（15 张背身 cos 全部救回），日常摄影误判率不变。评测脚本：`tools/eval_weak_labels.py`（特征缓存 + 判据回归对比）、`tools/eval_clip_binary.py`（CLIP 二分概率采集） |
| 按分类选评分系统 | 9 类权重模板（风景重构图 30%、人像重技术 35%、cos/街拍重美学 35%、花草重构图构图/美学），多标签按置信度混合 |
| 多维度评分 | 四维：技术 / 画质 / 构图 / 美学，各维度用**独立信号**，相关系数 0.07~0.41 |
| 人像构图增强（P0） | YuNet 人脸框给出真实主体位置；摒弃"三分法对人像有效"的错误假设（实测相关性仅 +0.055），改用**背景边缘密度单调递增**（+0.411）+ 原构图 + 三分线密度的融合。17 张人像 vs MiniMax-M3 实测：构图相关系数 **+0.288 → +0.386**（Pearson）、+0.255 → +0.292（Spearman）；零新增依赖，桌面版随包生效 |
| 主体/背景清晰度分离 | 人像浅景深不再被当成画质缺陷：YuNet 人脸框内算主体锐度、框外算背景锐度，`背景/主体 < 0.6` 且主体合焦时，用主体锐度替代全图高频能量，背景虚化作正向项。实测 12 张明显虚化人像 vs LLM 画质分**平均绝对误差 48.1 → 24.1**；183 张非虚化照片分数完全不变；无人脸时行为不变 |
| 按题材评审侧重 | LLM Prompt（`review-v5`）按 10 个题材注入差异化评审重点（人像看神态/合焦、风景看光影层次、街拍看决定性瞬间、Cos 看角色还原度等），只改评审视角不动四维输出 schema；缓存 key 含版本，升级后首批需重新点评 |
| 闭眼硬伤检测（P0） | 用 YuNet 双眼关键点裁眼睛 ROI，暗区垂直跨度估计睁眼度；疑似闭眼会降低分数。保守阈值 + 无证据不扣分，避免戴眼镜/侧光误判 |
| U²-Net 主体分割 | rembg + u2netp（约 4.7MB）对无人脸照片抠出通用主体（风景/宠物），主体中心接入构图；首次下载到 `~/.rembg/models/`，失败自动降级。设置里可开关 |
| 点评 + 后期建议 | 本地模板化规则（离线可用）+ 大模型参数级建议（`曝光 +0.3EV`、`裁切 4:5`）；AI 点评改为在右侧详情面板按单张触发，不再开局批量点评全部照片 |
| 本地优先 + 可选大模型 | L1/L2 全量离线跑；L4 默认关闭，按需单张调用，缓存命中不重复计费 |
| 可配 API Key | 界面填 `base_url` + `api_key` + `model`，7 个服务商预设；默认只存服务端内存，可勾选「记住 API Key」写入本机 `settings.json`（0600 权限），重启后 AI 点评可直接用 |
| 右键菜单与浏览 | 照片列表右键：图片详细信息 / 全屏预览原图 / 勾选 / 排除（右键即显示详情，无需单独菜单项）；**双击缩略图直接进全屏预览**；全屏预览对齐 Windows 照片查看器：左右切换按钮固定在屏幕两侧不随图片尺寸漂移、滚轮以光标为中心缩放、放大后按住拖动、缩回 100% 自动归位居中、双击还原、ESC 退出、←→ 切换 |
| 历史评分 / 收藏 | 启动默认展示**历史评分**（全库已评分照片，跨目录）；缩略图心形按钮一键收藏，收藏视图单独入口；两者均分页加载（60 张/页），照片再多也不会一次性载入导致卡顿；本地评分进行中点「加载更多」展开的页不会因为进度上报被重置回第一页 |
| 列表排序 | 按分数 / 名称 / 大小 / 拍摄时间排序，可切换升序降序；排序与分页、分类过滤可叠加 |
| 筛选维度 | 最低分 + **星级**（1~5★，等价于分数区间 0-20/21-40/41-60/61-80/81-100，选中时覆盖最低分滑块）+ **拍摄日期区间**（起止日期）+ **图片格式**（多选下拉：JPG/PNG/HEIC/WebP/TIFF + 27 种 RAW：NEF/CR3/ARW/RAF/ORF/RW2/DNG…，「全部 RAW」聚合）；列表与导出清单共用同一套筛选条件 |
| RAW 底片 | 装 `rawpy` 后可解码 NEF/CR3/ARW 等 27 种 RAW 并生成缩略图；**同目录同主文件名的 JPG 与 RAW 只展示 JPG**（底片不解码不入库），无同名 JPG 时才展示 RAW；导出时照片与同名 RAW 底片**同批一起生成但分目录存放**，底片目标目录可单独指定，留空时落到照片目录的 `RAW/` 子目录 |
| HEIC / HEIF | 桌面版已内置 `pillow-heif`（含 libheif / libde265 / libx265 原生库），可扫描、生成缩略图，并在详情与全屏预览中转码为原分辨率 JPEG；源码环境需安装 `pillow-heif`（`pip install -e .[heic]`），未安装时自动降级为只支持常见格式 |
| 相似组堆叠 | 连拍/相似组在缩略图里叠成一张卡片（顶部为最高分），点「☰ N 张相似」或右键「展开相似组」查看全部成员，点击某张设为该组导出代表；卡片左上角勾选框与右上角收藏按钮互不遮挡；按筛选条件导出时默认只导出组内最优 |
| 区间选择 | 缩略图选择语义与 **Windows 资源管理器一致**：**单击**=单选（并设为区间锚点）、**Ctrl+单击**=加选/取消这一张、**Shift+单击**=选中锚点到目标之间的连续区间、**Ctrl+Shift+单击**=在已有勾选上**追加**一段连续区间、**Ctrl+A**=全选当前已加载的照片（工具栏也有「全选」按钮）；区间按列表当前可见顺序计算，堆叠卡片以折叠后显示的那张为准；筛选栏末尾的「?」小图标 hover 可查看完整快捷键说明 |
| 目标目录 | 只在第 04 步导出区设置；默认取源目录下的 `like/` 子目录，未选源目录时留空（不再出现 "None"） |
| 导出目录层级 | 默认**平铺导出**：照片直接落在你选择的目标目录里，源目录下的 `P0/`、`P1/` 等子目录**不会**在目标目录里再造一层（同名文件自动加 `_1` 后缀，绝不覆盖）；勾选「保留源目录层级」才还原成 `P0/DSC_1111.JPG`；RAW 底片跟随照片的层级规则，落在底片目标目录（或照片目录的 `RAW/` 子目录） |
| 导出区整合 | 第 04 步一张卡片收拢「复制/移动 · 选取范围 · 照片目标目录 · 保留源目录层级 · RAW 底片来源/目标目录 · XMP/报告勾选 · 预览清单」；选取范围二选一：**按筛选条件**（直接导出当前列表，沿用分类/最低分/日期/格式/视图范围，所见即所得）或**按勾选照片**（逐张导出）；导出范围跟随当前视图（本次扫描 / 历史评分 / 收藏），默认平铺、跨目录同名文件靠 `_1` 后缀区分，勾选「保留源目录层级」才加来源目录前缀；RAW 底片来源与底片目标目录为非必输项（已置灰），按主文件名匹配、始终复制（不移动、不写 XMP），预览清单会分别标出照片与底片各自的目标路径 |
| 单张 AI 点评进度 | 点击后**立即**在对应缩略图上启动百分比进度环；详情面板按钮显示「点评中 NN%」，下方进度条按同一百分比推进，并显示阶段文案（上传中 / 模型分析中）与实时已等待秒数，完成或失败自动收起 |
| 缩略图逐张进度 | 本地评分与 AI 点评（含只勾一张的场景）时，**当前处理的那张缩略图**上持续覆盖环形进度动画（评分=黄色、AI 点评=紫色）：百分比在 3 秒内从 0 平滑涨到 95% 并保持，直到后端上报下一张或任务结束才收起（上一张闪一下 100%）；单张任务提交后前端立刻开启动画，不必等模型返回；同一张的「开始/完成」两次上报只播一次动画；缓存命中或后端未上报开始事件时由前端显式收尾，进度环不会卡在 95%；评分完成后卡片保持「已评分」，不会在真实总分落库前回退成「待评分」 |
| 评分顺序 | 本地评分按入库倒序（与缩略列表默认顺序一致）从头往下走；AI 点评严格按当前缩略列表的显示顺序处理，勾选顺序或分数高低都不会打乱进度动画的方向 |
| 大模型参与评分 | 大模型不只输出点评：四维（技术/画质/构图/美学）评分与本地算法分按用户权重融合，总分与四维明细同步更新；扫描勾选大模型时对本批全部照片评分（缓存命中不重复计费），详情「AI 点评」同样生效 |
| AI 点评分类覆写 | 大模型给出的题材分类与本地识别不一致时，**自动覆写为大模型分类**（评分权重模板同步改用新类别），旧本地分类以 `llm-review` 版本留痕；人工改判类别优先级最高，不会被 AI 覆盖 |
| 缩略图画框 | 所有卡片统一为 3:4 画框：竖幅照片完整填满，横幅照片上下留**黑边**（letterbox）而非白底，整行卡片高度一致、排版整齐；相似组小图同样完整显示 |
| 评分权重 | 大模型设置旁的「评分模式」弹窗统一配置：评分模式（默认绝对分，可切批次相对分）、AI 点评权重 0~100%（本地权重自动为余量，默认 50/50）、各本地画质模型相对权重（默认等权，可一键恢复）。本地分基准单独保存，调整 AI 权重后重新点评即可按新权重融合；改评分模式或模型权重后需重新评分 |
| pyiqa 学术画质（P2） | **设置里自主选择模型 → 点击下载 → 实时进度条 → 完成后自动启用**（无需手动勾选）。可选 MUSIQ（KonIQ benchmark，约 104MB）或 CLIP-IQA+（约 244MB）；桌面打包版会在用户目录建独立 venv 装 CPU 版 torch + pyiqa（约 200MB，一次安装永久复用），权重走 hf-mirror 镜像；评分时由常驻子进程推理，主包体积不变。与本地画质算子各占 50%，任何环节失败自动降级为纯本地分 |
| 相机型号展示 | 详情只显示简洁型号（如 `Nikon Z50_2`），不再显示 `NIKON CORPORATION` 厂商全称；旧库扫描记录自动清洗 |
| 人工覆写 | 可强制保留/排除、改判类别、**手工覆写总分**（0–100）或**点击星级覆写**（1~5★ 自动写入区间代表分 10/30/50/70/90），覆写立即作用于排序与导出 |
| 星级（分数派生） | 分数自动转星级：0-20→1★、21-40→2★、41-60→3★、61-80→4★、81-100→5★；缩略图分数徽标与详情总分区同步展示星级。覆写分数星级自动跟随变化，覆写星级则反推代表分写回——两者双向联动，无需额外数据库字段 |
| 分类标签计数 | 按全库 assessments 分组统计，不随当前分类过滤变化（点进某分类后其他分类数量保持正确） |
| 图片详细信息 | 文件大小、像素尺寸、拍摄时间、机身/镜头、焦距与等效焦距、光圈、快门、ISO、曝光补偿/模式、测光、白平衡、闪光灯、色彩空间、机身序列号；快门次数能读则显示，未写入则标注「未记录」 |
| Git 版本控制 | 本地 git 仓库，分支 `main`，按 Phase 打 tag |

---

## 评分流程详解

这一节说明「一张照片从进库到最终分数」到底发生了什么。所有评分结果都是**可复现、可解释、可回溯**的：
原始指标落库、本地分与大模型分分别保存、每一步都能单独重跑。

### 1. 总览：五个阶段

| 阶段 | 名称 | 输入 → 输出 | 主要代码 |
|---|---|---|---|
| L0 | 扫描与缓存 | 文件 → EXIF / 哈希 / 缩略图 / `photos` 表 | `pipeline/scanner.py` |
| L1 | 确定性算子 | 解码图像 → 5 个技术指标 + 8 个辅助量 | `scoring/deterministic.py` |
| L2 | 维度与分类 | 图像 + 模型 → 画质/构图/美学 + 题材分类 | `scoring/dimensions.py`、`scoring/classifier.py`、`scoring/iqa.py` |
| L3 | 归一化与融合 | 所有原始分 → 总分 0~100、四维、扣分原因 | `scoring/fusion.py`、`scoring/templates.py`、`pipeline/orchestrator.py` |
| L4 | 大模型点评（可选） | 图片 + 本地分 → 四维 AI 分、分类覆写、文字建议 | `llm/`、`pipeline/orchestrator.py` |

编排入口是 `Pipeline.run_all()`（扫描 → 分析 → 融合 → 点评）与 `Pipeline.rescore()`（只重算评分）。
每一步都写库，因此**任何阶段中断都能续跑**。

### 2. L0：扫描与缓存

- 递归扫描源目录，跳过 `like/` 导出目录；同目录同主文件名的 JPG 与 RAW 只入库 JPG。
- 每张照片计算 `sha256`、尺寸、mtime、EXIF、pHash，并生成缩略图。
- 以 `path` 为唯一键 upsert 到 `photos` 表；`meta_version` 变化才会重新解码，
  所以**二次扫描零重复计算**（实测 19/19 复用）。
- 扫描阶段不打分，只建立「待评分」记录。

### 3. L1：五个确定性算子

`analyze()` 对每张照片调用 `analyze_image()`，产出五个技术指标（均归一到 0~1 后落 `scores` 表）：

| 指标 | 含义 | 关键实现 |
|---|---|---|
| `sharpness` | 合焦/清晰度 | Laplacian 方差，主体/背景分离（人像浅景深不误判） |
| `exposure` | 曝光 | 平均亮度、高光/阴影裁切比例 |
| `noise` | 噪声控制 | 平坦区采样，纹理丰富的画面不误报 |
| `white_balance` | 白平衡 | 灰世界假设下的通道色偏 |
| `level` | 水平线 | 霍夫直线 / 边缘方向直方图 |

另外落库 8 个**辅助量**（`eye_openness`、`exposure_bias_ev`、`tilt_degrees`、`focus_score`、
`highlight_ratio`、`shadow_ratio`、`color_cast`、`mean_luma`），它们不直接进总分，
但参与构图/美学维度、扣分原因与「参数级后期建议」。

断点续跑判定：这 8 个核心指标（5 个技术 + `perceptual`/`composition`/`aesthetic`）齐全就跳过 L1。

### 4. L2：维度分数与题材分类

**四个维度**互相独立（实测相关系数 0.07~0.41），不是同一个分数的四种写法：

| 维度 | 主要信号 |
|---|---|
| `technical` 技术 | L1 五个指标，用加权调和平均聚合（合焦权重最高 0.35，失焦是硬伤） |
| `perceptual` 画质 | 局部对比度、动态范围、主体/背景清晰度，可叠加 pyiqa 学术模型 |
| `composition` 构图 | 主体位置、三分线、留白、背景边缘密度（人像用 YuNet 人脸框定位主体） |
| `aesthetic` 美学 | 色彩和谐、影调层次、视觉显著性 |

**主体信号**：YuNet 人脸框优先（人像构图 + 睁眼度硬伤），无人脸时可选 U²-Net 抠图兜底，
都没有则退化为边缘重心。EXIF 方向（orientation=6/8）会先转正再采样。

**pyiqa 学术画质模型**（可选，设置里下载）：
- 可同时启用 MUSIQ 与 CLIP-IQA+，由常驻 Python 子进程推理，单个模型失败不影响另一个。
- 设置了模型权重时：所有启用的模型按权重合成**一个统一的模型分**，感知维度按
  `0.6 × 本地 + 0.4 × 模型`，美学维度按 `0.5 × 本地 + 0.5 × 模型`。
- 未设置权重（默认）：保持旧的「按维度分组取平均」行为。

**题材分类**：CLIP ViT-B/32 zero-shot + 启发式几何证据混合（分类器 v13），产出多标签与置信度，
再按置信度混合出该照片的权重模板。人工改判优先级最高，AI 点评次之。

CLIP 有两个后端，按可用性自动选择，**判定逻辑完全一致**（共用同一份后处理与融合函数）：

| 后端 | 生效环境 | 依赖 | 体积增量 |
|---|---|---|---|
| PyTorch（`open_clip`） | 源码环境 | torch + open_clip，首次用下载 350 MB 权重 | — |
| ONNX（`onnxruntime`） | **桌面安装包** | 只需 onnxruntime，无 torch / 分词器 / 联网 | 约 95 MB |

桌面版之所以能塞进 CLIP：提示文本是固定的，导出时把三组提示向量（9 分类正/反向、
有人/无人、cos/普通人像）一次性算好存成 48 KB 的 `clip_text_bank.npz`，
运行时只跑 int8 量化后的视觉编码器（91 MB）。文本库与当前提示模板对不上（sha1 校验）
会自动禁用并回退启发式，不会静默用旧向量。

真实图库 1227 张实测（弱标签回归对比，详见下文「分类器标定与验证」）：

| 分类路径 | 漫展 cos 召回 | 漫展误判为场景 | 日常误判 cos |
|---|---|---|---|
| 纯启发式（v12 及以前的桌面版） | 86.4% | 0.4% | 15.9% |
| CLIP 融合 · PyTorch | 92.6% | 0.4% | 11.0% |
| CLIP 融合 · ONNX int8（现在的桌面版） | 92.4% | 0.4% | 12.1% |

### 5. L3：归一化与融合（核心）

#### 5.1 指标归一化

每个原始分带上自己的量纲 `[score_min, score_max]` 与方向 `lower_better`，统一映射到 0~1：

```
v = clip((raw - score_min) / (score_max - score_min), 0, 1)
if lower_better:  v = 1 - v        # 如 BRISQUE / NIQE，越小越好
```

#### 5.2 两种评分模式

| 模式 | 行为 | 适用场景 |
|---|---|---|
| `absolute` **绝对分（默认）** | 归一分直接作为质量分；`fit()` 是空操作 | 跨批稳定，隔天重评同一张仍是同一分数；可与历史分数横向比较 |
| `percentile` 批次相对分 | 对每个指标在本批内算分位排名（并列取平均秩，线性插值） | 「从这一批里挑最好的」；批次成员变化会让所有分数重排 |

⚠️ 绝对分模式下，接口里的 `percentile_of()` 只是历史命名，返回的是绝对归一分，**不是统计分位**。

#### 5.3 技术维度聚合

不用算术平均（单项崩坏会被其他高分掩盖），用**加权调和平均 + 40% 算术平均**：

```
weights = {sharpness: .35, exposure: .25, noise: .18, white_balance: .12, level: .10}
v'      = max(v, 0.05)                       # 防除零
harmonic = Σw / Σ(w / v')
technical = 0.6 × harmonic + 0.4 × mean(v)
```

#### 5.4 分类权重模板

总分不是四维简单平均，而是**按照片自己的题材**加权。内置 10 套模板：

| 题材 | 技术 | 画质 | 构图 | 美学 | 关注点 |
|---|---:|---:|---:|---:|---|
| 风景 landscape | 30% | 20% | 30% | 20% | 水平线、动态范围 |
| 人像 portrait | 35% | 20% | 20% | 25% | 眼部合焦、肤色 |
| Cos 照 cos | 25% | 20% | 20% | 35% | 妆造还原、背景 |
| 街拍 street | 25% | 15% | 25% | 35% | 决定性瞬间 |
| 建筑 architecture | 30% | 20% | 35% | 15% | 透视、垂直线 |
| 夜景 night | 35% | 25% | 20% | 20% | 高光溢出、噪点 |
| 微距 macro | 40% | 20% | 20% | 20% | 景深内合焦面积 |
| 花草 flower | 32% | 22% | 23% | 23% | 花瓣合焦、虚化 |
| 车辆 vehicle | 30% | 20% | 25% | 25% | 车身线条、反光 |
| 通用 general | 30% | 20% | 25% | 25% | 整体观感 |

多标签（如「cos + 人像」）按置信度混合权重，不硬性单选。模板版本 `T-v3`。

#### 5.5 总分公式

```
total = Σ(dim ∈ {technical, perceptual, composition, aesthetic}) dim × W(category)[dim] × 100
```

扣分原因只提示得分 < 0.30 的最弱 1~2 个子项，措辞随模式变化：
绝对分说「绝对分偏低」，相对分说「位于本批次后 N%」；**不断言成因**
（高 ISO / 脱焦需人工确认，算法没有这些证据）。

#### 5.6 逐张临时分 → 最终分

- `analyze()` 每评完一张就调用 `_write_provisional_score()` 写入 `assessments`，
  让用户**在评分过程中**就能看到星星和分数，不必等整批跑完。
- 绝对分模式下这个临时分就是最终分（若启用 pyiqa，整批融合时会叠加模型分而略有变化）；
  相对分模式下它只是过渡值，整批结束后被 `fuse_and_group()` 重写。
- 整批融合时，若已有大模型点评，会**直接按当前 AI 权重重新融合**，避免重扫后退回纯本地分。

### 6. L4：大模型点评与分数融合

点评由**详情面板单张触发**（也可批量），默认模型 `MiniMax-M3.1-Flash`，Prompt 版本 `review-v5`。

1. 图片压缩到长边 1568 / JPEG 85（单图 base64 上限 8MB）后送模型；
2. 模型输出四维分（0~100）+ 分类 + 文字点评 + 参数级建议，缓存 key 含**模型名与 Prompt 版本**；
3. 分类覆写优先级：**人工改判 > AI 分类 > 本地分类**；
4. 四维分按用户权重与本地分逐维融合（AI 权重 `w`，本地权重 `1-w`）：

```
blended_dim = local_dim(0~1) × (1 - w) + llm_dim(0~100)/100 × w
最终 total  = Σ blended_dim × W(最终类别)[dim] × 100
```

- 模型某个维度返回 `null` 时该维度保留本地分，不用臆测值污染结果；
- `llm_weight = 0` 时 `score_source` 标为 `local`，否则为 `llm_blend`；
- 本地基准分单独保存在 `local_dims/local_total`，所以**改 AI 权重只需重新点评，不用重跑本地评分**。

### 7. 人工覆写的优先级

用户操作永远最高：

| 优先级 | 来源 | 影响 |
|---|---|---|
| 1 | `overrides.total_score` / 星级覆写 | 直接决定显示与导出的总分 |
| 2 | `overrides.category` | 决定用哪套权重模板，AI 不得覆盖 |
| 3 | `overrides.decision = exclude` | 从导出/点评候选中排除 |
| 4 | AI 点评分类 | 覆写本地分类，留痕为 `llm-review` 版本 |
| 5 | 本地算法结果 | 基准分与默认分类 |

星级是分数的派生显示（0-20→1★、21-40→2★、41-60→3★、61-80→4★、81-100→5★），
点星级覆写会反推区间代表分写回，两者双向联动，无额外字段。

### 8. 相似组与导出

- 用 pHash + 拍摄时间做连拍/相似分组（`pipeline/dedup.py`），组内按最终总分选最优代表。
- 未分组照片的 `is_group_best` 必须是 **NULL**，不是 0——否则会被误当成「组内次优」而漏导出。
- 导出默认只取组内最优，且走「按筛选条件」或「按勾选照片」两条路径共用的同一套筛选 SQL。
- **XMP sidecar**：照片与 RAW 底片都会写（同一个「导出 XMP」开关）。命名遵循 Adobe Camera Raw / Lightroom：
  RAW 是 `DSC_0001.NEF` → `DSC_0001.xmp`（**替换**扩展名，LR 只认这个），非 RAW 是 `a.jpg` → `a.jpg.xmp`（**追加**，避免与同名 RAW 撞名）。
  内容含 `xmp:Rating`（总分 / 20 取整成 0~5 星）、`dc:subject`（类别 + 前三条扣分原因）、`photoshop:Instructions` / `dc:description`（AI 点评）。
  底片被重命名（如 `DSC_0001_1.NEF`）时 sidecar 跟着新主文件名走。
  **直接把底片目录拖进 Lightroom 就能看到星级、关键词和点评**，不需要再手动同步。

### 9. 落库结构

| 表 | 作用 |
|---|---|
| `photos` | 文件路径、EXIF、哈希、缩略图、收藏标记 |
| `scores` | L1/L2 原始分 + 量纲 + 版本（主键 `photo_id, metric, version`） |
| `classifications` | 分类多标签与置信度（按版本留痕） |
| `assessments` | 最终总分、四维、扣分原因、分组标记，**并分别保存本地分与大模型分** |
| `llm_reviews` | 大模型原始响应与 token 统计（缓存 key 含模型名与 Prompt 版本） |
| `overrides` | 人工覆写（最高优先级） |
| `groups` / `group_members` | 相似组与组内距离 |
| `*_archive` | 「重新评分」前的备份，成功才丢弃，失败自动回滚 |

`score_source` 用于筛选：`local` = 已本地评分，`llm_blend` = 已 AI 融合，`total IS NULL` = 未评分。

### 10. 重跑、中止与回滚

- **断点续跑**：已有核心指标的照片直接跳过，新任务启动会自动复位中止标志。
- **中止**：未评分照片的旧 `assessment` 会被删除，避免界面残留「全部 50 分」的假象。
- **重新评分**：`归档 → 清空 → 重新分析 → 重新融合 → 丢弃归档`；
  中途异常自动从归档恢复，**保留 `llm_reviews`**，不重复花大模型的钱。
- **改了设置怎么办**：

| 你改了什么 | 需要做什么 |
|---|---|
| 评分模式（绝对/相对）、本地模型权重、pyiqa 开关 | 点「重新评分」 |
| AI 点评权重 | 对相关照片「AI 点评」一次（缓存命中会直接按新权重重融合） |
| 大模型型号 / Prompt 版本 | 重新点评（缓存 key 变化，旧缓存失效） |
| 人工覆写 | 立即生效，无需重跑 |

### 11. 性能设计

- SQLite WAL + 每线程独立连接 + 写锁；大批量写入走 `transaction()`，一张照片只落一次盘。
- 融合阶段批量读取指标/分类/覆写/点评，避免 `photo × metric` 的 N+1 查询；续跑判定按 500 张分块预取。
- 关键索引：`assessments(total)`、`assessments(group_id)`、`llm_reviews(photo_id, created_at)`，
  以及拍摄日期表达式索引（日期筛选原本无法命中普通索引）。
- 实测（1211 张 / 18695 条评分）：指标读取 **0.147s → 0.035s**，评分写回 **0.216s → 0.028s**。
- 扫描与推理保持串行，刻意不做并发，避免多个 CLIP/pyiqa 实例同时加载导致内存暴涨。

## 模型清单（哪些随包、哪些要下载）

本项目一共用到 **4 个随安装包分发的模型文件** + **4 个按需下载的可选模型** + **1 个云端大模型服务**。
**一个模型都不下载也能跑完整流程**（本地算子 + 启发式分类 + 本地画质分），只是分类与画质精度会降级；
下表最后给了「缺什么会退化成什么」的对照。

### 1. 随安装包分发（离线可用，装完即生效）

| 模型 | 文件（`photocurator/assets/`） | 体积 | 出处 | 许可 | 在本项目里干什么 |
|---|---|---|---|---|---|
| **YuNet 人脸检测** | `face_detection_yunet_2023mar.onnx` | 228 KB | [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | Apache-2.0 | ① 分类**硬门控**：检不到真实人脸就不许 CLIP 把花瓣/晚霞判成人像或 cos；② 构图维度的主体位置（取双眼中点，比边缘重心稳）；③ 眼睛 ROI 暗区形态估计「闭眼」硬伤。推理走 `cv2.dnn`，零额外依赖 |
| **PP-HumanSeg 人体分割** | `human_segmentation_pphumanseg_2023mar.onnx` | 约 6 MB | [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/human_segmentation_pphumanseg) | Apache-2.0 | ① 「画面里有没有人」的**像素级**硬证据——背身/蒙面/远景 cos 检不到脸时全靠它；② 人物外接框顶部 22% 的高饱和非自然色 → 彩色假发判据；③ `person_crop()` 裁出人物区域再送 CLIP 做 cos/portrait 二分（把展厅背景裁掉）；④ 有人时屏蔽风景/花草/建筑的构图加成。同样走 `cv2.dnn` |
| **CLIP ViT-B/32 视觉编码器（int8）** | `clip_vitb32_visual_int8.onnx` | 91 MB | 本项目用 `tools/export_clip_onnx.py` 从 open_clip `ViT-B-32` / `pretrained="openai"` 导出，再用 onnxruntime 动态量化（QUInt8，仅 MatMul/Gemm） | MIT（OpenAI 原始权重） | zero-shot 9 类题材分类 + 两组**独立二分**（有人/无人、cos/普通人像）。这是「人像/cos 识别准不准」的关键：桌面版带上它之后 cos 召回 86.4% → 92.4%、日常误判 15.9% → 12.1% |
| **CLIP 提示文本库** | `clip_text_bank.npz` | 48 KB | 本项目由 `scoring/templates.py` 的提示生成 | 本项目自有 | 三组提示的**预计算**向量（9 分类正向/反向 + 人物二分 + cos 二分）与提示 sha1。运行时不需要分词器、文本编码器、联网 |

配套运行时：`opencv-python-headless`（YuNet / PP-HumanSeg）、`onnxruntime`（CLIP）——两者都随包，
所以桌面版**不需要 torch**（带上 torch 安装包会从约 300 MB 涨到 2 GB+）。

模型查找顺序：`PHOTOCURATOR_CLIP_DIR` → `~/.photocurator/models` → 包内 `assets/`；
`PHOTOCURATOR_CLIP_BACKEND=torch|onnx|off` 可强制后端（`off` = 纯启发式）。
文本库里的提示 sha1 与当前 `templates.py` 对不上时会**自动禁用并回退**，不会静默用旧向量算错分类。

> 仓库里还有一个 `clip_vitb32_visual.onnx`（335 MB，fp32 基准），只用于导出/校验一致性，**不进安装包、不入 git**。

### 2. 需要下载的可选模型（不装也能用）

| 模型 | 体积 | 出处 | 许可 | 作用 | 怎么装 |
|---|---|---|---|---|---|
| **CLIP ViT-B/32（PyTorch 权重）** | ~350 MB | HuggingFace [`timm/vit_base_patch32_clip_224.openai`](https://huggingface.co/timm/vit_base_patch32_clip_224.openai)（open_clip 的 `pretrained="openai"` 就是它） | MIT | 与随包的 int8 ONNX 是**同一个模型**的另一种形态：精度略高（92.6% / 11.0% vs 92.4% / 12.1%），代价是要 torch | 仅源码环境：`pip install -e ".[clip]"` 后首次分类自动下载到 `~/.cache/huggingface/hub`；国内走 `HF_ENDPOINT=https://hf-mirror.com`。桌面版**不需要**它 |
| **MUSIQ（pyiqa，KonIQ-10k 权重）** | 104 MB | HuggingFace [`chaofengc/IQA-PyTorch-Weights`](https://huggingface.co/chaofengc/IQA-PyTorch-Weights) 的 `musiq_koniq_ckpt-e95806b9.pth` | 需逐个核对（见 `MODEL_POLICY.md`） | 无参考画质评估（NR-IQA），与本地画质算子**各占 50%** 融合进「画质」维度，改善浅景深/噪声片的误判 | 桌面版：设置里「本地模型」一键下载 → 在 `~/.photocurator/models/runtime` 建独立 venv 装 CPU 版 torch + pyiqa，权重落在 `~/.cache/torch/hub/pyiqa/`；主进程不装 torch，由常驻子进程推理。源码环境：`pip install -e ".[models]"` |
| **CLIP-IQA+（pyiqa）** | ~244 MB | 同上（learned prompts 仅 17 KB，真正的 CLIP RN50 backbone 在 HF 缓存） | 需逐个核对 | 零样本画质评估，泛化好但体积大；可与 MUSIQ **同时勾选**，多个指标取平均 | 同上 |
| **U²-Net（rembg `u2netp`）** | ~4.7 MB | [danielgatis/rembg](https://github.com/danielgatis/rembg) 分发的权重，落在 `~/.rembg/models/u2netp/u2netp.onnx` | rembg 为 MIT；U²-Net 原始权重为 Apache-2.0 | 通用主体分割兜底：没有脸的画面（宠物/静物/风光主体）也能拿到主体位置 | 仅源码环境：`pip install rembg onnxruntime` 后在设置里勾选；桌面版未含，勾选后自动降级到边缘重心 |

### 3. 云端大模型（不是本地模型）

| 服务 | 用途 | 说明 |
|---|---|---|
| MiniMax（OpenAI 兼容接口，默认 `MiniMax-M3.1-Flash`） | 语义点评、四维打分、参数级后期建议 | 需在设置里填 `base_url` / `api_key` / `model`；只有**主动触发点评**的照片会被压缩后上传，Key 只存服务端内存 |

### 4. 完全不用模型的部分

L1 的五个确定性算子（合焦、曝光、噪声、白平衡、水平线）、pHash 连拍分组、缩略图、EXIF、
本地画质/构图/美学维度、导出与报告——全部是纯 numpy / OpenCV 计算，不依赖任何模型文件。

### 5. 缺模型时的降级对照

| 缺什么 | 退化成什么 | 界面表现 | 影响 |
|---|---|---|---|
| CLIP（模型文件或 onnxruntime 缺失） | 纯启发式分类 | 侧栏「运行状态 → 分类器」显示**启发式**（有 CLIP 时显示 CLIP） | cos 召回 86.4%、日常误判 15.9%（有 CLIP 时 92.4% / 12.1%） |
| YuNet | 肤色占比 + 边缘重心 | — | 花瓣/晚霞可能被误判成人像；人像构图分区分度下降；无闭眼检测 |
| PP-HumanSeg | 只认人脸 | — | 背身/蒙面/远景 cos 会被判成风景或建筑 |
| pyiqa（MUSIQ / CLIP-IQA+） | 只用本地画质算子 | 侧栏「本地增强」显示**未启用（可选）**或**已勾选待安装** | 画质维度与主观观感相关性下降，不影响其他维度 |
| U²-Net（rembg） | 边缘重心估主体 | 设置里如实显示「桌面打包版未包含」 | 无脸画面的构图分区分度下降 |
| MiniMax Key | 只用本地分 | 「在线模型」显示未配置，AI 点评不可用 | 没有文字点评与参数建议，总分仍可用 |

## 安全设计

- 默认 **复制**，原图不动；`move` 模式走 **Windows 回收站**（`Microsoft.VisualBasic.FileIO`），可还原；
- 全流程 **dry-run 先行**，界面先出清单再执行；
- 同名文件自动加后缀，**绝不覆盖**；
- 默认**平铺导出**到目标目录（源目录的 `P0/` 等子目录层级不带过去），勾选「保留源目录层级」才还原；跨目录导出默认同样平铺，同名文件靠 `_1` 后缀区分；
- 导出 `report.csv` / `report.json` / XMP sidecar（Lightroom / darktable / digiKam 可读）；
  照片与 **RAW 底片都写 sidecar**，命名按 Adobe 约定：RAW 用「主文件名 + `.xmp`」（`DSC_0001.NEF` → `DSC_0001.xmp`），
  其余格式用「文件名 + `.xmp`」（`a.jpg` → `a.jpg.xmp`），两者不会撞名；
- 任何测试都不修改或删除样本原图。

## 项目结构

```
photo-curator/
├── photocurator/
│   ├── cli.py                 # 命令行入口
│   ├── config.py              # 运行配置 + 本机设置持久化（Key 默认不落盘）
│   ├── desktop.py             # Windows 桌面壳（pywebview）
│   ├── pipeline/
│   │   ├── scanner.py         # L0 扫描/解码/EXIF/哈希/缩略图
│   │   ├── orchestrator.py    # L1~L4 管线编排（断点续跑、重新评分）
│   │   ├── dedup.py           # pHash 连拍分组
│   │   └── exporter.py        # 复制/移动/dry-run/XMP/报告
│   ├── scoring/
│   │   ├── deterministic.py   # L1 五个确定性算子 + 辅助量 + 后期建议
│   │   ├── dimensions.py      # 本地画质/构图/美学维度
│   │   ├── subject.py         # YuNet 人脸 / U²-Net 主体信号
│   │   ├── classifier.py      # CLIP（torch / ONNX 双后端）+ 启发式分类（v13）
│   │   ├── iqa.py             # 多模型 pyiqa 子进程推理
│   │   ├── models.py          # 本地模型安装器（优雅降级）
│   │   ├── templates.py       # 分类权重模板 T-v3
│   │   └── fusion.py          # 绝对分/批内分位 + 分类融合 + AI 融合
│   ├── llm/
│   │   ├── provider.py        # OpenAI 兼容 Provider
│   │   ├── prompts.py         # Prompt + JSON Schema
│   │   ├── imageprep.py       # 图片压缩（10MB 限制）
│   │   └── cache.py           # 缓存/限流/成本统计
│   ├── storage/db.py          # SQLite（事务、批量读写、索引）
│   └── server/api.py          # FastAPI
├── web/                       # React + TypeScript 前端
├── demo/photos/               # 19 张演示图库
├── tests/                     # 314 个测试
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
| P8 评分链路优化 | 大库评分可流畅交互 | ✅ 指标读取提速 4.2x、评分写回提速 7.7x；314 项测试通过 |
| P9 分类精度与桌面版对齐 | 桌面安装包含 CLIP，指标接近源码环境 | ✅ ONNX int8 后端：cos 召回 92.4% / 日常误判 12.1%（源码 92.6% / 11.0%，纯启发式 86.4% / 15.9%） |

### 桌面版打包（Windows / macOS）

```bash
pip install pyinstaller pywebview onnxruntime
# CLIP 模型不进 git（*.onnx 已忽略），打包前先导出一次（约 30 秒，需 torch/open_clip/onnx）
.venv/Scripts/python.exe tools/export_clip_onnx.py --out-dir photocurator/assets
pyinstaller photocurator.spec --noconfirm --clean
# 产物：dist/PhotoCurator/  （双击 PhotoCurator.exe 即可运行）
```

`photocurator.spec` 会自动带上 `clip_vitb32_visual_int8.onnx`（91 MB）与
`clip_text_bank.npz`（48 KB），并剔除 335 MB 的 fp32 基准模型。
模型缺失或构建环境没装 onnxruntime 时不会报错，打包版自动退回纯启发式分类。

**验证安装包真的用上了 CLIP**（不开窗口、不碰用户数据目录）：

```bash
.venv/Scripts/python.exe tools/smoke_packaged.py --exe dist_v23/PhotoCurator/PhotoCurator.exe
```

它用临时 `PHOTOCURATOR_HOME` + 临时源目录（复制几张原图）启动安装包，
断言 `classifier_status.clip_backend == "clip-onnx"`，再跑一次扫描看分类结果。
`PHOTOCURATOR_NO_WINDOW=1` 是打包版的无窗口开关（CI / 冒烟测试用）。

如果目标目录正被旧版程序占用，**不要强杀进程**，改用独立输出目录即可：

```bash
pyinstaller photocurator.spec --noconfirm --clean \
  --distpath dist_v24 --workpath build_v24
# 产物：dist_v24/PhotoCurator/PhotoCurator.exe（目录约 387 MB，zip 约 180 MB）
```

GitHub Releases 的 Windows `v1.1.0` 预编译包由 `dist_v27/PhotoCurator/` 压缩生成（一键脚本
`tools/package_local.py`：构建前端 → PyInstaller → zip → sha256），包内页面哈希与源码构建产物一致。

macOS 不能从 Windows 交叉编译，因此改用 GitHub Actions：`.github/workflows/build-macos.yml`
在 `macos-15-intel` 与 `macos-15`（Apple Silicon）runner 上构建 `PhotoCurator.app`，
再生成 dmg / zip 并上传到同一个 `v1.1.0` Release。需要重出包时在 Actions 页手动点 **Run workflow**。

- onedir 布局：Windows 的 `PhotoCurator.exe` 约 15 MB、整个目录约 387 MB（含 CLIP int8 模型 91 MB、
  onnxruntime、OpenCV/NumPy 运行时）；macOS 产出 `PhotoCurator.app`，dmg 约 70~97 MB。都不需要用户安装 Python。
- 排除了 `torch` / `open_clip` / `pyiqa` / `rembg`（约 2 GB）——它们是可选模型层。
  **例外**：CLIP int8 视觉编码器 + 预计算文本库（约 91 MB）随包分发，走 `onnxruntime`，桌面版分类精度
  已从纯启发式的 cos 召回 86.4% / 日常误判 15.9% 提升到 92.4% / 12.1%。
  torch / open_clip / pyiqa / rembg 都是函数内惰性导入，未安装时自动降级，主流程不受影响。
- **例外**：YuNet 人脸检测（228 KB）与 PP-HumanSeg 人体分割（6 MB）随包分发，走 `cv2.dnn`，
  人像构图 / 闭眼检测 / 背身 cos 识别在桌面版直接生效；

  U²-Net 只在源码环境可用；pyiqa 虽未打进包，但可在设置里**自主下载**（独立 venv + 权重，约 300MB），
  下载完成后自动启用并由外部 Python 常驻进程推理，主包体积不变。未下载时自动降级不报错。
- **多模型取平均**：MUSIQ 与 CLIP-IQA+ 可**同时勾选**，评分时两者结果取平均；单个模型加载失败不影响另一个参与评分。
  勾选/取消只作用于该模型本身，界面会明确提示「已停用 X，其余模型仍启用」或「全部关闭」。
  配置以 `pyiqa_metrics` 列表为准；旧配置的单值 `pyiqa_metric` 会自动迁移成单元素列表。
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
- 分类一致性：车展样本早期因 Prompt 缺少 `vehicle` 枚举被判为 `general`，已将类别枚举与本地模板对齐；
  Prompt 现为 `review-v5`，加入 Cos 判别特征（非自然发色/头饰/舞台妆/小众服装）与非棕瞳色语义，
  并明确「美瞳不能单独判 Cos」；AI 点评的分类结论会覆写本地分类（人工改判优先级最高）。
  其余差异为花丛/街拍、人像/cos 等语义边界，属正常分歧。

### 分类器大样本评测工具

`tools/` 下提供三件套，避免再次出现小样本过拟合：

```bash
# 1. 全量采集逐张特征 + 混淆矩阵（漫展 Cos / 车展人像标注目录），结果存 eval_results/
python tools/eval_classifier.py collect D:\NIKON\COMIC-20261128\P0~P7  --label cos      # 需逐目录
python tools/eval_classifier.py report  eval_results/v9_final.jsonl
# 2. 单特征 AUC + 决策树规则挖掘 + 5 折交叉验证（需 sklearn）
python tools/analyze_features.py eval_results/v9_final.jsonl
# 3. 离线规则评估：改判据后不用重跑图片（全量重跑约 22 分钟）
python tools/eval_rules.py eval_results/v9_final.jsonl
```

### 分类器标定与验证（v12 / v13）

阈值不再靠「跑一次、抄个数」，而是用可复现脚本在真实图库上端到端标定：

```bash
# 1) 缓存逐张特征（YuNet + 人体分割，慢）与 CLIP 概率（慢），各跑一次
.venv/Scripts/python.exe tools/eval_weak_labels.py collect --out eval_results/weak_v12.jsonl
.venv/Scripts/python.exe tools/eval_clip_binary.py --out eval_results/clip_v12.jsonl
# 2) 用线上同一份融合函数重放，扫 cos 二分阈值（秒级，不重跑模型）
.venv/Scripts/python.exe tools/calibrate_cos_threshold.py \
    --features eval_results/weak_v12.jsonl --clip eval_results/clip_v12.jsonl
# 3) 桌面版后端：导出 ONNX + 文本库，再验证与 PyTorch 的一致性
.venv/Scripts/python.exe tools/export_clip_onnx.py --out-dir photocurator/assets
.venv/Scripts/python.exe tools/verify_clip_onnx.py --limit 60
# 4) 用 ONNX 后端重采 CLIP 概率，确认打包版端到端指标
.venv/Scripts/python.exe tools/eval_clip_binary.py --backend onnx \
    --model clip_vitb32_visual_int8.onnx --out eval_results/clip_onnx_int8.jsonl
```

标定结论（1227 张真实照片，弱标签 cos=1045 / 日常=182）：

- `clip_cos` 单特征 AUC **0.897**（9 分类置信度只有 0.663），所以 cos 扶回必须用独立二分。
- 阈值 `CLIP_COS_BINARY_THRESHOLD=0.80`（配「有人脸 + contrast≤0.55」双门控）：
  端到端 cos 召回 92.6%、日常误判 11.0%，扶回 67 张漫展 cos、误扶 1 张日常。
  放宽到 0.60 只多扶 4 张（+0.4% 召回）却多带 1 张日常误判，且贴近日常样本 p90（0.866），故保留 0.80。
- **不能反向使用**：把启发式强证据（≥9 分）的 cos 用 CLIP 9 分类打回人像，实测挽回 0 张漫展 cos，
  反而把 10 张日常误判放回来（误判率 11.0%→15.9%）。现有「CLIP 高置信直接采信」是有益的。
- 剩余误差基本是弱标签噪声：漫展目录里本身有普通观众/工作人员（CLIP 判人像不算错），
  `test/test2/test3` 等日常目录里有 19 张启发式与 CLIP 都给满置信 cos 的照片（大概率是真戏服）。
- ONNX int8 与 PyTorch 的向量余弦相似度均值 0.990、top1 一致 38/40、端到端类别一致 39/40；
  fp32 ONNX 完全一致（差 0）。int8 端到端 92.4% / 12.1%，比纯启发式仍好一大截。

## 已知限制

1. **分类准确率受素材影响大，判据需按场景标定**。分类器 v9 在 **1690 张真实标注样本**
   （623 张漫展 Cos + 1067 张车展人像）上全量评测：`eval_results/v9_final.jsonl`
   整体准确率 **90.1%**，Cos 召回 **88.8%**、人像召回 **90.9%**。
   早期只在 17 张小样本上调判据导致严重过拟合（真实人像假阳性 47%），已废弃。
   v10 针对新场景 `COMIC-20261005`（高反差货架背景，与 20261128 明亮棚拍不同）补上
   **额前亮发带**判据。v11 修正标注后（该目录实为 **155 张 Cos(94xx~96xx) + 54 张人像(63xx~75xx)**
   混合，此前误当全 Cos）继续加暗光判据：启发式 Cos 段召回 61.5%→68.8%、零回退；
   源码版叠加 CLIP 满置信放行后更高。黑发+暗光+无头饰的 Cos 与人像在像素特征上
   本质不可分，残余误判建议用人工改判或 AI 点评分类覆写。
   v12 引入人体分割（背身/蒙面 cos）与 CLIP 独立二分，v13 让**桌面安装包也用上 CLIP**（ONNX）。
   当前 1227 张真实图库上的 cos 召回 92.6%（PyTorch）/ 92.4%（ONNX int8）、日常误判 cos
   11.0% / 12.1%，漫展误判为场景仅 0.4%；继续调阈值最多再换 0.4% 召回，
   剩下的分歧基本是弱标签噪声（漫展里的普通观众、日常目录里的真戏服）。
   跨场景混淆可用人工改判覆写（优先级最高，不会被 AI 覆盖）。
2. **默认使用绝对分，分数不随批次变化**。每个指标按自身量纲归一到 0~1 后直接作为质量分，
   同一张照片在任何批次、隔天重评都得到相同分数。顶部「评分模式」按钮可切到「批次相对分」，
   它适合「从一批里挑最好的」，但批次成员变化会让所有照片的分数一起重排。
   「扣分原因」只描述偏弱子项，不臆测成因（高 ISO / 脱焦等需人工确认）；
   噪声估计只在平坦区取样，纹理少但干净的人像不会被误判为"噪声偏重"。
   「评分模式」弹窗里还能调整 AI 点评权重与各本地画质模型的权重（默认等权取平均）；
   切换评分模式或调整模型权重后需点一次「重新评分」才会刷新历史分数。
3. pyiqa 未安装时模型层降级为本地维度，感知质量分精度下降；
4. 大模型点评依赖联网，**默认模型 `MiniMax-M3.1-Flash`**（2026-10 发布，原生多模态、速度约为 M3 的 3 倍，
   输入 ¥1/输出 ¥4 每百万 token；M3 为 ¥4.2/¥4.2，可在设置页随时切换）。M3 单张实测 12~49 秒（19 张共 6分43秒，
   约 2.9k tokens/张），Flash 预计 5~15 秒。界面成本估算按模型名自动取单价，实际以账号账单为准。
   Prompt 版本为 `review-v5`（含 Cos 判别特征与非棕瞳色语义），缓存命中不重复计费；Token Plan 额度耗尽时会明确报错并降级。
   注意：**缓存 key 含模型名**，首次切到 Flash 时历史点评会失效一次，需重新点评，之后命中缓存恢复秒回。
   感觉「点评变慢」通常是这三个原因叠加：① 扫描勾选大模型后改为**对本批全部照片**点评（旧版只评 Top-N=30 张），
   张数变多总时长自然变长；② Prompt 升到 v4 后缓存 key 变化，**历史点评一次性全部失效**，需重新请求；
   ③ 逐张串行 + 默认 QPS=2，遇到 429 会退避等待。已做的优化：图片改为按张惰性准备（缓存命中完全不解码原图）、
   输出上限 6000→2000 token、429 退避 2/4/8s→1/2/4s，并在等待期间持续显示百分比进度；
5. 本工具**不做非破坏式编辑**，后期建议是文字，不自动改图。

## 许可

本项目代码 MIT。第三方组件与模型权重的许可详见 [MODEL_POLICY.md](MODEL_POLICY.md)。
