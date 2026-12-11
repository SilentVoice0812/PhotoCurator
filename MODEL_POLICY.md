# 模型许可与来源清单（MODEL_POLICY）

> 借鉴 `Arkalogy/best-photo-picker` 的做法：每个模型都显式告知名称、体积、来源与许可证。
> 当前策略：**只把许可宽松（Apache-2.0 / MIT）、体积可控的模型随安装包分发**（离线可用），
> 其余（torch 系权重）一律按需下载，下载前在界面上告知体积与来源。
> 各模型在本项目里的具体作用见 README 的 [模型清单](README.md#模型清单哪些随包哪些要下载)。

## 1. 本项目代码

| 项 | 许可 | 说明 |
|---|---|---|
| `photocurator/` 源码 | MIT | 本项目自有代码 |
| `web/` 前端 | MIT | React + TypeScript |

## 2. 直接依赖的第三方库

| 组件 | 用途 | 许可 | 是否可商用 | 备注 |
|---|---|---|---|---|
| [Pillow](https://github.com/python-pillow/Pillow) | 图像解码 / 缩略图 | MIT-CMU | ✅ | |
| [OpenCV](https://github.com/opencv/opencv) | 确定性算子 | Apache-2.0 | ✅ | 用 `opencv-python-headless` |
| [NumPy](https://github.com/numpy/numpy) | 数值计算 | BSD-3 | ✅ | |
| [imagehash](https://github.com/JohannesBuchner/imagehash) | pHash / dHash | BSD-2 | ✅ | |
| [FastAPI](https://github.com/tiangolo/fastapi) | 服务端 | MIT | ✅ | |
| [Uvicorn](https://github.com/encode/uvicorn) | ASGI 服务器 | BSD-3 | ✅ | |
| [httpx](https://github.com/encode/httpx) | HTTP 客户端 | BSD-3 | ✅ | |
| [rawpy](https://github.com/letmaik/rawpy) | RAW 解码 | LGPL-3.0 | ✅ | 可选依赖 |
| [pillow-heif](https://github.com/bigcat88/pillow_heif) | HEIC 解码 | LGPL-3.0 | ✅ | 可选依赖 |
| [open_clip](https://github.com/mlfoundations/open_clip) | CLIP 分类 | MIT | ✅ | 可选依赖；权重许可另见下 |

## 3. 模型权重

### 3.1 随安装包分发（`photocurator/assets/`）

| 模型 | 来源 | 体积 | 许可 | 可商用 | 获取方式 |
|---|---|---|---|---|---|
| YuNet `face_detection_yunet_2023mar` | [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | 228 KB | Apache-2.0 | ✅ | 随仓库分发、随安装包打包，无需联网 |
| PP-HumanSeg `human_segmentation_pphumanseg_2023mar` | [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/human_segmentation_pphumanseg) | 约 6 MB | Apache-2.0 | ✅ | 同上 |
| CLIP ViT-B/32 视觉编码器（int8） | 本项目由 open_clip `ViT-B-32` / `pretrained="openai"` 导出并动态量化（`tools/export_clip_onnx.py`） | 91 MB | MIT（OpenAI 原始权重） | ✅ | 随仓库分发、随安装包打包；fp32 基准（335 MB）只用于校验，不入库、不打包 |
| CLIP 提示文本库 `clip_text_bank.npz` | 本项目由 `scoring/templates.py` 生成 | 48 KB | 本项目自有 | ✅ | 同上 |

### 3.2 按需下载（不随包）

| 模型 | 来源 | 体积 | 许可 | 可商用 | 获取方式 |
|---|---|---|---|---|---|
| CLIP ViT-B/32（PyTorch 权重） | [timm/vit_base_patch32_clip_224.openai](https://huggingface.co/timm/vit_base_patch32_clip_224.openai) | ~350 MB | MIT（OpenAI 原始权重） | ✅ | 源码环境首次使用时自动下载（`HF_ENDPOINT=https://hf-mirror.com` 国内镜像）；桌面版用随包的 int8 ONNX，不需要它 |
| pyiqa `musiq`（KonIQ-10k） | [chaofengc/IQA-PyTorch-Weights](https://huggingface.co/chaofengc/IQA-PyTorch-Weights) 的 `musiq_koniq_ckpt-e95806b9.pth` | 104 MB | **需逐个核对** | ⚠️ | 可选；设置里一键下载到 `~/.cache/torch/hub/pyiqa/` |
| pyiqa `clipiqa+` | 同上（learned prompts 约 17 KB + HF 缓存里的 OpenAI CLIP RN50） | ~244 MB | **需逐个核对** | ⚠️ | 同上 |
| rembg `u2netp`（U²-Net） | [danielgatis/rembg](https://github.com/danielgatis/rembg)，落在 `~/.rembg/models/u2netp/u2netp.onnx` | ~4.7 MB | rembg MIT / U²-Net 原始权重 Apache-2.0 | ✅ | 仅源码环境（`pip install rembg onnxruntime`） |

### 3.3 明确规避的受限权重

| 权重 | 原因 | 本项目处理 |
|---|---|---|
| InsightFace `buffalo_l` | 仅限非商业研究 | **不引入**。改用 Apache-2.0 的 OpenCV Zoo YuNet 做有无人脸的硬门控（见方案 P8） |
| Facet 默认权重集 | 部分为 CC BY-NC-SA / 研究专用 | **不引入**，仅借鉴其「分类加权评分」设计思路 |
| `improved-aesthetic-predictor` 裸 `.pth` | 2023 年后停更、无版本管理 | **不引入**，改用 pyiqa 内置权重 |

> **商用前必做**：逐个核对 pyiqa 各权重的 LICENSE 文件，把
> `MODEL_POLICY.md` 表格中的「⚠️」全部改为「✅」或替换成宽松许可的权重。

## 4. 大模型服务

| 服务 | 用途 | 许可 | 备注 |
|---|---|---|---|
| MiniMax（OpenAI 兼容接口，默认 `MiniMax-M3.1-Flash`） | 语义点评 / 后期建议 | 商业 API | API Key 只存服务端内存 |

**数据流向**：只有用户**主动触发**点评的候选集照片会被压缩后上传到 MiniMax；
默认只跑 Top-N 候选 + 阈值边界，不做全量上传。用户可在界面关闭该功能。

## 5. 校验

模型下载后应做 SHA256 校验。当前实现：

- CLIP / pyiqa 权重由各自官方下载器负责完整性校验（HF 使用 etag + blob 哈希）；
- `requirements.lock` 固定了 Python 包的精确版本；
- 随包的 CLIP 文本库带**提示模板 sha1**：与当前 `templates.py` 不一致时后端自动禁用并回退启发式，
  不会静默用旧向量算错分类（见 `tests/test_classifier.py::test_onnx_backend_rejects_stale_text_bank`）；
- 仓库里只入库 `clip_vitb32_visual_int8.onnx`（91 MB，GitHub 单文件上限 100 MB 之内），
  其余权重文件（`*.pth`、`models/`、fp32 基准 ONNX）仍被 `.gitignore` 排除。

## 6. 变更记录

| 日期 | 变更 |
|---|---|
| 2026-11-26 | 建立初版清单；CLIP ViT-B/32 纳入；pyiqa 权重许可待商用前核对 |
| 2026-11-27 | 新增 YuNet 人脸检测模型（Apache-2.0，228 KB，随包分发），用于阻止花瓣/晚霞被误判人像；明确不引入需授权的 InsightFace，改用 OpenCV Zoo 开源模型 |
| 2026-12-10 | 新增 PP-HumanSeg 人体分割（Apache-2.0，约 6 MB，随包分发），补背身/蒙面 cos 的「有没有人」硬证据 |
| 2026-12-11 | 桌面版接入 CLIP：int8 视觉编码器（91 MB）+ 预计算文本库（48 KB）随包分发并入库，替换掉「桌面版只有纯启发式」的状态；pyiqa 权重来源更正为 HF `chaofengc/IQA-PyTorch-Weights`，移除未使用的 `topiq_nr` / `nima` 条目 |
