# 模型许可与来源清单（MODEL_POLICY）

> 借鉴 `Arkalogy/best-photo-picker` 的做法：不随安装包分发模型，首次使用时按需下载，
> 显式告知名称、体积、来源与许可证，并做 SHA256 校验。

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

| 模型 | 来源 | 体积 | 许可 | 可商用 | 获取方式 |
|---|---|---|---|---|---|
| CLIP ViT-B/32 (`openai`) | [timm/vit_base_patch32_clip_224.openai](https://huggingface.co/timm/vit_base_patch32_clip_224.openai) | ~350 MB | MIT（OpenAI 原始权重） | ✅ | 首次使用时自动下载（`HF_ENDPOINT=https://hf-mirror.com` 国内镜像） |
| pyiqa `topiq_nr` | [chaofengc/IQA-PyTorch](https://github.com/chaofengc/IQA-PyTorch) | ~120 MB | **需逐个核对** | ⚠️ | 可选；商用前需核对具体权重许可 |
| pyiqa `clipiqa+` | 同上 | ~600 MB | **需逐个核对** | ⚠️ | 同上 |
| pyiqa `nima` | 同上 | ~90 MB | **需逐个核对** | ⚠️ | 同上 |
| YuNet `face_detection_yunet_2023mar` | [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | 228 KB | Apache-2.0 | ✅ | 随仓库分发（`photocurator/assets/`），随安装包打包，无需联网 |

### 3.1 明确规避的受限权重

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
| MiniMax M3 | 语义点评 / 后期建议 | 商业 API | 通过 OpenAI 兼容接口调用；API Key 只存服务端内存 |

**数据流向**：只有用户**主动触发**点评的候选集照片会被压缩后上传到 MiniMax；
默认只跑 Top-N 候选 + 阈值边界，不做全量上传。用户可在界面关闭该功能。

## 5. 校验

模型下载后应做 SHA256 校验。当前实现：

- CLIP / pyiqa 权重由各自官方下载器负责完整性校验（HF 使用 etag + blob 哈希）；
- `requirements.lock` 固定了 Python 包的精确版本；
- 本项目**不**在仓库中存储任何权重文件（`.gitignore` 已排除 `models/`、`*.onnx`、`*.pth`）。

## 6. 变更记录

| 日期 | 变更 |
|---|---|
| 2026-11-26 | 建立初版清单；CLIP ViT-B/32 纳入；pyiqa 权重许可待商用前核对 |
| 2026-11-27 | 新增 YuNet 人脸检测模型（Apache-2.0，228 KB，随包分发），用于阻止花瓣/晚霞被误判人像；明确不引入需授权的 InsightFace，改用 OpenCV Zoo 开源模型 |
