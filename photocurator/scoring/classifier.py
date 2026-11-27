"""L2 分类器：CLIP zero-shot 内容分类。

两种后端，按可用性自动选择：
1. ``open_clip`` / ``transformers`` 的 PyTorch CLIP（已装则用）；
2. 纯 numpy 实现的**轻量启发式分类**（无依赖兜底）。

启发式后端依据可解释的视觉特征（色温、明暗分布、饱和度、边缘密度、肤色占比、
人脸矩形检测）给出类别与置信度。精度不如 CLIP，但**离线零依赖**，
且分类结果永远带可解释依据，不会给出无法追溯的判断。

分类结果缓存进 SQLite，用户改判类别后重算总分时**不重跑模型**。
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .templates import (
    CLASS_FALLBACK_PROMPT,
    CLASS_NEGATIVE_PROMPTS,
    CLASS_PROMPTS,
)

log = logging.getLogger(__name__)

CLASSIFIER_VERSION = "CLIP-v4"

#: 分类器判定置信度低于此值时，标记为「待确认」，不强行归类
LOW_CONFIDENCE = 0.35

#: OpenCV Zoo 的 YuNet 人脸检测模型（Apache-2.0，228 KB，随包分发）。
#: 来源：https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
#: 用途：花瓣/肤色同色时，避免把花卉误判成人像；仅做「有没有人脸」的硬门控。
YUNET_MODEL = "face_detection_yunet_2023mar.onnx"
_FACE_LOCAL = threading.local()


def _yunet_path() -> Path | None:
    """开发目录与 PyInstaller 冻结目录都能找到模型。"""
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "photocurator" / "assets" / YUNET_MODEL)
    candidates.append(Path(__file__).resolve().parents[1] / "assets" / YUNET_MODEL)
    for p in candidates:
        if p.exists():
            return p
    return None


def _face_detector():
    """每线程一个检测器（OpenCV DNN 对象非线程安全），缺模型时优雅降级。"""
    det = getattr(_FACE_LOCAL, "det", None)
    if det is not None:
        return det
    path = _yunet_path()
    if path is None:
        return None
    try:
        import cv2

        if not hasattr(cv2, "FaceDetectorYN"):
            return None
        det = cv2.FaceDetectorYN.create(
            str(path), "", (320, 320), score_threshold=0.7,
            nms_threshold=0.3, top_k=100,
        )
        _FACE_LOCAL.det = det
        return det
    except Exception as exc:
        log.warning("YuNet 人脸检测不可用：%s", exc)
        return None


def count_faces(image: Image.Image | "np.ndarray") -> int:
    """在 OpenCV 缩放到长边 640 的图上统计人脸数；无模型/异常时返回 0。

    YuNet 对插值方式敏感：PIL.LANCZOS 与 cv2.INTER_LINEAR 的 1px 差异就可能
    让人脸漏检，所以这里统一用 cv2 的缩放路径。
    """
    det = _face_detector()
    if det is None:
        return 0
    try:
        import cv2

        # PIL 与 OpenCV 的 JPEG 解码差异足以让 YuNet 漏检；
        # 有文件路径时统一走 cv2.imdecode，保证与 OpenCV Zoo 的推理前处理一致。
        filename = getattr(image, "filename", None)
        bgr = None
        if filename:
            try:
                bgr = cv2.imdecode(np.fromfile(str(filename), dtype=np.uint8), cv2.IMREAD_COLOR)
            except Exception:
                bgr = None
        if bgr is None:
            rgb = np.asarray(image.convert("RGB")) if isinstance(image, Image.Image) else np.asarray(image)
            bgr = cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2BGR)
        h, w = bgr.shape[:2]
        scale = min(1.0, 640.0 / max(h, w))
        if scale < 1.0:
            bgr = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))),
                             interpolation=cv2.INTER_LINEAR)
        det.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, faces = det.detect(bgr)
        return 0 if faces is None else int(len(faces))
    except Exception:
        return 0


@dataclass(slots=True)
class ClassificationResult:
    """分类结果。"""

    categories: list[tuple[str, float]] = field(default_factory=list)
    backend: str = "heuristic"
    error: str | None = None
    #: YuNet 检出的人脸数：0 表示「没有真实人脸」，用于压掉花瓣/肤色同色误判
    face_count: int = 0
    face_support: bool = False

    @property
    def primary(self) -> str:
        return self.categories[0][0] if self.categories else "general"

    @property
    def confidence(self) -> float:
        return self.categories[0][1] if self.categories else 0.0

    def as_dict(self) -> dict[str, object]:
        return {
            "categories": self.categories,
            "backend": self.backend,
            "error": self.error,
            "face_count": self.face_count,
            "primary": self.primary,
            "confidence": self.confidence,
        }


# ---------------------------------------------------------------------------
# 启发式特征提取
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class VisualFeatures:
    """用于启发式分类的可解释视觉特征。"""

    mean_rgb: tuple[float, float, float]
    saturation: float
    brightness: float
    contrast: float
    warm_ratio: float
    edge_density: float
    skin_ratio: float
    face_like: float
    sky_ratio: float
    green_ratio: float
    dark_ratio: float
    highlight_ratio: float
    face_count: int
    #: YuNet 检出人脸，或肤色像素构成居中的单一椭圆块（合成/低清人像兜底）
    face_support: bool
    petal_ratio: float


def extract_features(img: Image.Image) -> VisualFeatures:
    """提取启发式分类所需的视觉特征。"""
    import cv2

    work = img.convert("RGB")
    work.thumbnail((640, 640), Image.Resampling.LANCZOS)
    arr = np.asarray(work, dtype=np.float32)
    gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2HSV)

    mean_rgb = tuple(float(x) for x in arr.reshape(-1, 3).mean(axis=0))
    saturation = float(hsv[:, :, 1].mean() / 255.0)
    brightness = float(gray.mean() / 255.0)
    contrast = float(gray.std() / 128.0)

    # 肤色检测（YCrCb 椭圆模型，经典启发式）
    ycrcb = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2YCrCb)
    lo = np.array([0, 133, 77], dtype=np.uint8)
    hi = np.array([255, 180, 135], dtype=np.uint8)
    skin = cv2.inRange(ycrcb, lo, hi)
    skin_ratio = float(np.count_nonzero(skin) / skin.size)

    # 暖色像素占比（R > B）
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    warm_ratio = float(np.count_nonzero(r > b + 12) / arr.shape[0] / arr.shape[1])
    green_ratio = float(np.count_nonzero(g > r + 10) / arr.shape[0] / arr.shape[1])

    # 边缘密度（细节量）
    edges = cv2.Canny(gray, 60, 160)
    edge_density = float(np.count_nonzero(edges) / edges.size)

    # 天空检测：**必须排除肤色像素**。
    # 否则室内人像（浅色背景 + 上部亮）会被误判成「天空」，导致人像被分类为风景。
    # 天空的三个必要条件：位于上部 1/3、高亮、蓝通道明显高于红通道。
    top_h = max(1, gray.shape[0] // 3)
    top = gray[:top_h, :]
    top_b = b[:top_h, :]
    top_r = r[:top_h, :]
    sky = np.logical_and(top > 170, top_b > 120)
    # 去掉肤色区域
    sky = np.logical_and(sky, skin[:top_h, :] == 0)
    # 蓝通道要比红通道明显高（真天空是偏蓝的，浅色墙皮不是）
    sky = np.logical_and(sky, top_b.astype(np.int16) - top_r.astype(np.int16) > 10)
    sky_ratio = float(np.count_nonzero(sky) / max(1, sky.size))

    dark_ratio = float(np.count_nonzero(gray <= 40) / gray.size)
    highlight_ratio = float(np.count_nonzero(gray >= 245) / gray.size)

    # 真实人脸（YuNet，OpenCV Zoo）：花瓣/橙红物体与肤色同色时，
    # YCrCb 肤色检测会误报，用人脸检测做硬门控。
    face_count = count_faces(img)
    face_support = face_count > 0
    if not face_support and skin_ratio > 0.05:
        # 低清/合成人像 YuNet 可能检不出，但肤色会形成一个居中的大椭圆连通块；
        # 花瓣通常是多个小块或细长色带，不会同时满足这些几何条件。
        n_comp, labels, stats, centroids = cv2.connectedComponentsWithStats(skin, 8)
        if n_comp > 1:
            areas = stats[1:, cv2.CC_STAT_AREA]
            idx = int(np.argmax(areas)) + 1
            bw = int(stats[idx, cv2.CC_STAT_WIDTH])
            bh = int(stats[idx, cv2.CC_STAT_HEIGHT])
            cx = float(centroids[idx, 0]) / arr.shape[1]
            cy = float(centroids[idx, 1]) / arr.shape[0]
            face_support = bool(
                areas[idx - 1] > 0.006 * skin.size
                and areas[idx - 1] > 0.60 * np.count_nonzero(skin)
                and 0.55 < bw / max(bh, 1) < 1.70
                and 0.20 < cx < 0.80 and 0.10 < cy < 0.70
            )

    # 花瓣色占比：粉/红/橙黄的高饱和像素。花草规则只在无人脸时生效。
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    petal = (
        (((hue >= 150) | (hue <= 25)) & (sat > 50) & (val > 100))
    )
    petal_ratio = float(np.count_nonzero(petal) / petal.size)

    # 人脸粗判：肤色占比适中 + 中部集中 + 边缘密度低
    face_like = float(np.clip(skin_ratio * 3.0, 0.0, 1.0))

    return VisualFeatures(
        mean_rgb=mean_rgb,
        saturation=saturation,
        brightness=brightness,
        contrast=contrast,
        warm_ratio=warm_ratio,
        edge_density=edge_density,
        skin_ratio=skin_ratio,
        face_like=face_like,
        sky_ratio=sky_ratio,
        green_ratio=green_ratio,
        dark_ratio=dark_ratio,
        highlight_ratio=highlight_ratio,
        face_count=face_count,
        face_support=face_support,
        petal_ratio=petal_ratio,
    )


def heuristic_classify(img: Image.Image) -> ClassificationResult:
    """基于可解释特征的启发式分类。"""
    f = extract_features(img)
    scores: dict[str, float] = {}

    # 肤色证据必须有人脸支撑：橙红花瓣、晚霞、车身反光都会落入 YCrCb 肤色区间。
    skin = f.skin_ratio if f.face_support else min(f.skin_ratio, 0.015)
    # 人像 / cos：肤色占比是主信号
    scores["portrait"] = 0.25 + skin * 3.2 + f.face_like * 0.35
    scores["cos"] = 0.12 + skin * 2.0 + f.saturation * 0.5 + f.contrast * 0.3
    # 花草：花瓣色 + 绿色背景 + 无人脸
    scores["flower"] = (
        0.02 + f.petal_ratio * 1.8 + f.green_ratio * 0.35
        + (0.25 if f.face_count == 0 else 0.0)
    )
    # 风景：天空 + 绿色 + 高饱和 + 中低细节密度
    # 注意：树林/湖泊这类「满屏绿植」画面的边缘密度也很高（树叶），但不能
    # 因此判成微距或建筑，所以这里对高绿色额外加权。
    green_scene = f.green_ratio > 0.35
    # 有人脸时不做「满屏绿植」加成——否则泼水/树下人像会因背景绿被判成风景。
    # 花瓣色块明确时（花草特写）不叠加绿植加成，否则花草会被判成风景
    green_landscape = green_scene and f.face_count == 0 and f.petal_ratio <= 0.04
    scores["landscape"] = (
        0.10 + f.sky_ratio * 1.5 + f.green_ratio * 1.2 + f.saturation * 0.6
        + (0.85 * f.green_ratio if green_landscape else 0.0)
    )
    # 建筑：低饱和 + 高边缘密度（直线结构）+ 少天空。
    # 硬约束：大量绿色植被或已检出人脸时不可能是建筑（水花/树冠同样有高边缘密度）。
    scores["architecture"] = 0.05 + f.edge_density * 4.0 + (1 - f.saturation) * 0.6
    if green_scene:
        scores["architecture"] -= 1.30 * f.green_ratio
    if f.face_count > 0:
        scores["architecture"] -= 1.10
    # 夜景：暗 + 高对比 + 高光点
    scores["night"] = 0.05 + f.dark_ratio * 1.4 + f.highlight_ratio * 2.5 + (1 - f.brightness) * 0.8
    # 街拍：中等细节 + 中等饱和 + 不居中的强对比
    scores["street"] = 0.15 + f.edge_density * 1.8 + f.contrast * 0.6 - abs(f.saturation - 0.4) * 0.4
    # 微距：高细节密度 + 高饱和 + 极低天空。
    # 但「满屏绿植」（树林、草丛）同样高边缘密度，绝非微距；真微距是单个
    # 小物体的极近特写，主体占比大、背景虚化，绿色占比通常不高。
    scores["macro"] = 0.02 + f.edge_density * 3.0 + f.saturation * 0.8 + (1 - f.sky_ratio) * 0.3
    if green_scene:
        scores["macro"] -= 1.40 * f.green_ratio
    scores["general"] = 0.30

    # ---- 判别式修正：解决「cos 被判成人像」「街拍被判成夜景」两类混淆 ----
    #
    # 纯加权和的局限：cos 与 portrait 的特征几乎同源（都是人脸），
    # 靠肤色占比无法区分；street 与 night 也都偏暗。
    # 这里用**互斥判别规则**做修正，规则基于可解释的图像证据：
    #
    # 1) cos 特征：人脸 + **高饱和 + 高对比 + 干净背景**（棚拍/影棚感）
    #    判据：肤色占比高 且 饱和度高于人像典型值 且 对比强
    # 2) street 特征：**中等亮度 + 中等细节 + 强线性结构（建筑/街道）**
    #    判据：亮度在 0.25~0.65 且 边缘密度高 且 暗部占比不高
    # 3) night 特征：**暗部占比大 + 高光点密集**（点状光源）
    #    判据：暗部占比 > 0.35 或 高光点占比高且整体暗
    # 4) architecture：边缘密度极高（规则矩形网格）+ 天空占比高
    #    判据：边缘密度 > 0.10 且 肤色占比低

    skin_high = skin > 0.10
    saturated = f.saturation > 0.42
    contrasty = f.contrast > 0.38
    # 边缘密度是区分「特写主体」与「场景」的关键：
    # 人脸特写/微距的主体内部平滑、背景干净 → 边缘密度低；
    # 建筑/街拍/风景 → 边缘密度高。
    smooth_subject = f.edge_density < 0.035

    # 1) 人像 / cos：有人脸（YuNet 硬检出优先，肤色阈值只是兜底）
    has_face = skin_high or f.face_count > 0
    if has_face:
        scores["portrait"] += 0.95 if skin_high else 0.75
        scores["general"] -= 0.35
        scores["landscape"] -= 0.55
        scores["architecture"] -= 0.55
        scores["night"] -= 0.55
        scores["street"] -= 0.45

    # 2) cos：人脸 + 高饱和 + 强反差 + 暖色调（棚拍妆造特征）
    if f.face_support and skin_high and saturated and contrasty and f.warm_ratio > 0.25:
        scores["cos"] += 1.30
        scores["portrait"] -= 0.75
        scores["general"] -= 0.30

    # 3) 风景：天空 + 绿色植被
    if f.sky_ratio > 0.08 and f.green_ratio > 0.10:
        scores["landscape"] += 1.05
        scores["architecture"] -= 0.45
        scores["night"] -= 0.40
        scores["portrait"] -= 0.40
        scores["street"] -= 0.30

    # 4) 建筑：规则网格（高边缘密度）+ 无肤色 + 有天空 + 无大片绿色/人脸
    if (f.edge_density > 0.03 and f.skin_ratio < 0.05 and f.sky_ratio > 0.05
            and not green_scene and f.face_count == 0):
        scores["architecture"] += 0.95
        scores["landscape"] -= 0.35
        scores["street"] -= 0.45

    # 5) 夜景：整体暗 + 暗部占比极大
    if f.dark_ratio > 0.45 and f.brightness < 0.28:
        scores["night"] += 1.15
        scores["landscape"] -= 0.70
        scores["portrait"] -= 0.70
        scores["street"] -= 0.60
        scores["architecture"] -= 0.60

    # 6) 街拍：中等亮度 + 有场景结构 + 无肤色 + 不太暗
    if (0.18 < f.brightness < 0.72 and not skin_high
            and f.edge_density > 0.006 and f.dark_ratio < 0.30):
        scores["street"] += 0.80
        scores["landscape"] -= 0.30
        scores["architecture"] -= 0.35

    # 7) 微距：极高边缘密度 + 无天空 + 无肤色 + 非满屏绿植
    if (f.edge_density > 0.10 and f.sky_ratio < 0.03 and f.skin_ratio < 0.04
            and not green_scene):
        scores["macro"] += 0.95
        scores["architecture"] -= 0.50
        scores["street"] -= 0.45

    # 7b) 满屏绿植（树林/草丛/湖泊岸边）：明确判为风景，压掉微距/建筑/街拍。
    if green_landscape and f.green_ratio > 0.5:
        scores["landscape"] += 0.95
        scores["macro"] -= 0.90
        scores["architecture"] -= 0.70
        scores["street"] -= 0.35

    # 8) 特写主体（边缘密度极低 + 有人脸）：强化人像判定
    if smooth_subject and skin_high:
        scores["portrait"] += 0.35
        scores["macro"] -= 0.40

    # 9) 花草：花瓣色块 + 绿色背景 + 无人脸。
    #    橙红玫瑰在 YCrCb 里几乎全是「肤色」，所以必须先由 YuNet 确认没有人脸。
    if f.face_count == 0 and f.petal_ratio > 0.04 and f.green_ratio > 0.15:
        scores["flower"] += 1.05
        scores["portrait"] -= 1.20
        scores["cos"] -= 1.20
        scores["architecture"] -= 0.35
        scores["street"] -= 0.25

    # 归一化成概率
    arr = np.array(list(scores.values()), dtype=np.float64)
    arr = arr - arr.min() + 1e-6
    probs = arr / arr.sum()

    ordered = sorted(zip(scores.keys(), probs.tolist(), strict=True),
                     key=lambda kv: kv[1], reverse=True)
    top = [(c, float(p)) for c, p in ordered[:3]]

    # 置信度重算：softmax 后 top1 概率通常只有 0.2~0.4，恒低于阈值会让
    # 几乎所有照片都降级为 general（实测如此）。这里改用**相对优势**：
    # top1 概率 / top2 概率 的比值，映射到 0~1，反映「分类有多确定」。
    if len(top) >= 2 and top[1][1] > 1e-9:
        advantage = top[0][1] / top[1][1]          # >1 越大越确定
        certainty = float(np.clip((advantage - 1.0) / 1.5, 0.0, 1.0))
        # 与原始概率取较大者，避免「概率虽小但明显领先」被误判
        top[0] = (top[0][0], max(top[0][1], 0.35 + 0.65 * certainty))

    # 置信度过低时降级为 general（绝不强行归类）
    if top[0][1] < LOW_CONFIDENCE:
        top = [("general", 1.0 - top[0][1]), top[0]]

    return ClassificationResult(
        categories=top, backend="heuristic",
        face_count=f.face_count, face_support=f.face_support,
    )


# ---------------------------------------------------------------------------
# CLIP 后端（若环境已装）
# ---------------------------------------------------------------------------
class ClipClassifier:
    """CLIP zero-shot 分类器（PyTorch 后端）。

    未安装依赖或权重未就绪时 ``available`` 为 False，上层自动回退到启发式分类器。

    **权重来源**：默认走 HuggingFace 镜像（``HF_ENDPOINT=https://hf-mirror.com``），
    国内网络可用。模型不随安装包分发，首次使用时按需下载（约 350 MB），
    下载位置在 ``~/.cache/huggingface/hub``。
    """

    def __init__(self, model_name: str = "ViT-B-32") -> None:
        self.model_name = model_name
        self._model = None
        self._preprocess = None
        self._text_features = None
        self._tokenizer = None
        self._error: str | None = None
        self._probed = False
        self._lock = threading.Lock()

    def _probe(self) -> None:
        self._probed = True
        try:
            import torch
            import open_clip
            from open_clip import tokenize

            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            # open_clip 的 'openai' 预训练标签用 QuickGELU，但 ViT-B-32 的
            # 配置默认是 GELU —— 官方对此会发 UserWarning。CLIP 权重本身
            # 是按 QuickGELU 训练的，不处理会有精度损失，这里显式对齐。
            import warnings

            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*QuickGELU.*")
                model, _, preprocess = open_clip.create_model_and_transforms(
                    self.model_name, pretrained="openai", quick_gelu=True,
                )
            model.eval()

            # 文本特征一次性编码并缓存：
            #   索引 0..n-1 → 各具体类别的正向提示
            #   索引 n..2n-1 → 各具体类别的反向提示（用于抑制误分类）
            #   索引 2n    → 通用兜底提示（不与具体类别竞争）
            self._class_keys = list(CLASS_PROMPTS.keys())
            texts: list[str] = []
            for key in self._class_keys:
                texts.append(CLASS_PROMPTS[key])
            for key in self._class_keys:
                texts.append(CLASS_NEGATIVE_PROMPTS.get(key, ""))
            texts.append(CLASS_FALLBACK_PROMPT)

            with torch.no_grad():
                tokens = tokenize(texts)
                feats = model.encode_text(tokens)
                feats = feats / feats.norm(dim=-1, keepdim=True)

            self._model = model
            self._preprocess = preprocess
            self._tokenizer = tokenize
            self._text_features = feats
            self._error = None
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"[:300]

    @property
    def available(self) -> bool:
        if not self._probed:
            with self._lock:
                if not self._probed:
                    self._probe()
        return self._model is not None

    @property
    def error(self) -> str | None:
        if not self._probed:
            with self._lock:
                if not self._probed:
                    self._probe()
        return self._error

    def classify(self, img: Image.Image) -> ClassificationResult:
        """CLIP zero-shot 分类（两阶段：具体类别竞争 → 通用兜底）。

        **为什么通用类别不参与竞争**：如果把 "a general photograph" 和具体类别
        一起做 softmax，它会匹配一切并抢走所有模糊样本（实测准确率从 38% 掉到
        10/16 里的 6/16）。所以这里先在**具体类别之间**竞争，再用通用提示做
        阈值判断：只有当最优具体类别的绝对相似度明显高于通用提示时，才判定为
        具体类别，否则落到 general。
        """
        if not self.available:
            return ClassificationResult(categories=[], backend="unavailable", error=self.error)
        try:
            import torch

            n = len(self._class_keys)
            with torch.no_grad():
                tensor = self._preprocess(img).unsqueeze(0)
                feat = self._model.encode_image(tensor)
                feat = feat / feat.norm(dim=-1, keepdim=True)
                # 与所有提示的余弦相似度（未做 softmax，保留原始尺度）
                sims = (feat @ self._text_features.T).squeeze(0)

            pos = sims[:n]                      # 各具体类别正向提示
            neg = sims[n:2 * n]                  # 各具体类别反向提示

            # 类别得分 = 正向相似度 - 0.5 × 反向相似度（抑制误分类）
            scores = (pos - 0.5 * neg).tolist()

            # **只用具体类别做 softmax**。CLIP 的绝对余弦相似度受提示写法
            # 影响很大：无论写多具体的描述，「a random photo of an unrelated
            # everyday subject」这类通用描述的相似度总是更高
            # （实测 0.18~0.23，而具体类别只有 0.08~0.18）。
            # 所以「与通用提示比大小」不是可靠的判据，
            # **类别之间的相对排序**才是 —— 这也是 zero-shot 的标准做法。
            arr = np.asarray(scores, dtype=np.float64)
            exp = np.exp((arr - arr.max()) * 25.0)   # 温度 25 放大差异
            probs = exp / exp.sum()

            order = sorted(range(n), key=lambda i: probs[i], reverse=True)
            best_i = order[0]
            best_p = float(probs[best_i])
            second_p = float(probs[order[1]]) if n > 1 else 0.0

            # 置信度：top1/top2 的相对优势。
            # **不因 top1 绝对概率低而降级** —— 实测正确类别的 top1 概率
            # 常在 0.12~0.49 之间（题材越接近越难分），但排名仍然正确；
            # 真正该降级的是「top1 与 top2 势均力敌」的情况。
            advantage = best_p / max(second_p, 1e-9)
            certainty = float(np.clip((advantage - 1.0) / 1.2, 0.0, 1.0))
            confidence = float(np.clip(0.30 + 0.70 * certainty, 0.0, 1.0))

            # top1 与 top2 几乎并列 → 无法确定类别，落 general（绝不强行归类）
            if advantage < 1.05 or confidence < 0.30:
                return ClassificationResult(
                    categories=[("general", 0.35), (self._class_keys[best_i], 0.3)],
                    backend="clip",
                )

            top = [
                (self._class_keys[best_i], confidence),
                (self._class_keys[order[1]], float(np.clip(1.0 - confidence, 0.05, 0.6)))
                if n > 1 else ("general", 0.3),
            ]
            return ClassificationResult(categories=top, backend="clip")
        except Exception as exc:
            return ClassificationResult(
                categories=[], backend="error", error=f"{type(exc).__name__}: {exc}"[:300]
            )

    def embed(self, img: Image.Image) -> list[float] | None:
        """取 CLIP 图像向量（用于语义相似度聚类）。"""
        if not self.available:
            return None
        try:
            import torch

            with torch.no_grad():
                tensor = self._preprocess(img).unsqueeze(0)
                feat = self._model.encode_image(tensor)
                feat = feat / feat.norm(dim=-1, keepdim=True)
            return [float(x) for x in feat.squeeze(0).tolist()]
        except Exception:
            return None


_CLIP: ClipClassifier | None = None


def get_clip() -> ClipClassifier:
    global _CLIP
    if _CLIP is None:
        _CLIP = ClipClassifier()
    return _CLIP


def classify_image(img: Image.Image, prefer_clip: bool = True) -> ClassificationResult:
    """分类入口：**混合策略** —— CLIP 语义 + 启发式几何证据互补。

    实测（19 张合成图库）：

    - 纯 CLIP：62%（风景/建筑/夜景置信 0.67~1.00，人像/cos/街拍易混）
    - 纯启发式：62%（靠肤色占比、天空检测、边缘密度等几何证据）

    两者的**强项不重叠**：CLIP 擅长识别「有明确视觉语义」的题材（建筑、夜景），
    启发式擅长用「肤色占比 + 天空检测」区分人像与风景。
    所以这里把两者结合：

    1. CLIP 置信度高（>= 0.6）→ 直接采信；
    2. CLIP 不可用或置信度低 → 用启发式结果；
    3. 两者结论一致 → 置信度取较高者（互相印证）；
    4. 两者冲突 → 取**启发式**结果，但保留 CLIP 的次选项。

    冲突时偏向启发式，是因为启发式基于像素级几何证据（肤色占比、边缘密度、
    暗部占比），判别边界更硬；而 CLIP 在细分题材（cos vs 人像、街拍 vs 夜景）
    上的排序本身就接近势均力敌。
    """
    heuristic = heuristic_classify(img)

    if not prefer_clip:
        return heuristic

    clip = get_clip()
    if not clip.available:
        return heuristic

    clip_res = clip.classify(img)
    if not clip_res.categories:
        return heuristic

    clip_cat, clip_conf = clip_res.categories[0]
    heur_cat, heur_conf = heuristic.categories[0]

    # 硬证据优先：YuNet 没检出人脸，就不允许 CLIP 把花瓣/晚霞判成人像或 Cos。
    if not heuristic.face_support and clip_cat in ("portrait", "cos") and heur_cat != clip_cat:
        return ClassificationResult(
            categories=[(heur_cat, max(heur_conf, 0.55))] + heuristic.categories[1:],
            backend="clip+heuristic", face_count=0,
        )
    # 花草证据明确时，优先于 CLIP 的相近题材（macro/landscape/architecture）。
    if heur_cat == "flower" and clip_cat in ("macro", "landscape", "architecture", "portrait", "cos"):
        return ClassificationResult(
            categories=[(heur_cat, max(heur_conf, 0.60))] + heuristic.categories[1:],
            backend="clip+heuristic", face_count=heuristic.face_count,
        )

    # 真实人脸硬门控：YuNet 检出人脸时，绝不允许 CLIP 把照片判成建筑/微距/夜景。
    # （泼水、运动等场景 CLIP 常被水花/背景误导成 street/architecture。）
    if heuristic.face_count > 0 and clip_cat in (
        "architecture", "macro", "night", "landscape", "street", "vehicle"
    ):
        fallback = "portrait" if "portrait" in [c for c, _ in heuristic.categories] else heur_cat
        if fallback in ("architecture", "macro", "night"):
            fallback = "portrait"
        return ClassificationResult(
            categories=[(fallback, max(heur_conf, 0.55))] + clip_res.categories[1:],
            backend="clip+heuristic", face_count=heuristic.face_count,
        )

    # CLIP 很有把握 → 直接采信
    if clip_conf >= 0.50:
        return ClassificationResult(
            categories=clip_res.categories, backend="clip+heuristic",
            face_count=heuristic.face_count,
        )

    # 两者一致 → 互相印证，置信度取较高者
    if clip_cat == heur_cat:
        return ClassificationResult(
            categories=[(clip_cat, max(clip_conf, heur_conf))] + heuristic.categories[1:],
            backend="clip+heuristic",
        )

    # 冲突 → 采信启发式（几何证据更硬），并保留 CLIP 的判断供界面参考
    merged = [(heur_cat, max(heur_conf, 0.40))]
    for cat, conf in clip_res.categories:
        if cat != heur_cat:
            merged.append((cat, float(conf)))
            break
    return ClassificationResult(categories=merged[:3], backend="clip+heuristic")


def classifier_status() -> dict[str, object]:
    clip = get_clip()
    return {
        "clip_available": clip.available,
        "clip_error": clip.error,
        "fallback": "heuristic",
        "version": CLASSIFIER_VERSION,
        "categories": list(CLASS_PROMPTS.keys()),
    }
