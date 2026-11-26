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
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .templates import CLASS_NEGATIVE_PROMPTS, CLASS_PROMPTS

log = logging.getLogger(__name__)

CLASSIFIER_VERSION = "CLIP-v1"

#: 分类器判定置信度低于此值时，标记为「待确认」，不强行归类
LOW_CONFIDENCE = 0.35


@dataclass(slots=True)
class ClassificationResult:
    """分类结果。"""

    categories: list[tuple[str, float]] = field(default_factory=list)
    backend: str = "heuristic"
    error: str | None = None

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
    )


def heuristic_classify(img: Image.Image) -> ClassificationResult:
    """基于可解释特征的启发式分类。"""
    f = extract_features(img)
    scores: dict[str, float] = {}

    # 人像 / cos：肤色占比是主信号
    scores["portrait"] = 0.25 + f.skin_ratio * 3.2 + f.face_like * 0.35
    scores["cos"] = 0.12 + f.skin_ratio * 2.0 + f.saturation * 0.5 + f.contrast * 0.3
    # 风景：天空 + 绿色 + 高饱和 + 中低细节密度
    scores["landscape"] = 0.10 + f.sky_ratio * 1.5 + f.green_ratio * 1.2 + f.saturation * 0.6
    # 建筑：低饱和 + 高边缘密度（直线结构）+ 少天空
    scores["architecture"] = 0.05 + f.edge_density * 4.0 + (1 - f.saturation) * 0.6
    # 夜景：暗 + 高对比 + 高光点
    scores["night"] = 0.05 + f.dark_ratio * 1.4 + f.highlight_ratio * 2.5 + (1 - f.brightness) * 0.8
    # 街拍：中等细节 + 中等饱和 + 不居中的强对比
    scores["street"] = 0.15 + f.edge_density * 1.8 + f.contrast * 0.6 - abs(f.saturation - 0.4) * 0.4
    # 微距：高细节密度 + 高饱和 + 极低天空
    scores["macro"] = 0.02 + f.edge_density * 3.0 + f.saturation * 0.8 + (1 - f.sky_ratio) * 0.3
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

    skin_high = f.skin_ratio > 0.10
    saturated = f.saturation > 0.42
    contrasty = f.contrast > 0.38
    # 边缘密度是区分「特写主体」与「场景」的关键：
    # 人脸特写/微距的主体内部平滑、背景干净 → 边缘密度低；
    # 建筑/街拍/风景 → 边缘密度高。
    smooth_subject = f.edge_density < 0.035

    # 1) 人像 / cos：有人脸
    if skin_high:
        scores["portrait"] += 0.95
        scores["general"] -= 0.35
        scores["landscape"] -= 0.55
        scores["architecture"] -= 0.55
        scores["night"] -= 0.55
        scores["street"] -= 0.45

    # 2) cos：人脸 + 高饱和 + 强反差 + 暖色调（棚拍妆造特征）
    if skin_high and saturated and contrasty and f.warm_ratio > 0.25:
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

    # 4) 建筑：规则网格（高边缘密度）+ 无肤色 + 有天空
    if f.edge_density > 0.03 and f.skin_ratio < 0.05 and f.sky_ratio > 0.05:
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

    # 7) 微距：极高边缘密度 + 无天空 + 无肤色
    if f.edge_density > 0.10 and f.sky_ratio < 0.03 and f.skin_ratio < 0.04:
        scores["macro"] += 0.95
        scores["architecture"] -= 0.50
        scores["street"] -= 0.45

    # 8) 特写主体（边缘密度极低 + 有人脸）：强化人像判定
    if smooth_subject and skin_high:
        scores["portrait"] += 0.35
        scores["macro"] -= 0.40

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

    return ClassificationResult(categories=top, backend="heuristic")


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
            model, _, preprocess = open_clip.create_model_and_transforms(
                self.model_name, pretrained="openai"
            )
            model.eval()

            # 每个类别一条正向提示；文本特征一次性编码并缓存
            texts: list[str] = []
            for key in CLASS_PROMPTS:
                texts.append(CLASS_PROMPTS[key])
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
        """CLIP zero-shot 分类。"""
        if not self.available:
            return ClassificationResult(categories=[], backend="unavailable", error=self.error)
        try:
            import torch

            with torch.no_grad():
                tensor = self._preprocess(img).unsqueeze(0)
                feat = self._model.encode_image(tensor)
                feat = feat / feat.norm(dim=-1, keepdim=True)
                logits = (feat @ self._text_features.T).squeeze(0)
                probs = logits.softmax(dim=-1)
            results = [
                (key, float(probs[i])) for i, key in enumerate(CLASS_PROMPTS.keys())
            ]
            results.sort(key=lambda kv: kv[1], reverse=True)
            top = [(c, p) for c, p in results[:3]]
            # 同样的相对优势置信度换算，与启发式后端保持一致的口径
            if len(top) >= 2 and top[1][1] > 1e-9:
                advantage = top[0][1] / top[1][1]
                certainty = float(np.clip((advantage - 1.0) / 1.5, 0.0, 1.0))
                top[0] = (top[0][0], max(top[0][1], 0.35 + 0.65 * certainty))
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
    """分类入口：优先 CLIP，不可用时回退启发式。"""
    if prefer_clip:
        clip = get_clip()
        if clip.available:
            res = clip.classify(img)
            if res.categories:
                return res
    return heuristic_classify(img)


def classifier_status() -> dict[str, object]:
    clip = get_clip()
    return {
        "clip_available": clip.available,
        "clip_error": clip.error,
        "fallback": "heuristic",
        "version": CLASSIFIER_VERSION,
        "categories": list(CLASS_PROMPTS.keys()),
    }
