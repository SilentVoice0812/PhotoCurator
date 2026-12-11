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
from PIL import Image, ImageOps

#: 在 torch 被导入**之前**限制 BLAS/OpenMP 线程数。
#: torch 一旦导入就会按环境变量决定线程池大小，此时再设就晚了。
#: 不限制的话，CLIP 推理会占满所有核心（实测进程 53 线程 / 1.1GB 内存），
#: 用户端直接卡死。
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, str(max(1, min(4, (os.cpu_count() or 2) // 2))))

from .templates import (
    CLASS_FALLBACK_PROMPT,
    CLASS_NEGATIVE_PROMPTS,
    CLASS_PROMPTS,
    COS_BINARY_PROMPTS,
    NO_PERSON_PROMPTS,
    PERSON_PROMPTS,
    PORTRAIT_BINARY_PROMPTS,
)
from . import person as _person

log = logging.getLogger(__name__)

#: 分类缓存键：版本变了就整体重算（人工改判存在 overrides 表，优先级更高，不受影响）。
#: v13 = 桌面安装包接入 CLIP ONNX 后端。判定逻辑与 v12 完全一致，但桌面版此前
#: 只有纯启发式（cos 召回 86.4% / 日常误判 15.9%），升到 v13 后重算才能吃到
#: CLIP 融合的收益（92.4% / 12.1%）。源码环境结果不变，重算只是多花一次扫描。
CLASSIFIER_VERSION = "CLIP-v13"

#: 分类器判定置信度低于此值时，标记为「待确认」，不强行归类
LOW_CONFIDENCE = 0.35

#: OpenCV Zoo 的 YuNet 人脸检测模型（Apache-2.0，228 KB，随包分发）。
#: 来源：https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
#: 用途：花瓣/肤色同色时，避免把花卉误判成人像；仅做「有没有人脸」的硬门控。
YUNET_MODEL = "face_detection_yunet_2023mar.onnx"
_FACE_LOCAL = threading.local()


def _limit_torch_threads(max_threads: int = 4) -> None:
    """限制 torch 线程数，避免推理占满所有 CPU 核心。

    torch 默认按物理核心数开线程（实测加载 CLIP 后进程有 53 个线程），
    在多核机器上会把 CPU 吃满，用户端表现为「整机卡死、鼠标都动不了」。
    这里的推理都是单张串行的，2~4 线程足够，剩余核心留给系统。
    """
    try:
        import torch

        n = max(1, min(max_threads, (os.cpu_count() or 2) // 2))
        torch.set_num_threads(n)
        # interop 线程池只在进程启动时可设一次，重复设置会抛异常，忽略即可
        try:
            torch.set_num_interop_threads(min(2, n))
        except Exception:
            pass
    except Exception:
        pass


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


#: 高置信阈值（默认）与低置信兜底阈值。
#: 实测 DSC_1694/1696/1712 三张 Cos 人像在 0.7 下 YuNet 漏检（妆造/发饰遮挡），
#: 0.6 即可稳定检出；0.7 首轮未命中时才用低阈值补检，避免误报花瓣/海报。
FACE_SCORE_THRESHOLD = 0.7
FACE_FALLBACK_THRESHOLD = 0.6

#: 人物掩码占比达到该值才认定「画面里有人」。
#: 阈值由真实图库标定：纯风景/花草的分割占比中位数 0.000（p90 仍 < 0.01），
#: 而背身 cos、远景合影普遍在 0.15 以上；0.06 留足余量又不会把路人算进来。
PERSON_MIN_RATIO = 0.06

#: 「主体人物」占比阈值：达到该值才认为人是画面主体（而非路人/误分割）。
#: 标定依据（真实图库 1227 张）：无脸样本里漫展背身 cos 的 person_ratio
#: 中位 0.308、p10 0.159；日常摄影的误分割样本中位仅 0.116、p90 0.193。
#: 取 0.15 可把两者基本分开，且与 head_vivid 组合后纯度 100%。
PERSON_SUBJECT_RATIO = 0.15

#: 背身/蒙面 cos 的「无脸人物」判据阈值。
#: head_vivid_ratio 只在人物外接框顶部 22% 内统计高饱和非自然色，
#: 因此**不需要人脸框**也能看到彩色假发——这是旧判据最大的盲区。
#: 标定：漫展无脸样本 head_vivid 中位 0.635（p10 0.093），
#: 日常无脸样本中位 0.060；0.25 之上日常样本最高仅 0.21，零误伤。
HEAD_VIVID_COS = 0.25

#: CLIP 独立二分（cos vs 普通人像）判定为 cos 的概率阈值。
#: 标定（真实图库 1227 张，可复现：``tools/calibrate_cos_threshold.py``）：
#: clip_cos 单特征 AUC 0.897。配合「有人脸 + contrast<=0.55」双门控后，
#: 0.80 的**端到端**表现为：漫展 cos 召回 92.6%、日常误判 cos 11.0%，
#: 其中扶回 67 张漫展 cos、误扶 1 张日常。
#: 放宽到 0.60 只多扶 4 张（召回 93.0%）却多带 1 张日常误判，收益不足 0.5%，
#: 且会贴近日常样本的 p90（0.866），故保留 0.80。
CLIP_COS_BINARY_THRESHOLD = 0.80


def _face_detector(score_threshold: float = FACE_SCORE_THRESHOLD):
    """每线程、每阈值一个检测器（OpenCV DNN 对象非线程安全），缺模型时优雅降级。"""
    cache = getattr(_FACE_LOCAL, "detectors", None)
    if cache is None:
        cache = {}
        _FACE_LOCAL.detectors = cache
    det = cache.get(score_threshold)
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
            str(path), "", (320, 320), score_threshold=score_threshold,
            nms_threshold=0.3, top_k=100,
        )
        cache[score_threshold] = det
        return det
    except Exception as exc:
        log.warning("YuNet 人脸检测不可用：%s", exc)
        return None


def _exif_orientation(image: Image.Image | "np.ndarray") -> int:
    """读取 EXIF 方向标签（1~8），缺失或非图像返回 1。"""
    try:
        if isinstance(image, Image.Image):
            return int(image.getexif().get(274, 1) or 1)
        filename = getattr(image, "filename", None)
        if filename:
            with Image.open(filename) as probe:
                return int(probe.getexif().get(274, 1) or 1)
    except Exception:
        pass
    return 1


def _oriented_rgb(image: Image.Image | "np.ndarray") -> Image.Image:
    """返回人眼看到的正立 RGB 图（应用 EXIF 方向），不修改传入对象。"""
    if isinstance(image, Image.Image):
        return ImageOps.exif_transpose(image).convert("RGB")
    return Image.fromarray(np.asarray(image)).convert("RGB")


def _to_bgr(image: Image.Image | "np.ndarray") -> "np.ndarray":
    """PIL/ndarray → **正立** OpenCV BGR。

    Nikon 照片普遍带 EXIF 方向标签：COMIC-20261128 的 623 张里 555 张为
    orientation=8，车展 1067 张里 838 张为 6/8；而 cv2.imdecode 与
    PIL.Image.open 都不会自动转置。若不校正，人脸框虽然能检出，但「人脸框
    上方」采样到的是横躺画面侧边的肩膀/背景，假发色与妆容特征全部失效——
    这是此前 Cos 判据在真实数据上大面积失灵的根因。

    有文件路径时仍优先走 cv2.imdecode（保持与 YuNet 训练前处理一致的解码
    差异）。注意：当前 OpenCV 的 imdecode **已自动应用 EXIF 方向**，实测
    orientation=6/8 的输出与 PIL.ImageOps.exif_transpose 像素级完全一致；
    只有旧版未自动转正时才按尺寸差异兜底补旋转，切勿无条件再转一次。
    """
    import cv2

    filename = getattr(image, "filename", None)
    bgr = None
    if filename:
        try:
            bgr = cv2.imdecode(np.fromfile(str(filename), dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            bgr = None
    if bgr is None:
        rgb = np.asarray(_oriented_rgb(image))
        if rgb.ndim == 2:
            return cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_GRAY2BGR)
        if rgb.shape[2] == 4:
            return cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGBA2BGR)
        return cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2BGR)

    ori = _exif_orientation(image) if isinstance(image, Image.Image) else 1
    size = getattr(image, "size", None)
    if size:
        expected = (size[1], size[0]) if ori in (6, 8) else tuple(size)
        if (bgr.shape[1], bgr.shape[0]) != expected:
            rot = {
                3: getattr(cv2, "ROTATE_180", None),
                6: getattr(cv2, "ROTATE_90_CLOCKWISE", None),
                8: getattr(cv2, "ROTATE_90_COUNTERCLOCKWISE", None),
            }.get(ori)
            if rot is not None:
                return cv2.rotate(bgr, rot)
            if ori in (2, 4, 5, 7):
                return cv2.cvtColor(np.asarray(_oriented_rgb(image)), cv2.COLOR_RGB2BGR)
    return bgr


def _detect_face_boxes(bgr: "np.ndarray", score_threshold: float) -> list[tuple[float, float, float, float]]:
    """返回归一化人脸框 ``(x, y, w, h)``（左上角 + 宽高，均为 0~1 比例）。"""
    import cv2

    det = _face_detector(score_threshold)
    if det is None:
        return []
    try:
        h, w = bgr.shape[:2]
        scale = min(1.0, 640.0 / max(h, w))
        if scale < 1.0:
            bgr = cv2.resize(bgr, (max(1, int(w * scale)), max(1, int(h * scale))),
                             interpolation=cv2.INTER_LINEAR)
        det.setInputSize((bgr.shape[1], bgr.shape[0]))
        _, faces = det.detect(bgr)
        if faces is None:
            return []
        hh, ww = bgr.shape[:2]
        return [(float(v[0]) / ww, float(v[1]) / hh,
                 float(v[2]) / ww, float(v[3]) / hh) for v in faces]
    except Exception:
        return []


def face_boxes(image: Image.Image | "np.ndarray") -> list[tuple[float, float, float, float]]:
    """两轮 YuNet 检测，返回归一化人脸框。

    YuNet 对插值方式敏感：PIL.LANCZOS 与 cv2.INTER_LINEAR 的 1px 差异就可能
    让人脸漏检，所以统一用 cv2 的缩放路径。

    两轮检测：先用 0.7 高置信阈值，未命中再用 0.6 兜底。Cos/浓妆/发饰遮挡
    的人脸在 0.7 下会漏检（实测 test3/COMIC-20261128 三张人像被判花草），
    而花瓣/海报在两轮下都不会被误检出人脸。
    """
    boxes, bgr = _face_boxes_with_bgr(image)
    _LAST_BGR.bgr = bgr
    return boxes


#: 最近一次 :func:`face_boxes` 调用解码出的 BGR 图。
#: 让 :func:`extract_features` 在调用**公开入口** ``face_boxes``（可被测试/上层替换）
#: 的同时，仍能复用同一次大图解码的结果去跑人体分割，不必再解一遍。
_LAST_BGR = threading.local()


def _face_boxes_with_bgr(
    image: Image.Image | "np.ndarray",
) -> tuple[list[tuple[float, float, float, float]], "np.ndarray | None"]:
    """返回 ``(归一化人脸框, 正立 BGR 图)``。

    单独暴露 BGR 是为了让 :func:`extract_features` 复用**同一次解码**的结果
    去跑人体分割——大图解码一次要几十毫秒，再解一遍纯属浪费。
    """
    try:
        bgr = _to_bgr(image)
        boxes = _detect_face_boxes(bgr, FACE_SCORE_THRESHOLD)
        if not boxes:
            boxes = _detect_face_boxes(bgr, FACE_FALLBACK_THRESHOLD)
        return boxes, bgr
    except Exception:
        return [], None


def _face_boxes_cached(
    image: Image.Image | "np.ndarray",
) -> tuple[list[tuple[float, float, float, float]], "np.ndarray | None"]:
    """走公开入口 :func:`face_boxes` 取人脸框，并尽量复用它解码出的 BGR 图。

    必须经由 ``face_boxes`` 而不是内部实现：测试与上层会替换该入口来模拟
    「已检出人脸」，绕过去会让替换失效（曾导致 3 个回归测试失败）。
    """
    _LAST_BGR.bgr = None
    boxes = face_boxes(image)
    bgr = getattr(_LAST_BGR, "bgr", None)
    if bgr is None:
        try:
            bgr = _to_bgr(image)
        except Exception:
            bgr = None
    return list(boxes), bgr


def count_faces(image: Image.Image | "np.ndarray") -> int:
    """统计人脸数（``face_boxes`` 的计数包装）。"""
    return len(face_boxes(image))


@dataclass(slots=True)
class ClassificationResult:
    """分类结果。"""

    categories: list[tuple[str, float]] = field(default_factory=list)
    backend: str = "heuristic"
    error: str | None = None
    #: YuNet 检出的人脸数：0 表示「没有真实人脸」，用于压掉花瓣/肤色同色误判
    face_count: int = 0
    face_support: bool = False
    #: 启发式累加的 Cos 证据分；0 表示「没有任何 Cos 特征」，用于阻止
    #: CLIP 把晚礼服写真误判成 Cos（CLIP 对 costume 的语义过于宽泛）
    cos_evidence: int = 0
    #: 图像对比度（启发式特征缓存）：v11 CLIP 满置信放行时用于反差门控
    contrast: float = 0.0
    #: 人体分割占比（PP-HumanSeg）：背身/蒙面/远景 cos 的「有人」硬证据
    person_ratio: float = 0.0
    person_support: bool = False
    #: CLIP 独立二分的结果（0~1），与 9 分类的 softmax 互不干扰：
    #: 「画面里有人」的概率、「是 cos 而不是普通人像」的概率
    clip_person: float = 0.0
    clip_cos: float = 0.0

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
            "person_ratio": round(self.person_ratio, 4),
            "clip_person": round(self.clip_person, 4),
            "clip_cos": round(self.clip_cos, 4),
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
    #: 最大人脸框高度占整图高度的比例：小→全身/场景，大→特写
    face_scale: float = 0.0
    #: 发区（人脸框上方）颜色鲜艳度：假发/染色发会明显高于自然黑发
    hair_colorfulness: float = 0.0
    hair_brightness: float = 0.0
    #: 人脸周围「非自然发色」像素占比（青/蓝/紫/粉/亮金），Cos 假发的强证据
    vivid_hair_ratio: float = 0.0
    #: v10: 紧贴额头的新月形发区高亮像素占比，抓银白/浅金假发。
    #  vivid_hair_ratio 的发带取到 by-0.8*bh 会混入深色背景，把亮发 val 稀释；
    #  这里只取 by-0.35*bh~by、且左右各扩 15% 的紧贴带。
    hair_bright_ratio: float = 0.0
    #: v10: 头部区域「中等以上饱和非自然色」占比，抓粉/浅紫/香槟金等
    #  落在 vivid(高饱和) 与银白(低饱和) 之间空档的假发。放宽 sat>45、补齐色相空档。
    hair_nonnatural_ratio: float = 0.0
    #: 头顶区域（发饰/头饰）的额外结构量：发饰会在自然发区上方引入边缘与亮斑
    accessory_score: float = 0.0
    #: 面部区域高饱和像素占比：浓妆（眼影/口红/腮红）显著高于素颜
    makeup_intensity: float = 0.0

    # ---- 人物掩码（PP-HumanSeg）派生特征 ----
    #: 人物像素占整图比例。背身/蒙面/远景 cos 检不到人脸时，这是唯一的「有人」证据。
    person_ratio: float = 0.0
    #: 人物占比是否达到可信阈值（见 :data:`PERSON_MIN_RATIO`）
    person_support: bool = False
    #: 最大人物连通块的归一化高度：接近 1 说明是全身/半身，接近 0 说明人在远处
    person_height: float = 0.0
    #: 人物区域内「高饱和非自然色」占比：戏服/道具的强证据。
    #: 与 petal_ratio 的区别是**只在人物掩码内统计**，不会被背景干扰。
    costume_vivid_ratio: float = 0.0
    #: 人物区域内显著色相的种类数：日常穿着通常 1~2 种主色，戏服常 3 种以上
    costume_hue_bins: int = 0
    #: 人物区域内的边缘密度：蕾丝/盔甲/道具等繁复细节会明显抬高该值
    costume_edge_density: float = 0.0
    #: 头部区域（人物外接框顶部）的高饱和非自然色占比。
    #: **不需要人脸框**，因此能抓到背身 cos 的彩色假发——这是旧判据最大的盲区。
    head_vivid_ratio: float = 0.0
    #: 头部区域的高亮像素占比：抓银白/浅金假发（背身时同样有效）
    head_bright_ratio: float = 0.0


def extract_features(img: Image.Image) -> VisualFeatures:
    """提取启发式分类所需的视觉特征。"""
    import cv2

    # 必须先按 EXIF 转正，再做颜色统计；否则发区/妆容采样全部错位。
    # 与 face_boxes（内部走 _to_bgr）保持同一坐标系。
    work = _oriented_rgb(img)
    work.thumbnail((640, 640), Image.Resampling.LANCZOS)
    arr = np.asarray(work, dtype=np.float32)
    gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    # 花瓣色占比（粉/红/橙黄高饱和像素）提前计算：肤色连通块兜底需要它
    # 来排除「单朵粉花被当成一张脸」的误判。
    petal_mask = (((hue >= 150) | (hue <= 25)) & (sat > 50) & (val > 100))
    petal_ratio = float(np.count_nonzero(petal_mask) / petal_mask.size)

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

    # 真实人脸（YuNet，OpenCV Zoo）：一次检测同时拿到数量 + 归一化框。
    # 框信息用于区分「人像特写」与「Cos 全身展示」，并估计发区颜色。
    # 顺带把同一次解码得到的正立 BGR 图带出来，给人体分割复用（省一次大图解码）。
    boxes, full_bgr = _face_boxes_cached(img)
    face_count = len(boxes)
    face_support = face_count > 0
    face_scale = 0.0
    hair_colorfulness = 0.0
    hair_brightness = 0.0
    vivid_hair_ratio = 0.0
    hair_bright_ratio = 0.0
    hair_nonnatural_ratio = 0.0
    accessory_score = 0.0
    makeup_intensity = 0.0
    if boxes:
        bx, by, bw, bh = max(boxes, key=lambda b: b[2] * b[3])
        face_scale = float(bh)
        hh, ww = hsv.shape[:2]
        # 发区取人脸框正上方、略宽的一条带；自然黑发饱和度低，
        # Cos 假发（粉/蓝/金/白）会明显更高或更亮。
        x0 = max(0, int((bx - 0.15 * bw) * ww))
        x1 = min(ww, int((bx + 1.15 * bw) * ww))
        y0 = max(0, int((by - 0.80 * bh) * hh))
        y1 = min(hh, max(0, int(by * hh) - 1))
        if x1 > x0 and y1 > y0:
            hair = hsv[y0:y1, x0:x1]
            hair_colorfulness = float(np.mean(hair[:, :, 1]) / 255.0)
            hair_brightness = float(np.mean(hair[:, :, 2]) / 255.0)
        # 假发强证据：把人脸框向外扩 25% 取「头部区域」，排除肤色像素后，
        # 统计青/蓝/紫/粉/亮金等高饱和非自然发色占比。
        gx0 = max(0, int((bx - 0.25 * bw) * ww))
        gx1 = min(ww, int((bx + 1.25 * bw) * ww))
        gy0 = max(0, int((by - 0.55 * bh) * hh))
        gy1 = min(hh, int((by + 1.05 * bh) * hh))
        if gx1 > gx0 and gy1 > gy0:
            head_hue = hue[gy0:gy1, gx0:gx1]
            head_sat = sat[gy0:gy1, gx0:gx1]
            head_val = val[gy0:gy1, gx0:gx1]
            head_skin = skin[gy0:gy1, gx0:gx1] == 0
            vivid = (
                (((head_hue >= 85) & (head_hue <= 165)) | (head_hue >= 170))
                & (head_sat > 70) & (head_val > 90)
            )
            vivid_hair_ratio = float(
                np.count_nonzero(vivid & head_skin) / max(1, head_skin.size)
            )
            # v10a: 中等饱和非自然发色占比。原 vivid 要求 sat>70 且色相 >=170
            # 漏掉粉发（hue 常在 165~179、sat 0.35~0.5，被判为「不够 vivid」）。
            # 这里放宽到 sat>45、val>80，色相覆盖粉(160~179)/红粉(0~12)/
            # 蓝青紫(85~165)/亮金(20~40 高 val)，并排除肤色。
            # 注意：粉发/浅金发在 YCrCb 里会落进肤色椭圆（实测粉发 hue≈3 的
            # 亮像素 82% 被判肤色），所以这里**不能再用 head_skin 排除**，
            # 否则假发被当皮肤剔掉。改用色相+饱和+亮度约束区分背景：
            # 高饱和的粉/蓝/紫/金才计入，浅灰背景 sat 低自然被过滤。
            soft_vivid = (
                (((head_hue >= 160) | (head_hue <= 12)
                  | ((head_hue >= 85) & (head_hue <= 165))
                  | ((head_hue >= 20) & (head_hue <= 40) & (head_val > 150))))
                & (head_sat > 50) & (head_val > 90)
            )
            hair_nonnatural_ratio = float(
                np.count_nonzero(soft_vivid) / max(1, soft_vivid.size)
            )

        # v10b: 紧贴额头的发区高亮占比。比 hair_brightness 更抗背景干扰——
        # 只取 by-0.35*bh~by 的窄带，银白/浅金假发 val 普遍 >170。
        # 同样不用肤色掩码排除（亮假发会被误剔除），靠「紧贴额头 + 高亮」
        # 约束：自然黑发 val<170 不会触发，浅色背景因不在发带内影响有限。
        ny0 = max(0, int((by - 0.35 * bh) * hh))
        ny1 = min(hh, max(0, int(by * hh) - 1))
        nx0 = max(0, int((bx - 0.15 * bw) * ww))
        nx1 = min(ww, int((bx + 1.15 * bw) * ww))
        if nx1 > nx0 and ny1 > ny0:
            near_band = hsv[ny0:ny1, nx0:nx1]
            hair_bright_ratio = float(
                np.count_nonzero(near_band[:, :, 2] > 170) / near_band[:, :, 2].size
            )

        # 妆容强度：人脸框内高饱和像素占比。浓妆（眼影/口红/腮红）明显高于素颜。
        fx0 = max(0, int(bx * ww)); fx1 = min(ww, int((bx + bw) * ww))
        fy0 = max(0, int(by * hh)); fy1 = min(hh, int((by + bh) * hh))
        if fx1 > fx0 and fy1 > fy0:
            face_sat = sat[fy0:fy1, fx0:fx1]
            face_val = val[fy0:fy1, fx0:fx1]
            makeup_intensity = float(
                np.count_nonzero((face_sat > 80) & (face_val > 90)) / face_sat.size
            )

        # 头饰/发饰：人脸框正上方一条带（自然发区之外）的非肤色结构像素占比。
        # 发簪/发夹/帽子会明显抬高该值。
        ax0 = max(0, int((bx - 0.12 * bw) * ww))
        ax1 = min(ww, int((bx + 1.12 * bw) * ww))
        ay0 = max(0, int((by - 1.10 * bh) * hh))
        ay1 = min(hh, max(0, int((by - 0.15 * bh) * hh)))
        if ax1 > ax0 and ay1 > ay0:
            acc_gray = gray[ay0:ay1, ax0:ax1]
            acc_edges = cv2.Canny(acc_gray, 60, 160)
            acc_skin = skin[ay0:ay1, ax0:ax1] == 0
            accessory_score = float(
                np.count_nonzero((acc_edges > 0) & acc_skin) / max(1, acc_skin.size)
            )

    # ---- 人物掩码（PP-HumanSeg）----
    # 背身 / 蒙面 / 远景 cos 检不到人脸，但人体分割照样能把人抠出来。
    # 这里除了「有没有人」，还把**服装区域**从背景里分离出来单独统计颜色与纹理，
    # 避免旧判据用全图 petal_ratio / edge_density 时被背景带偏。
    person_ratio = 0.0
    person_support = False
    person_height = 0.0
    costume_vivid_ratio = 0.0
    costume_hue_bins = 0
    costume_edge_density = 0.0
    head_vivid_ratio = 0.0
    head_bright_ratio = 0.0
    if full_bgr is not None:
        pmask = _person.person_mask(full_bgr)
        if pmask is not None:
            person_ratio = _person.person_ratio(pmask)
            person_support = person_ratio >= PERSON_MIN_RATIO
            if person_support:
                hh, ww = hsv.shape[:2]
                # 掩码是 192×192，插值回特征图尺寸后与 hsv/gray 同坐标系
                m = cv2.resize(pmask, (ww, hh), interpolation=cv2.INTER_NEAREST).astype(bool)
                n_person = int(np.count_nonzero(m))
                if n_person > 0:
                    p_hue, p_sat, p_val = hue[m], sat[m], val[m]
                    # 戏服强证据：人物身上的高饱和非自然色（蓝/青/紫/粉/红/亮金）。
                    # 注意**不排除肤色**——假发与戏服常落进 YCrCb 肤色椭圆，
                    # 排除会把最关键的证据一起剔掉（与 hair_nonnatural_ratio 同理）。
                    vivid_body = (
                        (((p_hue >= 85) & (p_hue <= 165)) | (p_hue >= 170) | (p_hue <= 12)
                         | ((p_hue >= 20) & (p_hue <= 40) & (p_val > 150)))
                        & (p_sat > 60) & (p_val > 80)
                    )
                    costume_vivid_ratio = float(np.count_nonzero(vivid_body) / n_person)
                    # 色相多样性：只看有彩度的像素，按 15° 分 12 桶，
                    # 占比超过 6% 才算一种主色（过滤噪点与渐变）。
                    colorful = p_sat > 40
                    if np.count_nonzero(colorful) > 0.05 * n_person:
                        hist = np.bincount((p_hue[colorful] // 15).astype(np.int64),
                                           minlength=12)
                        costume_hue_bins = int(np.count_nonzero(hist / hist.sum() > 0.06))
                    # 服装纹理：只在人物掩码内算边缘密度（蕾丝/盔甲/道具会很高）
                    costume_edge_density = float(
                        np.count_nonzero((edges > 0) & m) / n_person
                    )
                # 头部区域：最大人物连通块外接框的顶部 22%。
                # 不依赖人脸框，因此背身 cos 的彩色/银白假发也能被看到。
                bbox = _person.person_bbox(pmask)
                if bbox is not None:
                    px, py, pw, ph = bbox
                    person_height = float(ph)
                    hx0 = max(0, int(px * ww))
                    hx1 = min(ww, int((px + pw) * ww))
                    hy0 = max(0, int(py * hh))
                    hy1 = min(hh, int((py + 0.22 * ph) * hh))
                    if hx1 > hx0 and hy1 > hy0:
                        head_m = m[hy0:hy1, hx0:hx1]
                        if np.count_nonzero(head_m) > 0:
                            h_hue = hue[hy0:hy1, hx0:hx1][head_m]
                            h_sat = sat[hy0:hy1, hx0:hx1][head_m]
                            h_val = val[hy0:hy1, hx0:hx1][head_m]
                            head_vivid = (
                                (((h_hue >= 85) & (h_hue <= 165)) | (h_hue >= 170)
                                 | (h_hue <= 12))
                                & (h_sat > 60) & (h_val > 80)
                            )
                            head_vivid_ratio = float(
                                np.count_nonzero(head_vivid) / h_hue.size
                            )
                            head_bright_ratio = float(
                                np.count_nonzero(h_val > 170) / h_hue.size
                            )

    if not face_support and skin_ratio > 0.05:
        # 低清/合成人像 YuNet 可能检不出，但肤色会形成一个居中的大椭圆连通块。
        # 硬约束：大片绿色背景 + 花瓣色块时，该椭圆几乎一定是单朵粉花而非人脸
        # （真实案例 DSC_9884：skin=0.119、petal=0.054、green=0.818 被判成人像）。
        flower_like = green_ratio > 0.45 and petal_ratio > 0.03
        if not flower_like:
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
        face_scale=face_scale,
        hair_colorfulness=hair_colorfulness,
        hair_brightness=hair_brightness,
        vivid_hair_ratio=vivid_hair_ratio,
        hair_bright_ratio=hair_bright_ratio,
        hair_nonnatural_ratio=hair_nonnatural_ratio,
        accessory_score=accessory_score,
        makeup_intensity=makeup_intensity,
        person_ratio=person_ratio,
        person_support=person_support,
        person_height=person_height,
        costume_vivid_ratio=costume_vivid_ratio,
        costume_hue_bins=costume_hue_bins,
        costume_edge_density=costume_edge_density,
        head_vivid_ratio=head_vivid_ratio,
        head_bright_ratio=head_bright_ratio,
    )


def heuristic_classify(
    img: Image.Image | None = None,
    features: VisualFeatures | None = None,
) -> ClassificationResult:
    """基于可解释特征的启发式分类。

    ``features`` 可传入已提取的特征（评测/重判时避免重复跑模型）；
    不传则现场从 ``img`` 提取。
    """
    f = features if features is not None else extract_features(img)  # type: ignore[arg-type]
    scores: dict[str, float] = {}

    # 肤色证据必须有人脸支撑：橙红花瓣、晚霞、车身反光都会落入 YCrCb 肤色区间。
    skin = f.skin_ratio if f.face_support else min(f.skin_ratio, 0.015)
    # 人像 / cos：肤色占比是主信号
    scores["portrait"] = 0.25 + skin * 3.2 + f.face_like * 0.35
    scores["cos"] = 0.12 + skin * 2.0 + f.saturation * 0.5 + f.contrast * 0.3
    # 花草：花瓣色 + 绿色背景 + 无人脸
    scores["flower"] = (
        0.02 + f.petal_ratio * 1.8 + f.green_ratio * 0.35
        + (0.25 if f.face_count == 0 and not f.face_support else 0.0)
    )
    # 风景：天空 + 绿色 + 高饱和 + 中低细节密度
    # 注意：树林/湖泊这类「满屏绿植」画面的边缘密度也很高（树叶），但不能
    # 因此判成微距或建筑，所以这里对高绿色额外加权。
    green_scene = f.green_ratio > 0.35
    # 有人脸时不做「满屏绿植」加成——否则泼水/树下人像会因背景绿被判成风景。
    # 人物掩码达标（背身 cos）时同样排除，否则背身 cos 的绿背景会把它拉成风景。
    # 花瓣色块明确时（花草特写）不叠加绿植加成，否则花草会被判成风景
    green_landscape = (green_scene and f.face_count == 0 and not f.face_support
                       and f.person_ratio < PERSON_SUBJECT_RATIO
                       and f.petal_ratio <= 0.04)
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

    # 妆造/柔光人像的 YCrCb 肤色占比常只有 0.08~0.10，阈值 0.10 会漏掉
    # 这类人像，继而被绿背景/花瓣色带偏成风景或花草。
    skin_high = skin > 0.08
    saturated = f.saturation > 0.42
    contrasty = f.contrast > 0.38
    # 边缘密度是区分「特写主体」与「场景」的关键：
    # 人脸特写/微距的主体内部平滑、背景干净 → 边缘密度低；
    # 建筑/街拍/风景 → 边缘密度高。
    smooth_subject = f.edge_density < 0.035

    # 1) 人像 / cos：有人脸（YuNet 硬检出优先，肤色阈值只是兜底）。
    #    关键：一旦检出人脸，风景/花草的加成必须被彻底压掉 —— 户外 cos 人像
    #    的绿背景 + 亮天空会把 landscape 推到 2.0 以上，旧的 -0.55 根本压不住。
    has_face = skin_high or f.face_count > 0 or f.face_support
    if has_face:
        scores["portrait"] += 1.60 if skin_high else 1.20
        scores["cos"] += 0.35
        scores["general"] -= 0.35
        scores["landscape"] -= 2.00
        scores["flower"] -= 0.80
        scores["architecture"] -= 1.00
        scores["night"] -= 0.80
        scores["street"] -= 0.80

    # 2a) 人物掩码证据（PP-HumanSeg）：**检不到人脸也能确认画面里有人**。
    #     背身 cos、蒙面/头盔、全身远景这三类照片 YuNet 必然漏检，旧判据因此
    #     认为「画面里没有人」，风景/花草/夜景的加成全部生效——实测漫展目录里
    #     有 15 张背身 cos 被判成风景。
    #     阈值取 PERSON_SUBJECT_RATIO（0.15）：日常摄影的误分割占比中位仅 0.116，
    #     而背身 cos 中位 0.308，用它当「主体人物」硬证据不会误伤风景照。
    has_person = f.person_ratio >= PERSON_SUBJECT_RATIO
    if has_person and not has_face:
        scores["portrait"] += 0.90
        scores["cos"] += 0.30
        scores["general"] -= 0.30
        scores["landscape"] -= 1.60
        scores["flower"] -= 0.80
        scores["architecture"] -= 0.80
        scores["night"] -= 0.60
        scores["street"] -= 0.60
    # 2b) 背身 cos 的彩色假发：头部区域（人物外接框顶部 22%）的高饱和非自然色。
    #     该特征不依赖人脸框，因此是背身/蒙面 cos 唯一可靠的戏服证据。
    #     标定：漫展无脸样本中位 0.635，日常无脸样本最高仅 0.21 → 0.25 零误伤。
    #     前提与标定口径一致：**既没有 YuNet 人脸，也没有肤色连通块兜底证据**
    #     （face_support）。否则素色背景的普通人像会被这条规则抢走——
    #     合成人像回归测试正是这样失败的。
    if (f.face_count == 0 and not f.face_support
            and has_person and f.head_vivid_ratio >= HEAD_VIVID_COS):
        scores["cos"] += 1.70
        scores["portrait"] -= 1.10
        scores["general"] -= 0.30

    # 2) Cos 判据（v9）：在 623 张漫展 Cos + 1067 张车展人像上标定。
    #    早期只在 17 张小样本上调阈值，真实数据上 Cos 召回 74%、人像误判 47%，
    #    根因是 EXIF 未转正（已单独修复）+ 两点判据缺陷：
    #      a) 假发只认高饱和蓝/紫/粉，漏掉**银白/浅灰假发**（发区极亮但饱和度低）；
    #      b) 妆容/发色在车展展厅灯光下会伪造出高饱和，必须加场景一致性门控。
    #    数据分布（AUC）：contrast 0.954、dark_ratio 0.936、vivid_hair 0.710。
    #    漫展 Cos 多为明亮均匀布光（暗部中位 0.016），车展人像暗部中位 0.237。
    cos_evidence = 0
    # ① 非自然发色（蓝/紫/粉/金假发）
    if f.vivid_hair_ratio >= 0.08:
        cos_evidence += 3
    elif f.vivid_hair_ratio >= 0.03:
        cos_evidence += 2
    # ①b 银白/浅灰假发：发区极亮、饱和度低，旧判据完全漏掉
    if f.hair_brightness >= 0.78 and f.hair_colorfulness <= 0.30 and f.face_count > 0:
        cos_evidence += 3
    elif f.hair_brightness >= 0.70 and f.hair_colorfulness <= 0.18:
        cos_evidence += 2
    # ①c v10：紧贴额头的亮发带（银白/浅金/粉发），抗背景稀释。
    #  hair_brightness 取到 by-0.8*bh 会把深色货架算进来（实测银白发 val 被拉到 0.292）；
    #  窄带 hair_bright_ratio 只看额前一小条，浅色假发普遍 >0.55。
    #  阈值由 440 张样本离线标定：cos p90=0.60~0.83、人像 p90=0.38，区分度好。
    if f.hair_bright_ratio >= 0.55 and f.face_count > 0:
        cos_evidence += 3
    elif f.hair_bright_ratio >= 0.45 and f.face_count > 0:
        cos_evidence += 2
    elif (f.hair_bright_ratio >= 0.35 and f.hair_nonnatural_ratio >= 0.25
          and f.face_count > 0):
        # 中亮 + 中高非自然色的组合兜底：救回刘海遮挡的银白/浅色假发
        # （bright 0.35~0.45）。单独用 nonnat 会伤车展人像（分布重叠），
        # 但「亮 + 非自然色同时成立」在车展几乎不出现——离线验证误判仅 8.8%。
        cos_evidence += 2
    # 注：曾试验 hair_nonnatural_ratio 单独加分补粉发空档，但离线标定发现
    #    它在漫展 Cos(中位0.39) 与车展人像(中位0.37) 上分布几乎相同——
    #    车展展厅灯光同样伪造高饱和，导致人像误判 8%→29%。故仅作组合兜底。
    # ①e v11：极高非自然色 + 中低反差。漫展暗光 Cos（黑发+戏服+彩色道具）
    #    常见 nonnat 0.7+ 但亮发为 0；单独用会误伤红棕染发的时尚模特
    #    （实测 6878：nonnat 0.73、contrast 0.60），故加 contrast<=0.55 门控。
    #    离线验证：mixed_cos 61.5%→68.8%，车展/人像/老漫展零回退。
    if (f.hair_nonnatural_ratio >= 0.60 and f.contrast <= 0.55
            and f.face_count > 0):
        cos_evidence += 2
    # ①f v11：头饰 + 戏服细节。漫展 Cos 常有发饰/光环/发卡（accessory p90
    #    0.13 vs 人像 0.07）且戏服纹理密（edge p90 0.12 vs 0.08）。
    if (f.accessory_score >= 0.08 and f.edge_density >= 0.09
            and f.face_count > 0):
        cos_evidence += 1
    # ② 妆容：仅在低反差布光下采信；高反差展厅灯光会伪造「浓妆」
    if f.contrast <= 0.50:
        if f.makeup_intensity >= 0.30:
            cos_evidence += 3
        elif f.makeup_intensity >= 0.12:
            cos_evidence += 1
    elif f.makeup_intensity >= 0.45 and f.dark_ratio <= 0.08:
        cos_evidence += 1
    # ③ 服装：鲜艳色块 + 服饰细节
    if f.petal_ratio >= 0.18 and f.edge_density > 0.05:
        cos_evidence += 1
    if f.petal_ratio >= 0.50 and f.contrast <= 0.50:
        cos_evidence += 2
    if f.hair_colorfulness >= 0.45 and f.hair_brightness >= 0.55:
        cos_evidence += 1
    if f.accessory_score >= 0.07 and f.petal_ratio >= 0.35:
        cos_evidence += 2
    # ④ 场景证据：明亮均匀布光（漫展棚拍）本身是强线索，但**不能单独成立**——
    #    纯色背景的普通写真同样低对比，必须同时有一点妆造证据才加成。
    if (f.contrast <= 0.50 and f.dark_ratio <= 0.12
            and (f.vivid_hair_ratio >= 0.01 or f.makeup_intensity >= 0.12
                 or f.hair_brightness >= 0.70)):
        cos_evidence += 3
    # 高反差 + 明显暗部，或暗部本身很大（车展/夜景展厅）：要求更强证据才判 Cos。
    # 实测车展误判样本 dark_ratio 中位 0.376，正确写真中位 0.257；
    # 仅加这一条门槛，人像误判 85→44 而 Cos 召回只掉 0.8 个百分点。
    cos_threshold = 5 if (
        (f.contrast > 0.52 and f.dark_ratio > 0.06) or f.dark_ratio > 0.35
    ) else 3
    # v10: 极强亮发证据时降低门槛。新漫展 COMIC-20261005 是高反差货架背景
    # （contrast 中位 0.51、dark_ratio 0.16），会顶到 5 分门槛；但额前亮发带
    # >0.65 是普通车展人像几乎不会有的强假发信号（人像 p90 仅 0.38），
    # 此时把门槛降回 3，扶回这类场景的浅色/银白假发而几乎不伤及人像。
    if (f.face_count > 0 and f.hair_bright_ratio >= 0.65):
        cos_threshold = 3
    # v11: 强 vivid 假发（蓝/紫/粉假发占头部 30%+）同样降门槛。暗光漫展的
    # 蓝发照片 vivid 常达 0.3+ 但证据只有 3 分、被 5 分门槛压制；人像 p90
    # 仅 0.08，且红棕染发模特的反例（vivid 0.33）是高反差（contrast 0.60），
    # 故同时要求 contrast<=0.55 排除。
    if (f.face_count > 0 and f.vivid_hair_ratio >= 0.30
            and f.contrast <= 0.55):
        cos_threshold = 3
    if f.face_count > 0 and cos_evidence >= cos_threshold:
        scores["cos"] += 1.80
        scores["portrait"] -= 1.30
        scores["general"] -= 0.30

    # 3) 风景：天空 + 绿色植被。
    #    必须在没有任何人物证据时才加成 —— 户外 cos 人像同样有亮天空和绿背景，
    #    旧版不加这个前提，导致 7 张人像被强行判成风景。
    if (f.sky_ratio > 0.08 and f.green_ratio > 0.10
            and f.face_count == 0 and not f.face_support and not has_person):
        scores["landscape"] += 1.05
        scores["architecture"] -= 0.45
        scores["night"] -= 0.40
        scores["portrait"] -= 0.40
        scores["street"] -= 0.30

    # 4) 建筑：规则网格（高边缘密度）+ 无肤色 + 有天空 + 无大片绿色/人脸
    if (f.edge_density > 0.03 and f.skin_ratio < 0.05 and f.sky_ratio > 0.05
            and not green_scene and f.face_count == 0 and not has_person):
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
    #    橙红玫瑰在 YCrCb 里几乎全是「肤色」，所以必须先由 YuNet 确认没有人脸；
    #    face_support（肤色连通块构成的兜底人像证据）同样要排除，否则
    #    橙红服装 + 绿背景的 cos 人像会被判成花草。
    if (f.face_count == 0 and not f.face_support
            and f.petal_ratio > 0.04 and f.green_ratio > 0.15):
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
        cos_evidence=cos_evidence, contrast=f.contrast,
        person_ratio=f.person_ratio, person_support=f.person_support,
    )


def person_crop(img: Image.Image) -> Image.Image | None:
    """按人物掩码裁出主体区域，供 CLIP 做 cos/portrait 二分复判。

    为什么需要裁剪：漫展 cos 的背景（展厅货架、观众、灯光）语义很强，
    CLIP 在整图上容易被背景带偏成 street/night；把背景裁掉只看服装与发型，
    「戏服 vs 日常穿着」的区分度会明显提高。

    返回 ``None`` 表示没有可信的人物区域（调用方应回退到整图）。
    """
    try:
        boxes, bgr = _face_boxes_cached(img)
        if bgr is None:
            return None
        pmask = _person.person_mask(bgr)
        bbox = _person.person_bbox(pmask)
        if bbox is None or _person.person_ratio(pmask) < PERSON_MIN_RATIO:
            return None
        x, y, w, h = bbox
        hh, ww = bgr.shape[:2]
        # 上下各留 6% 余量：假发/头饰与裙摆是 cos 的关键证据，不能被裁掉
        pad_y, pad_x = 0.06 * h, 0.04 * w
        x0 = max(0, int((x - pad_x) * ww))
        y0 = max(0, int((y - pad_y) * hh))
        x1 = min(ww, int((x + w + pad_x) * ww))
        y1 = min(hh, int((y + h + pad_y) * hh))
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None
        work = _oriented_rgb(img)
        sx, sy = work.width / ww, work.height / hh
        return work.crop((int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy)))
    except Exception:
        return None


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
        self._text_features_np = None
        self._person_features_np = None
        self._cos_features_np = None
        self._tokenizer = None
        self._error: str | None = None
        self._probed = False
        self._lock = threading.Lock()

    #: 后端名（写进 ClassificationResult.backend / classifier_status）
    backend = "clip"

    def _encode_prompts(self, model, tokenize, groups: list[tuple[str, ...]]):
        """把「每组若干条提示」编码成「每组一个集成向量」。

        集成做法与 OpenAI CLIP 官方笔记一致：组内每条提示各自 L2 归一化 →
        取平均 → 再次 L2 归一化。平均后再归一化是必须的，否则组间相似度尺度
        不可比（提示条数多的组模长会偏大）。
        """
        import torch

        flat: list[str] = []
        spans: list[tuple[int, int]] = []
        for group in groups:
            start = len(flat)
            flat.extend(group)
            spans.append((start, len(flat)))
        with torch.no_grad():
            feats = model.encode_text(tokenize(flat))
            feats = feats / feats.norm(dim=-1, keepdim=True)
        out = []
        for start, end in spans:
            vec = feats[start:end].mean(dim=0)
            out.append(vec / vec.norm())
        return torch.stack(out, dim=0)

    def _probe(self) -> None:
        self._probed = True
        try:
            import torch
            import open_clip
            from open_clip import tokenize

            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            # 限制 torch 线程数：默认会开满所有核心（实测加载 CLIP 后进程
            # 有 53 个线程、1.1GB 内存），机器一卡就是这里导致的。
            # 分类是单张串行的，2~4 线程足够，剩余核心留给系统。
            _limit_torch_threads()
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

            # 三组互相独立的文本库（与 ONNX 导出脚本共用同一份分组，避免漂移）
            self._class_keys, scene_groups, person_groups, cos_groups = clip_prompt_groups()

            self._text_features = self._encode_prompts(model, tokenize, scene_groups)
            self._person_features = self._encode_prompts(model, tokenize, person_groups)
            self._cos_features = self._encode_prompts(model, tokenize, cos_groups)
            # 后处理统一走 numpy（与 ONNX 后端共用 _clip_decide，避免两套判据漂移）
            self._text_features_np = self._text_features.cpu().numpy().astype(np.float32)
            self._person_features_np = self._person_features.cpu().numpy().astype(np.float32)
            self._cos_features_np = self._cos_features.cpu().numpy().astype(np.float32)

            self._model = model
            self._preprocess = preprocess
            self._tokenizer = tokenize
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

    def classify(self, img: Image.Image, crop: Image.Image | None = None) -> ClassificationResult:
        """CLIP zero-shot 分类（两阶段：具体类别竞争 → 通用兜底）。

        **为什么通用类别不参与竞争**：如果把 "a general photograph" 和具体类别
        一起做 softmax，它会匹配一切并抢走所有模糊样本（实测准确率从 38% 掉到
        10/16 里的 6/16）。所以这里先在**具体类别之间**竞争，再用通用提示做
        阈值判断：只有当最优具体类别的绝对相似度明显高于通用提示时，才判定为
        具体类别，否则落到 general。

        ``crop`` 可选：传入人物区域裁剪图，用于 cos/portrait 二分（见
        :meth:`_binary_prob`），9 分类仍用整图，避免裁掉场景信息。
        """
        if not self.available:
            return ClassificationResult(categories=[], backend="unavailable", error=self.error)
        try:
            import torch

            with torch.no_grad():
                tensor = self._preprocess(img).unsqueeze(0)
                feat = self._encode_image_torch(tensor)
                cos_feat = feat
                if crop is not None:
                    # 人物区域裁剪后复判：把背景（展厅货架、观众）裁掉，
                    # 只看服装与发型，这是 cos/portrait 二分最有效的输入。
                    ct = self._preprocess(crop).unsqueeze(0)
                    cos_feat = self._encode_image_torch(ct)

            return _clip_decide(
                self._class_keys, self._text_features_np,
                self._person_features_np, self._cos_features_np,
                feat, cos_feat, backend="clip",
            )
        except Exception as exc:
            return ClassificationResult(
                categories=[], backend="error", error=f"{type(exc).__name__}: {exc}"[:300]
            )

    def _encode_image_torch(self, tensor) -> "np.ndarray":
        """L2 归一化后的图像向量（numpy，float32）。"""
        feat = self._model.encode_image(tensor)
        feat = feat / feat.norm(dim=-1, keepdim=True)
        return feat.squeeze(0).cpu().numpy().astype(np.float32)

    def embed(self, img: Image.Image) -> list[float] | None:
        """取 CLIP 图像向量（用于语义相似度聚类）。"""
        if not self.available:
            return None
        try:
            import torch

            with torch.no_grad():
                tensor = self._preprocess(img).unsqueeze(0)
                feat = self._encode_image_torch(tensor)
            return [float(x) for x in feat.tolist()]
        except Exception:
            return None


# ---------------------------------------------------------------------------
# CLIP 后处理（两个后端共用）
# ---------------------------------------------------------------------------

def clip_prompt_groups() -> tuple[list[str], list[tuple[str, ...]],
                                  list[tuple[str, ...]], list[tuple[str, ...]]]:
    """三组互相独立的文本库，顺序必须与导出的文本库 npz 一致。

    1) 9 分类：正向 n 组 + 反向 n 组 + 通用兜底 1 组
    2) 人物门控：有人 / 无人
    3) cos 二分：cos / 普通人像
    """
    keys = list(CLASS_PROMPTS.keys())
    scene: list[tuple[str, ...]] = [tuple(CLASS_PROMPTS[k]) for k in keys]
    for k in keys:
        scene.append(tuple(CLASS_NEGATIVE_PROMPTS.get(k, ())) or ("",))
    scene.append((CLASS_FALLBACK_PROMPT,))
    return keys, scene, [PERSON_PROMPTS, NO_PERSON_PROMPTS], \
        [COS_BINARY_PROMPTS, PORTRAIT_BINARY_PROMPTS]


def clip_prompt_hash() -> str:
    """提示内容的 sha1。文本库 npz 与当前模板对不上时，ONNX 后端据此自动禁用。"""
    import hashlib
    import json

    keys, scene, person, cos = clip_prompt_groups()
    payload = json.dumps(
        {"keys": keys, "scene": scene, "person": person, "cos": cos},
        ensure_ascii=False, sort_keys=True,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _binary_prob_np(feat: "np.ndarray", bank: "np.ndarray", temperature: float = 25.0) -> float:
    """两组提示做 softmax，返回第一组的概率。"""
    sims = np.asarray(feat @ bank.T, dtype=np.float64)
    exp = np.exp((sims - sims.max()) * temperature)
    return float(exp[0] / exp.sum())


def _clip_decide(
    class_keys: list[str],
    class_features: "np.ndarray",
    person_features: "np.ndarray",
    cos_features: "np.ndarray",
    feat: "np.ndarray",
    cos_feat: "np.ndarray",
    backend: str = "clip",
) -> ClassificationResult:
    """CLIP 输出的统一后处理（两阶段：具体类别竞争 → 通用兜底）。

    **为什么通用类别不参与竞争**：如果把 "a general photograph" 和具体类别
    一起做 softmax，它会匹配一切并抢走所有模糊样本（实测准确率从 38% 掉到
    10/16 里的 6/16）。所以这里先在**具体类别之间**竞争；只有当 top1 与 top2
    几乎并列、无法确定类别时才落到 general（绝不强行归类）。

    PyTorch 后端与 ONNX 后端都走这里 —— 判据只有一份，改阈值/温度不会漏改。
    """
    n = len(class_keys)
    sims = np.asarray(feat @ class_features.T, dtype=np.float64)
    pos = sims[:n]                      # 各具体类别正向提示
    neg = sims[n:2 * n]                 # 各具体类别反向提示

    # 类别得分 = 正向相似度 - 0.5 × 反向相似度（抑制误分类）
    scores = pos - 0.5 * neg

    # **只用具体类别做 softmax**。CLIP 的绝对余弦相似度受提示写法影响很大：
    # 无论写多具体的描述，「a random photo of an unrelated everyday subject」
    # 这类通用描述的相似度总是更高（实测 0.18~0.23，具体类别只有 0.08~0.18）。
    # 所以「与通用提示比大小」不是可靠判据，**类别之间的相对排序**才是。
    exp = np.exp((scores - scores.max()) * 25.0)   # 温度 25 放大差异
    probs = exp / exp.sum()

    order = sorted(range(n), key=lambda i: probs[i], reverse=True)
    best_i = order[0]
    best_p = float(probs[best_i])
    second_p = float(probs[order[1]]) if n > 1 else 0.0

    # 置信度：top1/top2 的相对优势。
    # **不因 top1 绝对概率低而降级** —— 实测正确类别的 top1 概率常在 0.12~0.49
    # 之间（题材越接近越难分），但排名仍然正确；真正该降级的是「势均力敌」。
    advantage = best_p / max(second_p, 1e-9)
    certainty = float(np.clip((advantage - 1.0) / 1.2, 0.0, 1.0))
    confidence = float(np.clip(0.30 + 0.70 * certainty, 0.0, 1.0))

    # 两个独立二分：有人/无人、cos/普通人像。与 9 分类分开算，避免「背景像展厅」
    # 这类无关标签抢走概率。
    person_p = _binary_prob_np(feat, person_features)
    cos_p = _binary_prob_np(cos_feat, cos_features)

    if advantage < 1.05 or confidence < 0.30:
        return ClassificationResult(
            categories=[("general", 0.35), (class_keys[best_i], 0.3)],
            backend=backend, clip_person=person_p, clip_cos=cos_p,
        )

    top = [
        (class_keys[best_i], confidence),
        (class_keys[order[1]], float(np.clip(1.0 - confidence, 0.05, 0.6)))
        if n > 1 else ("general", 0.3),
    ]
    return ClassificationResult(
        categories=top, backend=backend, clip_person=person_p, clip_cos=cos_p,
    )


# ---------------------------------------------------------------------------
# CLIP ONNX 后端（桌面安装包用：无 torch、无联网、无分词器）
# ---------------------------------------------------------------------------

#: CLIP 预处理常量（与 open_clip 的 openai 权重一致）
_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
_CLIP_SIZE = 224

#: 文本库文件名（由 tools/export_clip_onnx.py 生成）
CLIP_TEXT_BANK = "clip_text_bank.npz"
#: 视觉编码器候选文件名，按优先级（int8 体积小、精度几乎无损）
CLIP_ONNX_MODELS = ("clip_vitb32_visual_int8.onnx", "clip_vitb32_visual.onnx")


def clip_asset_dirs() -> list[Path]:
    """查找模型/文本库的目录，优先级从高到低。"""
    dirs: list[Path] = []
    env = os.environ.get("PHOTOCURATOR_CLIP_DIR")
    if env:
        dirs.append(Path(env))
    dirs.append(Path.home() / ".photocurator" / "models")
    dirs.append(Path(__file__).resolve().parent.parent / "assets")
    return dirs


def _clip_preprocess(img: Image.Image) -> "np.ndarray":
    """复刻 open_clip 的 val 预处理：短边缩放 224（bicubic）→ 中心裁剪 → 归一化。

    必须与 torchvision 的 Resize/CenterCrop 取整方式一致，否则向量会有细微偏差
    （导出时用真实 torch 预处理做过数值对齐，见 tools/verify_clip_onnx.py）。
    """
    img = img.convert("RGB")
    w, h = img.size
    if w <= h:
        ow, oh = _CLIP_SIZE, int(_CLIP_SIZE * h / w)
    else:
        oh, ow = _CLIP_SIZE, int(_CLIP_SIZE * w / h)
    if (ow, oh) != (w, h):
        img = img.resize((ow, oh), Image.BICUBIC)
    left = int(round((ow - _CLIP_SIZE) / 2.0))
    top = int(round((oh - _CLIP_SIZE) / 2.0))
    img = img.crop((left, top, left + _CLIP_SIZE, top + _CLIP_SIZE))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - np.asarray(_CLIP_MEAN, dtype=np.float32)) / np.asarray(_CLIP_STD, dtype=np.float32)
    return np.ascontiguousarray(arr.transpose(2, 0, 1))[None, ...]


class ClipOnnxClassifier:
    """CLIP zero-shot 分类器（ONNX Runtime 后端）。

    桌面安装包不含 torch，所以把 CLIP 拆成「预计算文本库 + ONNX 视觉编码器」：
    提示是固定的，文本向量导出时算好（几 KB），运行时只跑图像编码器。
    无 torch、无联网、无分词器，体积增量约 90 MB（int8）。

    模型缺失、onnxruntime 缺失、或文本库与当前提示模板不一致时 ``available``
    为 False，上层自动回退到启发式分类器（与 PyTorch 后端不可用时行为一致）。
    """

    backend = "clip-onnx"

    def __init__(self, model_name: str | None = None) -> None:
        #: 指定视觉编码器文件名（默认按 CLIP_ONNX_MODELS 优先级找）
        self._candidates = (model_name,) if model_name else CLIP_ONNX_MODELS
        self._session = None
        self._input_name = ""
        self._class_keys: list[str] = []
        self._text_features = None
        self._person_features = None
        self._cos_features = None
        self._model_path: Path | None = None
        self._error: str | None = None
        self._probed = False
        self._lock = threading.Lock()

    def _probe(self) -> None:
        self._probed = True
        try:
            import onnxruntime as ort

            bank_path = next((d / CLIP_TEXT_BANK for d in clip_asset_dirs()
                              if (d / CLIP_TEXT_BANK).exists()), None)
            model_path = next((d / name for d in clip_asset_dirs()
                               for name in self._candidates if (d / name).exists()), None)
            if bank_path is None or model_path is None:
                self._error = (
                    f"未找到 CLIP ONNX 资源（需要 {CLIP_TEXT_BANK} 与 "
                    f"{'/'.join(CLIP_ONNX_MODELS)} 之一）"
                )
                return

            with np.load(bank_path, allow_pickle=False) as bank:
                stored_hash = str(bank["prompt_hash"])
                if stored_hash != clip_prompt_hash():
                    self._error = (
                        "文本库与当前提示模板不一致，请重跑 "
                        "tools/export_clip_onnx.py 重新导出"
                    )
                    return
                self._class_keys = [str(k) for k in bank["class_keys"].tolist()]
                self._text_features = np.asarray(bank["class_features"], dtype=np.float32)
                self._person_features = np.asarray(bank["person_features"], dtype=np.float32)
                self._cos_features = np.asarray(bank["cos_features"], dtype=np.float32)

            if list(self._class_keys) != list(CLASS_PROMPTS.keys()):
                self._error = "文本库类别顺序与当前模板不一致，请重新导出"
                return

            opts = ort.SessionOptions()
            # 分类是单张串行的，线程开满会把机器拖死（torch 后端踩过这个坑）
            opts.intra_op_num_threads = max(1, min(4, (os.cpu_count() or 2) // 2))
            opts.inter_op_num_threads = 1
            opts.log_severity_level = 3
            self._session = ort.InferenceSession(
                str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self._input_name = self._session.get_inputs()[0].name
            self._model_path = model_path
            self._error = None
        except ImportError:
            self._error = "未安装 onnxruntime"
        except Exception as exc:
            self._error = f"{type(exc).__name__}: {exc}"[:300]

    @property
    def available(self) -> bool:
        if not self._probed:
            with self._lock:
                if not self._probed:
                    self._probe()
        return self._session is not None

    @property
    def error(self) -> str | None:
        if not self._probed:
            with self._lock:
                if not self._probed:
                    self._probe()
        return self._error

    @property
    def model_path(self) -> Path | None:
        return self._model_path

    def _encode(self, img: Image.Image) -> "np.ndarray":
        """L2 归一化后的图像向量（numpy，float32）。"""
        out = self._session.run(None, {self._input_name: _clip_preprocess(img)})[0]
        vec = np.asarray(out, dtype=np.float32).reshape(-1)
        return vec / max(float(np.linalg.norm(vec)), 1e-12)

    def classify(self, img: Image.Image, crop: Image.Image | None = None) -> ClassificationResult:
        if not self.available:
            return ClassificationResult(categories=[], backend="unavailable", error=self.error)
        try:
            feat = self._encode(img)
            cos_feat = self._encode(crop) if crop is not None else feat
            return _clip_decide(
                self._class_keys, self._text_features,
                self._person_features, self._cos_features,
                feat, cos_feat, backend=self.backend,
            )
        except Exception as exc:
            return ClassificationResult(
                categories=[], backend="error", error=f"{type(exc).__name__}: {exc}"[:300]
            )

    def embed(self, img: Image.Image) -> list[float] | None:
        if not self.available:
            return None
        try:
            return [float(x) for x in self._encode(img).tolist()]
        except Exception:
            return None


_CLIP: "ClipClassifier | ClipOnnxClassifier | None" = None


def get_clip() -> "ClipClassifier | ClipOnnxClassifier":
    """取 CLIP 后端：优先 PyTorch（源码环境），否则 ONNX（桌面安装包）。

    环境变量 ``PHOTOCURATOR_CLIP_BACKEND`` 可强制 ``torch`` / ``onnx`` / ``off``，
    便于排查与离线标定。
    """
    global _CLIP
    if _CLIP is not None:
        return _CLIP

    prefer = os.environ.get("PHOTOCURATOR_CLIP_BACKEND", "").strip().lower()
    if prefer == "onnx":
        _CLIP = ClipOnnxClassifier()
    elif prefer == "torch":
        _CLIP = ClipClassifier()
    elif prefer == "off":
        _CLIP = ClipClassifier()  # 探测必然失败 → 纯启发式
    else:
        torch_backend = ClipClassifier()
        if torch_backend.available:
            _CLIP = torch_backend
        else:
            onnx_backend = ClipOnnxClassifier()
            _CLIP = onnx_backend if onnx_backend.available else torch_backend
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

    # 人物区域裁剪图：只给 cos/portrait 二分用，9 分类仍用整图（保留场景信息）。
    # 漫展 cos 的背景（展厅货架、观众、灯光）语义很强，整图上 CLIP 容易被带偏。
    # 兼容只接受单参数的 classify 替身（测试/外部替换），裁剪不可用时退回整图。
    crop = person_crop(img)
    try:
        clip_res = clip.classify(img, crop)
    except TypeError:
        clip_res = clip.classify(img)
    if not clip_res.categories:
        return heuristic

    return fuse_results(heuristic, clip_res)


def fuse_results(
    heuristic: ClassificationResult,
    clip_res: ClassificationResult,
    cos_threshold: float = CLIP_COS_BINARY_THRESHOLD,
) -> ClassificationResult:
    """混合判定：启发式几何证据 + CLIP 语义。

    抽成独立函数是为了**离线标定**：:mod:`tools.calibrate_cos_threshold` 用缓存的
    启发式结果 + 缓存的 CLIP 概率直接重放本函数，扫不同 ``cos_threshold`` 即可
    拿到真实图库上的召回/误判曲线，不必重跑任何模型。判据只在这里改一份，
    标定脚本自动跟着变，不会出现「注释里的阈值和代码不一致」。

    ``cos_threshold`` 仅影响 v12 的 CLIP 独立二分扶回规则。
    """
    clip_cat, clip_conf = clip_res.categories[0]
    heur_cat, heur_conf = heuristic.categories[0]
    # CLIP 的两个独立二分概率在所有分支都带出去：界面/日志能看到「为什么判 cos」，
    # 排查误判时不必重跑模型。
    clip_kw = {"clip_person": clip_res.clip_person, "clip_cos": clip_res.clip_cos}

    # 硬证据优先：YuNet 没检出人脸，就不允许 CLIP 把花瓣/晚霞判成人像或 Cos。
    if not heuristic.face_support and clip_cat in ("portrait", "cos") and heur_cat != clip_cat:
        return ClassificationResult(
            categories=[(heur_cat, max(heur_conf, 0.55))] + heuristic.categories[1:],
            backend="clip+heuristic", face_count=0, **clip_kw,
        )
    # 花草证据明确时，优先于 CLIP 的相近题材（macro/landscape/architecture）。
    if heur_cat == "flower" and clip_cat in ("macro", "landscape", "architecture", "portrait", "cos"):
        return ClassificationResult(
            categories=[(heur_cat, max(heur_conf, 0.60))] + heuristic.categories[1:],
            backend="clip+heuristic", face_count=heuristic.face_count, **clip_kw,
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
            backend="clip+heuristic", face_count=heuristic.face_count, **clip_kw,
        )

    # v12: CLIP **独立二分**扶回 cos。9 分类 softmax 里 cos 常被 portrait 抢走
    # （实测漫展有 142 张 cos 被启发式/9 分类判成人像），但把「cos vs 普通人像」
    # 单独拿出来做二分、并改用**人物区域裁剪图**作输入后，区分度大幅提高：
    # 真实图库 1227 张实测 clip_cos 的 AUC 0.897（9 分类置信度仅 0.663）。
    # 阈值与门控由 tools/calibrate_cos_threshold.py 端到端标定（见常量注释）：
    # clip_cos>=0.80 且「有人脸 + 中低反差」时扶回 67 张漫展 cos、误扶 1 张日常。
    # 注意：这条规则**不能**反过来用（clip_cos 低就把启发式的 cos 打回人像）——
    # 实测启发式强证据（>=9 分）被 CLIP 9 分类推翻的 10 张全是日常误判，
    # 保护启发式只会把误判率从 11.0% 抬回 15.9%。
    if (heur_cat != "cos" and clip_res.clip_cos >= cos_threshold
            and heuristic.face_count > 0 and heuristic.contrast <= 0.55):
        return ClassificationResult(
            categories=[("cos", max(clip_res.clip_cos, cos_threshold))]
            + heuristic.categories[1:3],
            backend="clip+heuristic", face_count=heuristic.face_count,
            cos_evidence=heuristic.cos_evidence, contrast=heuristic.contrast,
            person_ratio=heuristic.person_ratio,
            clip_person=clip_res.clip_person, clip_cos=clip_res.clip_cos,
        )

    # v11: CLIP 满置信 Cos 放行。40 张车展实测 CLIP 误判 Cos 的置信度全部
    # <=0.901，而漫展真 Cos 绝大多数是 1.00；配合「启发式至少 2 分证据 +
    # 中低反差」双门控，可以安全扶回黑发/暗光的漫展 Cos（纯启发式判不了）。
    # 红棕染发模特反例（CLIP 1.00 但 contrast 0.60、证据偏高）被 contrast
    # 门控排除。
    if (clip_cat == "cos" and heur_cat != "cos"
            and clip_conf >= 0.95 and heuristic.cos_evidence >= 2
            and heuristic.contrast <= 0.55):
        return ClassificationResult(
            categories=[("cos", clip_conf)] + heuristic.categories[1:3],
            backend="clip+heuristic", face_count=heuristic.face_count,
            cos_evidence=heuristic.cos_evidence, **clip_kw,
        )

    # Cos 硬门控：CLIP 的 "costume" 语义过宽，常把晚礼服/红裙写真判成 Cos。
    # 启发式若找不到足够 Cos 证据（非自然发色 / 夸张妆容 / 大面积戏服），
    # 一律采信启发式的人像结论，不让 CLIP 覆盖。阈值随判据升级到 3：
    # 场景一致性单项就能给 3 分，不能让它单独放行 CLIP 的 Cos 结论。
    if clip_cat == "cos" and heur_cat != "cos" and heuristic.cos_evidence < 3:
        return ClassificationResult(
            categories=[(heur_cat, max(heur_conf, 0.55))] + heuristic.categories[1:],
            backend="clip+heuristic", face_count=heuristic.face_count,
            cos_evidence=heuristic.cos_evidence, **clip_kw,
        )

    # CLIP 很有把握 → 直接采信
    if clip_conf >= 0.50:
        return ClassificationResult(
            categories=clip_res.categories, backend="clip+heuristic",
            face_count=heuristic.face_count, **clip_kw,
        )

    # 两者一致 → 互相印证，置信度取较高者
    if clip_cat == heur_cat:
        return ClassificationResult(
            categories=[(clip_cat, max(clip_conf, heur_conf))] + heuristic.categories[1:],
            backend="clip+heuristic", **clip_kw,
        )

    # 冲突 → 采信启发式（几何证据更硬），并保留 CLIP 的判断供界面参考
    merged = [(heur_cat, max(heur_conf, 0.40))]
    for cat, conf in clip_res.categories:
        if cat != heur_cat:
            merged.append((cat, float(conf)))
            break
    return ClassificationResult(categories=merged[:3], backend="clip+heuristic", **clip_kw)


def classifier_status() -> dict[str, object]:
    clip = get_clip()
    return {
        "clip_available": clip.available,
        "clip_error": clip.error,
        "clip_backend": getattr(clip, "backend", "clip"),
        "fallback": "heuristic",
        "version": CLASSIFIER_VERSION,
        "categories": list(CLASS_PROMPTS.keys()),
    }
