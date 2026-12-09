"""主体信号层：YuNet 人脸框 / 关键点 + 睁眼度启发式检测。

**为什么需要这一层**：旧构图算子用 Canny 边缘重心猜「主体在哪」，人像的边缘
分布都差不多，导致构图分挤在 0.373~0.468 的极窄区间，批内分位一放大就成了
0~100 的假差异（与大模型构图分相关系数仅 0.06）。

 YuNet 已经随包分发（228KB ONNX），这里复用它的人脸框与 5 点关键点，
给人像提供**真实的主体位置**；同时用眼睛 ROI 的暗区形态做睁眼度估计，
用于标记「闭眼」这类硬伤。

设计原则：
- **零新增依赖**：只用 cv2 + 已有 YuNet 模型；
- **优雅降级**：缺模型 / 检测失败时返回空结果，上层自动回退到边缘重心；
- **保守判定**：睁眼度只在证据明确时给低分，避免把戴眼镜/侧光误判为闭眼。

YuNet 输出格式（每行 15 个数）：
    x, y, w, h,                        # 人脸框
    x_right_eye, y_right_eye,          # 右眼中心
    x_left_eye, y_left_eye,            # 左眼中心
    x_nose, y_nose,                    # 鼻尖
    x_right_mouth, y_right_mouth,      # 右嘴角
    x_left_mouth, y_left_mouth,        # 左嘴角
    confidence
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass(slots=True)
class FaceBox:
    """一张检测到的人脸（坐标均为归一化 0~1）。"""

    cx: float = 0.5          # 双眼连线中点 x（比 bbox 中心更接近「主体」）
    cy: float = 0.5
    box_cx: float = 0.5      # bbox 中心 x
    box_cy: float = 0.5
    width: float = 0.0       # bbox 归一化宽
    height: float = 0.0
    area: float = 0.0        # bbox 归一化面积
    confidence: float = 0.0
    eye_openness: float = 1.0  # 0~1，越小越像闭眼；1=明显睁开或无法判断
    eye_evidence: bool = False  # 是否成功定位双眼（有证据才用睁眼度）

    @property
    def center(self) -> tuple[float, float]:
        return self.cx, self.cy


@dataclass(slots=True)
class SubjectSignals:
    """主体信号汇总，供构图维度使用。"""

    faces: list[FaceBox] = field(default_factory=list)
    #: 主体中心（归一化）。多人时取面积最大的人脸；无人脸时 None。
    subject_center: tuple[float, float] | None = None
    #: 主体面积占比（0~1），用于留白/主体大小评分
    subject_area: float = 0.0
    #: 最可信人脸的睁眼度（0~1）；无有效证据时为 1.0（不扣分）
    min_eye_openness: float = 1.0
    #: 是否检出了可用人脸
    has_face: bool = False
    #: 检测后端说明（调试用）
    backend: str = "yunet"

    def as_dict(self) -> dict[str, object]:
        return {
            "has_face": self.has_face,
            "subject_center": self.subject_center,
            "subject_area": round(self.subject_area, 4),
            "min_eye_openness": round(self.min_eye_openness, 4),
            "face_count": len(self.faces),
        }


def _detector():
    """复用 classifier 的线程本地 YuNet 检测器（同一模型、同一阈值）。"""
    try:
        from .classifier import _face_detector

        return _face_detector()
    except Exception as exc:  # pragma: no cover - 导入异常极少见
        log.warning("主体检测初始化失败：%s", exc)
        return None


def _to_bgr(image) -> np.ndarray | None:
    """PIL/ndarray → OpenCV BGR。优先走 cv2.imdecode 以匹配 YuNet 前处理。"""
    import cv2

    filename = getattr(image, "filename", None)
    if filename:
        try:
            bgr = cv2.imdecode(np.fromfile(str(filename), dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is not None:
                return bgr
        except Exception:
            pass
    if isinstance(image, np.ndarray):
        arr = image
    elif hasattr(image, "convert"):
        arr = np.asarray(image.convert("RGB"))
    else:
        return None
    if arr.ndim == 2:
        return cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_GRAY2BGR)
    if arr.shape[2] == 4:
        return cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGBA2BGR)
    return cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2BGR)


def detect_faces(image, *, max_edge: int = 640) -> SubjectSignals:
    """用 YuNet 检测人脸，返回归一化的主体信号。

    失败（缺模型 / 无 cv2 / 解码异常）时返回空的 ``SubjectSignals``，
    上层据此回退到旧的边缘重心构图。
    """
    det = _detector()
    if det is None:
        return SubjectSignals()
    bgr = _to_bgr(image)
    if bgr is None:
        return SubjectSignals()

    try:
        import cv2

        h, w = bgr.shape[:2]
        scale = min(1.0, max_edge / max(h, w))
        if scale < 1.0:
            work = cv2.resize(
                bgr, (max(1, int(w * scale)), max(1, int(h * scale))),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            work = bgr
        wh, ww = work.shape[:2]
        det.setInputSize((ww, wh))
        _, raw = det.detect(work)
        if raw is None or len(raw) == 0:
            return SubjectSignals()

        faces: list[FaceBox] = []
        for row in raw:
            v = [float(x) for x in row[:15]]
            if len(v) < 15:
                continue
            x, y, bw, bh = v[0], v[1], v[2], v[3]
            # 归一化到原图尺寸
            fx, fy = x / ww, y / wh
            fw, fh = bw / ww, bh / wh
            rex, rey = v[4] / ww, v[5] / wh
            lex, ley = v[6] / ww, v[7] / wh
            eye_open, evidence = _eye_openness(work, x, y, bw, bh, v)
            faces.append(FaceBox(
                cx=float((rex + lex) / 2.0),
                cy=float((rey + ley) / 2.0),
                box_cx=float(fx + fw / 2.0),
                box_cy=float(fy + fh / 2.0),
                width=float(fw), height=float(fh),
                area=float(max(0.0, fw * fh)),
                confidence=float(v[14]),
                eye_openness=eye_open,
                eye_evidence=evidence,
            ))

        if not faces:
            return SubjectSignals()
        main = max(faces, key=lambda f: f.area)
        evidents = [f.eye_openness for f in faces if f.eye_evidence]
        return SubjectSignals(
            faces=faces,
            subject_center=main.center,
            subject_area=main.area,
            min_eye_openness=min(evidents) if evidents else 1.0,
            has_face=True,
            backend="yunet",
        )
    except Exception as exc:
        log.warning("YuNet 主体检测失败：%s", exc)
        return SubjectSignals()


def _eye_openness(
    work: np.ndarray,
    x: float, y: float, bw: float, bh: float,
    row: list[float],
) -> tuple[float, bool]:
    """估计睁眼度（0~1，越小越像闭眼）。

    方法（启发式，保守）：
    1. 用 YuNet 的双眼中心裁出眼睛 ROI（宽度约为脸宽的 22%）；
    2. 睁眼时瞳孔是暗色圆形，暗区在**垂直方向有跨度**；
       闭眼时是一条水平暗线，垂直跨度很小；
    3. 用「暗区垂直跨度 / ROI 高度」与经验阈值映射成分数，
       只在证据充分时给低分，否则返回 1.0（不扣分）。

    返回 ``(score, evidence)``：evidence=False 表示图像太小或 ROI 无效。
    """
    h, w = work.shape[:2]
    ex1, ey1 = row[4], row[5]
    ex2, ey2 = row[6], row[7]
    # 眼睛 ROI 尺寸：脸宽的 ~22%，高 ~11%
    rw = max(8, int(bw * 0.22))
    rh = max(5, int(bh * 0.11))
    score_list: list[float] = []

    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY) if work.ndim == 3 else work
    for ex, ey in ((ex1, ey1), (ex2, ey2)):
        cx, cy = int(ex), int(ey)
        x0, x1 = max(0, cx - rw // 2), min(w, cx + rw // 2)
        y0, y1 = max(0, cy - rh // 2), min(h, cy + rh // 2)
        if x1 - x0 < 6 or y1 - y0 < 4:
            continue
        roi = gray[y0:y1, x0:x1].astype(np.float32)
        if roi.size < 24:
            continue

        # 暗像素阈值：ROI 中位数以下一定幅度（自适应亮度）
        med = float(np.median(roi))
        spread = float(np.percentile(roi, 90) - np.percentile(roi, 10))
        if spread < 12:
            # 几乎无对比 → 无法判断（可能闭眼也可能过曝），保守不扣分
            continue
        dark = roi < (med - max(8.0, spread * 0.35))
        if dark.sum() < 3:
            continue

        # 只统计中心 70% 区域，避开眉毛/脸颊
        hh, ww = dark.shape
        cy0, cy1 = int(hh * 0.15), max(int(hh * 0.15) + 1, int(hh * 0.85))
        cx0, cx1 = int(ww * 0.15), max(int(ww * 0.15) + 1, int(ww * 0.85))
        core = dark[cy0:cy1, cx0:cx1]
        if core.size == 0 or core.sum() < 2:
            continue

        # 暗区垂直跨度：有暗像素的行数 / 总行数
        active_rows = int(np.count_nonzero(core.sum(axis=1) >= 1))
        vertical_ratio = active_rows / core.shape[0]
        # 睁眼（圆形瞳孔）≈ 0.7~1.0；闭眼（细线）≈ 0.15~0.4
        # 映射：<0.30 → 0.0（疑似闭眼），>=0.55 → 1.0（明显睁开）
        s = float(np.clip((vertical_ratio - 0.30) / 0.25, 0.0, 1.0))
        score_list.append(s)

    if not score_list:
        return 1.0, False
    return float(np.mean(score_list)), True


def thirds_affinity_from_center(cx: float, cy: float) -> float:
    """主体中心到最近三分点的契合度（0~1）。

    三分点附近（距离 < 0.12）给满分，画面中心（距离 ≈ 0.236）给约 0.44，
    边缘（距离 > 0.42）给 0。居中构图不算错，只是不如三分法有张力。
    """
    points = ((1 / 3, 1 / 3), (2 / 3, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 2 / 3))
    d = min(float(np.hypot(cx - px, cy - py)) for px, py in points)
    return float(np.clip(1.0 - d / 0.42, 0.0, 1.0))


# ---------------------------------------------------------------------------
# U²-Net / rembg 主体分割（通用主体，补 YuNet 只认人脸的短板）
# ---------------------------------------------------------------------------
_REMBG_SESSION = None
_REMBG_LOCK = __import__("threading").Lock()
_REMBG_FAILED = False


def rembg_status() -> dict[str, object]:
    """给配置界面展示 U²-Net 依赖状态（不触发模型下载）。"""
    import importlib.util
    import sys

    ok = importlib.util.find_spec("rembg") is not None and importlib.util.find_spec(
        "onnxruntime"
    ) is not None
    frozen = bool(getattr(sys, "frozen", False))
    reason = "ok" if ok else (
        "桌面打包版未包含 U²-Net；源码环境安装 rembg + onnxruntime 后可用"
        if frozen else "rembg / onnxruntime 未安装"
    )
    return {"available": ok, "reason": reason, "model": "u2netp (~4.7MB)"}


def _rembg_session(models_dir=None):
    """懒加载 rembg session（u2netp 约 4.7MB，首次下载）。

    注意：rembg 2.x 会忽略 ``model_dir`` 参数，模型实际落在
    ``~/.rembg/models/u2netp/u2netp.onnx``（由 rembg 自身管理）。
    下载失败 / 依赖缺失时标记 ``_REMBG_FAILED``，后续调用直接降级，
    避免每张照片都重试导致扫描卡住。
    """
    global _REMBG_SESSION, _REMBG_FAILED
    if _REMBG_SESSION is not None:
        return _REMBG_SESSION
    if _REMBG_FAILED:
        return None
    with _REMBG_LOCK:
        if _REMBG_SESSION is not None or _REMBG_FAILED:
            return _REMBG_SESSION
        try:
            from rembg import new_session

            kwargs: dict = {}
            if models_dir:
                from pathlib import Path

                p = Path(models_dir) / "u2net"
                p.mkdir(parents=True, exist_ok=True)
                kwargs["model_dir"] = str(p)
            _REMBG_SESSION = new_session("u2netp", **kwargs)
            return _REMBG_SESSION
        except Exception as exc:
            log.warning("rembg 主体分割不可用（已降级）：%s", exc)
            _REMBG_FAILED = True
            return None


def segment_subject(image, models_dir=None) -> SubjectSignals:
    """用 U²-Net 抠出主体，返回主体中心与面积占比。

    仅适合**有明确单一主体**的照片（人像、宠物、主体特写）；风景大场景的
    掩膜可能覆盖大半画面，此时 ``subject_area`` 过大，调用方可据此忽略。

    依赖 rembg + onnxruntime；任一不可用返回空信号（优雅降级）。
    """
    from PIL import Image

    session = _rembg_session(models_dir)
    if session is None:
        return SubjectSignals()

    try:
        from rembg import remove

        pil = image.convert("RGB") if hasattr(image, "convert") else Image.fromarray(image)
        rgba = remove(pil, session=session, alpha_matting=False)
        alpha = np.asarray(rgba)[:, :, 3].astype(np.float32) / 255.0
        h, w = alpha.shape
        if h < 16 or w < 16:
            return SubjectSignals()
        mask = alpha > 0.5
        area = float(mask.sum() / mask.size)
        if area < 0.01 or area > 0.85:
            # 主体过小（几乎全透明）或过大（整张都是前景）→ 信号不可信
            return SubjectSignals(backend="rembg")

        ys, xs = np.nonzero(mask)
        cx = float(xs.mean() / w)
        cy = float(ys.mean() / h)
        return SubjectSignals(
            subject_center=(cx, cy),
            subject_area=area,
            min_eye_openness=1.0,
            has_face=False,
            backend="rembg",
        )
    except Exception as exc:
        log.warning("U²-Net 主体分割失败：%s", exc)
        return SubjectSignals(backend="rembg")


def detect_subject(
    image,
    *,
    use_yunet: bool = True,
    use_rembg: bool = False,
    models_dir=None,
) -> SubjectSignals:
    """统一主体检测入口：YuNet 人脸优先，rembg 通用主体兜底。

    - **YuNet 检出人脸**：直接用它（人像最准，且带睁眼度）；
    - **无人脸 + 启用 rembg**：用 U²-Net 掩膜中心；
    - **都不可用/无主体**：返回空信号，构图回退到 Canny 边缘重心。

    这样风景照不会被 YuNet 的「无人脸」拖累，人像又不会用粗糙的抠图中心。
    """
    signals = SubjectSignals()
    if use_yunet:
        signals = detect_faces(image)
    if not signals.has_face and use_rembg:
        seg = segment_subject(image, models_dir=models_dir)
        if seg.subject_center is not None:
            signals = seg
    return signals
