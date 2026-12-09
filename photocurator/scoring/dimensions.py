"""本地可解释的「画质 / 构图 / 美学」维度算子。

**为什么必须本地实现这三个维度**：
方案第 3.3 节设计的是「分类 → 权重模板 → 四维融合」。如果构图与美学只是
技术分的复制品，四维加权就退化成「分类 × 同一个数」，**分类驱动的评分系统
等于没做**。所以这里用**独立信号**实现三个维度，保证：

- 画质（perceptual）：关注高频细节保留、局部对比度、块效应 —— 与「合焦准不准」正交；
- 构图（composition）：关注主体位置、三分法契合度、留白、地平线位置；
- 美学（aesthetic）：关注色彩和谐度、明暗层次、对比度、视觉复杂度。

这些量全部**可解释、可复现、零依赖**，且与大模型 VLM 判断形成互补：
本地层负责「有没有明显硬伤」，VLM 负责「好不好看」。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from .deterministic import _to_gray_array, _to_rgb_array

# 三分法参考点（归一化坐标）
RULE_OF_THIRDS: tuple[tuple[float, float], ...] = (
    (1 / 3, 1 / 3), (2 / 3, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 2 / 3),
)
# 地平线理想位置（归一化 y）
HORIZON_IDEAL: tuple[float, ...] = (1 / 3, 2 / 3)


@dataclass(slots=True)
class DimensionMetrics:
    """三个本地维度的原始指标。"""

    # 画质
    high_freq_ratio: float = 0.0      # 高频能量占比
    local_contrast: float = 0.0       # 局部对比度
    detail_density: float = 0.0       # 细节密度
    block_artifact: float = 0.0       # JPEG 块效应强度（越小越好）
    subject_sharpness: float = -1.0   # 主体锐度（0~1）；-1=无证据/无人脸
    bg_sharpness: float = -1.0        # 背景锐度（0~1）；-1=无证据/无人脸
    bg_blur_ratio: float = -1.0       # 背景/主体锐度比；<0.6=明显虚化
    perceptual: float = 0.0           # 0~1 汇总

    # 构图
    subject_offset: float = 0.0       # 主体重心到最近三分点的距离（0~1，越小越好）
    thirds_affinity: float = 0.0      # 三分区域边缘密度占比
    whitespace: float = 0.0          # 留白比例
    horizon_position: float = 0.0     # 地平线位置契合度
    balance: float = 0.0             # 左右/上下视觉平衡
    composition: float = 0.0         # 0~1 汇总
    subject_source: str = "edges"    # 主体中心来源：edges / yunet / rembg
    eye_openness: float = 1.0        # 睁眼度（0~1，越小越像闭眼）；1=无证据不扣分
    bg_detail: float = 0.0           # 人像背景层次（0~1）
    subject_scale: float = 0.0       # 主体占比适宜度（0~1）

    # 美学
    color_harmony: float = 0.0        # 色相和谐度
    color_vibrancy: float = 0.0       # 饱和度适宜度
    tonal_range: float = 0.0         # 明暗层次
    contrast: float = 0.0            # 反差
    complexity: float = 0.0          # 视觉复杂度适宜度
    aesthetic: float = 0.0           # 0~1 汇总

    def as_dict(self) -> dict[str, float]:
        return {
            "perceptual": self.perceptual,
            "composition": self.composition,
            "aesthetic": self.aesthetic,
            "high_freq_ratio": self.high_freq_ratio,
            "local_contrast": self.local_contrast,
            "detail_density": self.detail_density,
            "block_artifact": self.block_artifact,
            "subject_sharpness": self.subject_sharpness,
            "bg_sharpness": self.bg_sharpness,
            "bg_blur_ratio": self.bg_blur_ratio,
            "subject_offset": self.subject_offset,
            "thirds_affinity": self.thirds_affinity,
            "whitespace": self.whitespace,
            "horizon_position": self.horizon_position,
            "balance": self.balance,
            "subject_source": self.subject_source,
            "eye_openness": self.eye_openness,
            "bg_detail": self.bg_detail,
            "subject_scale": self.subject_scale,
            "color_harmony": self.color_harmony,
            "color_vibrancy": self.color_vibrancy,
            "tonal_range": self.tonal_range,
            "contrast": self.contrast,
            "complexity": self.complexity,
        }


# ---------------------------------------------------------------------------
# 画质
# ---------------------------------------------------------------------------
def subject_background_sharpness(gray: np.ndarray, faces: list) -> tuple[float, float, float]:
    """分别测量主体（人脸框内）与背景（框外）的清晰度。

    Returns:
        ``(subject_sharp, bg_sharp, ratio)``，均为 0~1。
        - subject_sharp：人脸框内拉普拉斯能量归一值（主体合焦程度）；
        - bg_sharp：框外区域的拉普拉斯能量归一值（背景虚化程度）；
        - ratio：bg_sharp / (subject_sharp + eps)，< 0.6 视为明显虚化。

    借鉴自 p1 的九宫格主体/背景清晰度分离思路，但用 YuNet 人脸框替代
    九宫格中心区，主体定位更准。无人脸时返回 (-1,-1,-1) 表示不确定。
    """
    h, w = gray.shape[:2]
    if not faces:
        return -1.0, -1.0, -1.0
    face = max(faces, key=lambda f: getattr(f, "area", 0.0))
    cx = float(getattr(face, "cx", 0.5))
    cy = float(getattr(face, "cy", 0.5))
    fw = float(getattr(face, "width", 0.2))
    fh = float(getattr(face, "height", 0.2))
    # 人脸框略放大 1.3 倍，把头发/肩部一并纳入主体区
    x0, x1 = int((cx - fw * 0.65) * w), int((cx + fw * 0.65) * w)
    y0, y1 = int((cy - fh * 0.65) * h), int((cy + fh * 0.65) * h)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return -1.0, -1.0, -1.0

    g = gray.astype(np.float64)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F).astype(np.float64))
    subject_energy = float(np.mean(lap[y0:y1, x0:x1]))
    mask = np.ones((h, w), dtype=bool)
    mask[y0:y1, x0:x1] = False
    bg_pixels = int(mask.sum())
    if bg_pixels < 100:
        return -1.0, -1.0, -1.0
    bg_energy = float(np.mean(lap[mask]))

    # 归一到 0~1：拉普拉斯均值 12 视为「很清晰」的经验上限
    subject_sharp = float(np.clip(subject_energy / 12.0, 0.0, 1.0))
    bg_sharp = float(np.clip(bg_energy / 12.0, 0.0, 1.0))
    ratio = bg_sharp / (subject_sharp + 1e-3)
    return subject_sharp, bg_sharp, float(ratio)


def compute_perceptual(
    gray: np.ndarray,
    faces: list | None = None,
) -> tuple[float, dict[str, float]]:
    """画质维度：高频保留 + 局部对比度 + 细节密度 - 块效应。

    有人脸框时改用「主体锐度 + 背景虚化」替代全图高频能量，避免把
    人像浅景深的艺术虚化误判为画质缺陷。无人脸时行为与旧版一致。
    """
    h, w = gray.shape[:2]
    if h < 16 or w < 16:
        return 0.5, {}

    # 1) 高频能量占比：拉普拉斯能量 / 总能量
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    lap_energy = float(np.mean(lap.astype(np.float64) ** 2))
    total_energy = float(np.var(gray.astype(np.float64))) + 1e-6
    high_freq_ratio = float(np.clip(lap_energy / (total_energy * 4.0 + 1e-6), 0.0, 1.0))

    # 2) 局部对比度：3x3 均值图的方差
    blur = cv2.blur(gray, (3, 3))
    local_contrast = float(np.std(gray.astype(np.float64) - blur.astype(np.float64)))

    # 3) 细节密度：Canny 边缘占比
    edges = cv2.Canny(gray, 50, 150)
    detail_density = float(np.count_nonzero(edges) / edges.size)

    # 4) JPEG 块效应：8x8 块边界 vs 块内的梯度均值之比
    block_artifact = _block_artifact(gray)

    # 汇总（加权平均）
    hf_score = float(np.clip(high_freq_ratio * 2.2, 0.0, 1.0))
    score = (
        0.30 * hf_score
        + 0.28 * float(np.clip(local_contrast / 18.0, 0.0, 1.0))
        + 0.24 * float(np.clip(detail_density / 0.06, 0.0, 1.0))
        + 0.18 * float(np.clip(1.0 - block_artifact, 0.0, 1.0))
    )
    details = {
        "high_freq_ratio": high_freq_ratio,
        "local_contrast": local_contrast,
        "detail_density": detail_density,
        "block_artifact": block_artifact,
    }

    # 人像浅景深修正：全图高频被背景虚化拉低时，改用主体锐度评价合焦，
    # 并把「背景虚化」作为正向构图信号，而不是当画质缺陷扣分。
    subject_sharp, bg_sharp, ratio = subject_background_sharpness(gray, faces or [])
    if subject_sharp >= 0 and ratio < 0.6 and subject_sharp > 0.18:
        bg_blur = float(np.clip(1.0 - ratio, 0.0, 1.0))
        # 主体合焦是主要画质信号；背景虚化作为次要正向项（最多贡献 0.06）。
        adjusted_hf = float(np.clip(0.75 * subject_sharp + 0.25 * bg_blur, 0.0, 1.0))
        score = score - 0.30 * hf_score + 0.30 * adjusted_hf
        details["subject_sharpness"] = round(subject_sharp, 4)
        details["bg_sharpness"] = round(bg_sharp, 4)
        details["bg_blur_ratio"] = round(ratio, 4)
    return float(np.clip(score, 0.0, 1.0)), details


def _block_artifact(gray: np.ndarray) -> float:
    """检测 JPEG 8x8 块边界伪影强度（0~1，越小越好）。"""
    g = gray.astype(np.float64)
    if g.shape[0] < 24 or g.shape[1] < 24:
        return 0.0

    # dx 沿 x 方向求差 → 形状 (h, w-1)，列索引 = x % 8
    dx = np.abs(np.diff(g, axis=1))
    # dy 沿 y 方向求差 → 形状 (h-1, w)，行索引 = y % 8
    dy = np.abs(np.diff(g, axis=0))

    def _mean_at(idx: np.ndarray, target: int) -> float:
        """取「下标 % 8 == target」的那些行的均值。"""
        mask = idx % 8 == target
        if not mask.any():
            return 0.0
        return float(idx[mask].mean())

    # dx：列方向梯度，边界列 = x 为 8 的倍数 → 对应 dx 的最后一列索引
    col_idx = np.arange(dx.shape[1])
    row_idx = np.arange(dy.shape[0])

    boundary_cols = dx[:, col_idx % 8 == 7].mean() if (col_idx % 8 == 7).any() else 0.0
    inner_cols = dx[:, col_idx % 8 != 7].mean() if (col_idx % 8 != 7).any() else 0.0
    boundary_rows = dy[row_idx % 8 == 7, :].mean() if (row_idx % 8 == 7).any() else 0.0
    inner_rows = dy[row_idx % 8 != 7, :].mean() if (row_idx % 8 != 7).any() else 0.0

    inner = (inner_rows + inner_cols) / 2.0
    boundary = (boundary_rows + boundary_cols) / 2.0
    if inner < 1e-6:
        return 0.0
    ratio = boundary / inner
    # ratio ≈ 1 表示无块效应；> 1.15 说明有明显块边界
    return float(np.clip((ratio - 1.0) / 0.35, 0.0, 1.0))


# ---------------------------------------------------------------------------
# 构图
# ---------------------------------------------------------------------------
def compute_composition(
    gray: np.ndarray,
    subject: object | None = None,
) -> tuple[float, dict[str, float]]:
    """构图维度：主体位置 + 三分法 + 留白 + 地平线 + 平衡。

    ``subject`` 为可选的 :class:`~photocurator.scoring.subject.SubjectSignals`：

    - **有可靠人脸/主体中心时**（YuNet 或 U²-Net），直接用它算主体位置与
      三分法契合度，替换掉原来「Canny 边缘重心」的近似——人像的边缘分布
      都差不多，旧方法会把构图分挤在极窄区间，经批内分位放大成 0~100 假差异；
    - **无人脸/主体时**（风景、静物），回退到原来的边缘重心，行为完全不变。

    这样构图分对人像有真实区分力，同时不破坏无主体场景的既有逻辑。
    """
    h, w = gray.shape[:2]
    if h < 16 or w < 16:
        return 0.5, {}

    edges = cv2.Canny(gray, 50, 150)
    saliency = edges.astype(np.float64)
    total = saliency.sum()

    # 主体中心来源优先级：SubjectSignals（人脸/掩膜） > 边缘重心
    subject_center = getattr(subject, "subject_center", None) if subject is not None else None
    subject_source = getattr(subject, "backend", "") if subject is not None else ""
    has_reliable = subject_center is not None
    if has_reliable:
        cx, cy = float(subject_center[0]), float(subject_center[1])
    elif total < 1e-6:
        cy, cx = 0.5, 0.5
    else:
        ys, xs = np.nonzero(saliency)
        weights = saliency[ys, xs]
        cy = float((ys * weights).sum() / total) / h
        cx = float((xs * weights).sum() / total) / w

    # 1) 主体到最近三分点的距离
    dists = [math.hypot(cx - px, cy - py) for px, py in RULE_OF_THIRDS]
    subject_offset = min(dists)

    # 2) 三分区域边缘密度占比（有可靠主体时降低权重，避免边缘噪声主导）
    thirds_affinity = _thirds_affinity(edges)

    # 3) 留白比例：大面积低纹理区域占比
    blur = cv2.blur(gray, (9, 9))
    texture = cv2.absdiff(gray, blur)
    whitespace = float(np.count_nonzero(texture < 6) / texture.size)

    # 4) 地平线位置：找最强水平线的位置
    horizon_position = _horizon_score(edges, h)

    # 5) 视觉平衡：左右、上下重心对称度
    ys, xs = np.nonzero(saliency) if total > 1e-6 else (np.array([h // 2]), np.array([w // 2]))
    weights = saliency[ys, xs] if total > 1e-6 else np.ones(len(ys))
    if weights.sum() < 1e-6:
        balance = 0.5
    else:
        lx = float((xs[xs < w / 2] * weights[xs < w / 2]).sum() / weights.sum())
        balance = 1.0 - min(1.0, abs(lx - 0.25) * 4.0)  # 理想：重心在 1/4 或 3/4

    subject_score = float(np.clip(1.0 - subject_offset / 0.42, 0.0, 1.0))
    whitespace_score = float(np.clip(1.0 - abs(whitespace - 0.35) / 0.5, 0.0, 1.0))
    # 旧算子的完整分数：无人脸时直接用，有人脸时作为 base 混入新信号
    base_composition = (
        0.28 * subject_score
        + 0.22 * thirds_affinity
        + 0.18 * whitespace_score
        + 0.18 * horizon_position
        + 0.14 * balance
    )
    bg_detail = 0.0
    subject_scale = 0.0
    if has_reliable:
        # 人像构图（数据驱动：17 张人像 vs MiniMax-M3 构图分实测）：
        # - 主体到三分点距离相关性仅 +0.055（人像人脸位置都相似，三分法不适用）
        # - 背景边缘密度（排除人脸区域）单调映射相关性 +0.411 —— 最强信号
        # - 组合 0.6*base + 0.25*bg + 0.15*thirds → Pearson +0.440 / Spearman +0.475
        #   （旧算子仅 +0.288/+0.255），且 std 从 0.031 温和升到 0.043
        # 注意：背景密度必须**单调递增**，不要臆造「越乱越扣分」的倒U峰值。
        faces = getattr(subject, "faces", []) or []
        bg_detail, subject_scale = _portrait_composition_signals(gray, edges, faces)
        score = (
            0.60 * base_composition
            + 0.25 * bg_detail
            + 0.15 * thirds_affinity
        )
    else:
        score = base_composition
    details = {
        "subject_offset": subject_offset,
        "thirds_affinity": thirds_affinity,
        "whitespace": whitespace,
        "horizon_position": horizon_position,
        "balance": balance,
        "subject_source": subject_source or "edges",
        "bg_detail": bg_detail if has_reliable else 0.0,
        "subject_scale": subject_scale if has_reliable else 0.0,
    }
    return float(np.clip(score, 0.0, 1.0)), details


def _portrait_composition_signals(
    gray: np.ndarray,
    edges: np.ndarray,
    faces: list,
) -> tuple[float, float]:
    """人像构图的两路强信号（经 17 张人像 vs 大模型实测验证）。

    Returns:
        ``(bg_detail, subject_scale)``：
        - bg_detail：人脸框**之外**的边缘密度（0~1），**单调递增**。
          实测与 AI 构图分 Pearson +0.411，是人像构图最强信号：
          背景有适度细节/层次的照片得分更高，纯白墙/全虚化扣分。
        - subject_scale：主体占画面比例适宜度（0~1）。实测相关 +0.229；
          人像主体太小（远景）或过大（贴脸）都扣分，0.08~0.35 最佳。
          当前混合公式以 bg_detail 为主，subject_scale 仅作诊断保留。
    """
    h, w = gray.shape[:2]
    if not faces:
        # rembg 掩膜主体（无人脸框）：用全图边缘密度近似背景层次
        bg_detail = float(np.clip(edges.mean() / 255.0 / 0.06, 0.0, 1.0))
        return bg_detail, 0.7

    face = max(faces, key=lambda f: getattr(f, "area", 0.0))
    cx = float(getattr(face, "cx", 0.5))
    cy = float(getattr(face, "cy", 0.5))
    fw = float(getattr(face, "width", 0.2))
    fh = float(getattr(face, "height", 0.2))

    # 背景掩膜：挖掉人脸框（略放大 1.1 倍，避免边缘残留）
    mask = np.ones(edges.shape, dtype=bool)
    x0, x1 = int((cx - fw * 0.55) * w), int((cx + fw * 0.55) * w)
    y0, y1 = int((cy - fh * 0.55) * h), int((cy + fh * 0.55) * h)
    mask[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = False
    bg_pixels = int(mask.sum())
    if bg_pixels < 100:
        return 0.5, 0.5
    bg_density = float(edges[mask].sum() / 255.0 / bg_pixels)
    # 关键：**单调递增**映射。实测背景边缘密度与 AI 构图分 Pearson +0.411，
    # 密度 0.05 时封顶。不要臆造「越乱越扣分」的倒U峰值——那会让相关性
    # 从 +0.44 逆转成 -0.32（已实测踩坑）。
    bg_detail = float(np.clip(bg_density / 0.05, 0.0, 1.0))

    # 主体占比适宜度：0.08~0.35 最佳（人像半身/特写）
    area = float(getattr(face, "area", 0.1))
    if area < 0.08:
        subject_scale = float(np.clip(area / 0.08, 0.0, 1.0))
    elif area > 0.35:
        subject_scale = float(np.clip(1.0 - (area - 0.35) / 0.35, 0.0, 1.0))
    else:
        subject_scale = 1.0
    return bg_detail, subject_scale


def _thirds_affinity(edges: np.ndarray) -> float:
    """三分线附近（±8% 带宽）的边缘密度占比。"""
    h, w = edges.shape[:2]
    if h < 16 or w < 16:
        return 0.5
    band = max(2, int(min(h, w) * 0.08))
    mask = np.zeros_like(edges, dtype=bool)
    for frac in (1 / 3, 2 / 3):
        y = int(h * frac)
        x = int(w * frac)
        mask[max(0, y - band):y + band, :] = True
        mask[:, max(0, x - band):x + band] = True
    total = np.count_nonzero(edges)
    if total < 1e-6:
        return 0.5
    return float(np.count_nonzero(edges & mask) / total)


def _horizon_score(edges: np.ndarray, h: int) -> float:
    """地平线位置契合度（落在上/下三分线附近最佳）。"""
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 1800.0, threshold=60,
        minLineLength=max(40, edges.shape[1] // 3), maxLineGap=6,
    )
    if lines is None:
        return 0.6  # 没有地平线不算错
    ys: list[float] = []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        dx, dy = float(x2 - x1), float(y2 - y1)
        if abs(dy) > abs(dx) * 0.15:
            continue  # 只看接近水平的线
        ys.append((y1 + y2) / 2.0 / h)
    if not ys:
        return 0.6
    pos = float(np.median(ys))
    dist = min(abs(pos - t) for t in HORIZON_IDEAL)
    return float(np.clip(1.0 - dist / 0.33, 0.0, 1.0))


# ---------------------------------------------------------------------------
# 美学
# ---------------------------------------------------------------------------
def compute_aesthetic(rgb: np.ndarray, gray: np.ndarray) -> tuple[float, dict[str, float]]:
    """美学维度：色彩和谐 + 饱和度适宜 + 明暗层次 + 反差 + 复杂度。"""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hue = hsv[:, :, 0].astype(np.float64)
    sat = hsv[:, :, 1].astype(np.float64) / 255.0

    # 1) 色彩和谐度：色相分布的归一化熵（越集中越和谐）
    hist = cv2.calcHist([hsv], [0], None, [32], [0, 180]).flatten()
    total = hist.sum()
    if total < 1e-6:
        harmony = 0.5
    else:
        p = hist / total
        p = p[p > 0]
        entropy = float(-(p * np.log2(p)).sum())
        harmony = float(np.clip(1.0 - entropy / math.log2(32), 0.0, 1.0))

    # 2) 饱和度适宜度：太低=平淡，太高=廉价，0.35~0.55 最佳
    mean_sat = float(sat.mean())
    vibrancy = float(np.clip(1.0 - abs(mean_sat - 0.45) / 0.45, 0.0, 1.0))

    # 3) 明暗层次：P5~P95 的跨度
    p5, p95 = np.percentile(gray, [5, 95])
    tonal_range = float(np.clip((p95 - p5) / 200.0, 0.0, 1.0))

    # 4) 反差（RMS contrast）
    contrast = float(np.clip(np.std(gray.astype(np.float64)) / 60.0, 0.0, 1.0))

    # 5) 视觉复杂度：边缘密度的适宜度（过少=空洞，过多=杂乱）
    edges = cv2.Canny(gray, 50, 150)
    density = float(np.count_nonzero(edges) / edges.size)
    complexity = float(np.clip(1.0 - abs(density - 0.045) / 0.045, 0.0, 1.0))

    score = (
        0.26 * harmony
        + 0.18 * vibrancy
        + 0.22 * tonal_range
        + 0.20 * contrast
        + 0.14 * complexity
    )
    details = {
        "color_harmony": harmony,
        "color_vibrancy": vibrancy,
        "tonal_range": tonal_range,
        "contrast": contrast,
        "complexity": complexity,
    }
    return float(np.clip(score, 0.0, 1.0)), details


# ---------------------------------------------------------------------------
# 组合入口
# ---------------------------------------------------------------------------
def analyze_dimensions(img, subject: object | None = None) -> DimensionMetrics:
    """对单张 PIL 图像计算画质 / 构图 / 美学三个维度。

    ``subject`` 为可选的 :class:`SubjectSignals`，提供 YuNet/U²-Net 的主体
    中心与睁眼度；未传时构图回退到边缘重心（保持旧行为）。
    """
    gray = _to_gray_array(img)
    rgb = _to_rgb_array(img)

    faces = getattr(subject, "faces", []) or [] if subject is not None else []
    perceptual, p_details = compute_perceptual(gray, faces=faces)
    composition, c_details = compute_composition(gray, subject=subject)
    aesthetic, a_details = compute_aesthetic(rgb, gray)

    eye_openness = getattr(subject, "min_eye_openness", 1.0) if subject is not None else 1.0

    return DimensionMetrics(
        perceptual=perceptual,
        composition=composition,
        aesthetic=aesthetic,
        eye_openness=float(eye_openness),
        **p_details, **c_details, **a_details,
    )
