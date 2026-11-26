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
    perceptual: float = 0.0           # 0~1 汇总

    # 构图
    subject_offset: float = 0.0       # 主体重心到最近三分点的距离（0~1，越小越好）
    thirds_affinity: float = 0.0      # 三分区域边缘密度占比
    whitespace: float = 0.0          # 留白比例
    horizon_position: float = 0.0     # 地平线位置契合度
    balance: float = 0.0             # 左右/上下视觉平衡
    composition: float = 0.0         # 0~1 汇总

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
            "subject_offset": self.subject_offset,
            "thirds_affinity": self.thirds_affinity,
            "whitespace": self.whitespace,
            "horizon_position": self.horizon_position,
            "balance": self.balance,
            "color_harmony": self.color_harmony,
            "color_vibrancy": self.color_vibrancy,
            "tonal_range": self.tonal_range,
            "contrast": self.contrast,
            "complexity": self.complexity,
        }


# ---------------------------------------------------------------------------
# 画质
# ---------------------------------------------------------------------------
def compute_perceptual(gray: np.ndarray) -> tuple[float, dict[str, float]]:
    """画质维度：高频保留 + 局部对比度 + 细节密度 - 块效应。"""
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
    score = (
        0.30 * float(np.clip(high_freq_ratio * 2.2, 0.0, 1.0))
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
def compute_composition(gray: np.ndarray) -> tuple[float, dict[str, float]]:
    """构图维度：主体位置 + 三分法 + 留白 + 地平线 + 平衡。"""
    h, w = gray.shape[:2]
    if h < 16 or w < 16:
        return 0.5, {}

    # 1) 显著性重心：局部对比度加权的重心（近似视觉注意力中心）
    edges = cv2.Canny(gray, 50, 150)
    saliency = edges.astype(np.float64)
    total = saliency.sum()
    if total < 1e-6:
        # 无边缘 → 均匀分布，用画面中心
        cy, cx = 0.5, 0.5
    else:
        ys, xs = np.nonzero(saliency)
        weights = saliency[ys, xs]
        cy = float((ys * weights).sum() / total) / h
        cx = float((xs * weights).sum() / total) / w

    # 2) 主体到最近三分点的距离
    dists = [math.hypot(cx - px, cy - py) for px, py in RULE_OF_THIRDS]
    subject_offset = min(dists)

    # 3) 三分区域边缘密度占比
    thirds_affinity = _thirds_affinity(edges)

    # 4) 留白比例：大面积低纹理区域占比
    blur = cv2.blur(gray, (9, 9))
    texture = cv2.absdiff(gray, blur)
    whitespace = float(np.count_nonzero(texture < 6) / texture.size)

    # 5) 地平线位置：找最强水平线的位置
    horizon_position = _horizon_score(edges, h)

    # 6) 视觉平衡：左右、上下重心对称度
    ys, xs = np.nonzero(saliency) if total > 1e-6 else (np.array([h // 2]), np.array([w // 2]))
    weights = saliency[ys, xs] if total > 1e-6 else np.ones(len(ys))
    if weights.sum() < 1e-6:
        balance = 0.5
    else:
        lx = float((xs[xs < w / 2] * weights[xs < w / 2]).sum() / weights.sum())
        balance = 1.0 - min(1.0, abs(lx - 0.25) * 4.0)  # 理想：重心在 1/4 或 3/4

    score = (
        0.28 * float(np.clip(1.0 - subject_offset / 0.42, 0.0, 1.0))
        + 0.22 * thirds_affinity
        + 0.18 * float(np.clip(1.0 - abs(whitespace - 0.35) / 0.5, 0.0, 1.0))
        + 0.18 * horizon_position
        + 0.14 * balance
    )
    details = {
        "subject_offset": subject_offset,
        "thirds_affinity": thirds_affinity,
        "whitespace": whitespace,
        "horizon_position": horizon_position,
        "balance": balance,
    }
    return float(np.clip(score, 0.0, 1.0)), details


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
def analyze_dimensions(img) -> DimensionMetrics:
    """对单张 PIL 图像计算画质 / 构图 / 美学三个维度。"""
    gray = _to_gray_array(img)
    rgb = _to_rgb_array(img)

    perceptual, p_details = compute_perceptual(gray)
    composition, c_details = compute_composition(gray)
    aesthetic, a_details = compute_aesthetic(rgb, gray)

    return DimensionMetrics(
        perceptual=perceptual,
        composition=composition,
        aesthetic=aesthetic,
        **p_details, **c_details, **a_details,
    )
