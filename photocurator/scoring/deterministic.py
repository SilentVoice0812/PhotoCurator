"""L1 确定性算法层：5 个可解释算子 + 模板化后期建议。

为什么用确定性算法而不是模型：
- **可解释**：能直接告诉用户「合焦分数低是因为 Laplacian 方差只有批内 12 分位」，
  而模型只给一个黑盒数字。
- **快**：单张 < 100 ms，全量扫描不受模型体积拖累。
- **零依赖**：不需要下载权重，离线可用。

五个算子对应技术维度的五个子项：

===========  ====================================  ==========================
算子          含义                                  输出量纲
===========  ====================================  ==========================
sharpness     合焦/清晰度（Laplacian 方差 + 边缘密度）  0~1（越大越锐）
exposure      曝光准确度（高光/欠曝占比 + 中灰偏离）   0~1（1 为准确）
noise         噪声水平（高频能量估计）                0~1（越大越干净）
white_balance 白平衡/色偏（灰世界假设偏离度）         0~1（1 为中性）
level         水平线倾斜（Hough 直线角度）            0~1（1 为水平）
===========  ====================================  ==========================
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

# 算子版本号：变更算法时递增，缓存自动失效
ALGO_VERSION = "L1-v1"

#: 评分时统一采样到的工作尺寸（长边），保证不同分辨率照片的指标可比
WORK_EDGE = 1024


@dataclass(slots=True)
class DeterministicMetrics:
    """确定性算法的原始输出（未归一化到 0~100）。"""

    sharpness: float = 0.0        # 0~1 越大越锐
    exposure: float = 0.0         # 0~1 1 为曝光准确
    noise: float = 0.0            # 0~1 越大越干净
    white_balance: float = 0.0    # 0~1 1 为中性
    level: float = 0.0            # 0~1 1 为水平
    exposure_bias_ev: float = 0.0  # 建议曝光补偿（EV）
    tilt_degrees: float = 0.0      # 倾斜角度
    highlight_ratio: float = 0.0   # 过曝像素占比
    shadow_ratio: float = 0.0      # 欠曝像素占比
    color_cast: float = 0.0        # 色偏强度（0~1）
    focus_score: float = 0.0       # 拉普拉斯方差原值（诊断用）
    mean_luma: float = 0.0         # 平均亮度 0~255

    def as_dict(self) -> dict[str, float]:
        return {
            "sharpness": self.sharpness,
            "exposure": self.exposure,
            "noise": self.noise,
            "white_balance": self.white_balance,
            "level": self.level,
            "exposure_bias_ev": self.exposure_bias_ev,
            "tilt_degrees": self.tilt_degrees,
            "highlight_ratio": self.highlight_ratio,
            "shadow_ratio": self.shadow_ratio,
            "color_cast": self.color_cast,
            "focus_score": self.focus_score,
            "mean_luma": self.mean_luma,
        }


def _to_gray_array(img: Image.Image, edge: int = WORK_EDGE) -> np.ndarray:
    """PIL → 灰度 numpy 数组，限制长边以保证跨分辨率可比。"""
    work = img.convert("RGB")
    work.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    arr = np.asarray(work, dtype=np.uint8)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    return gray


def _to_rgb_array(img: Image.Image, edge: int = WORK_EDGE) -> np.ndarray:
    work = img.convert("RGB")
    work.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    return np.asarray(work, dtype=np.uint8)


# ---------------------------------------------------------------------------
# 算子 1：合焦 / 清晰度
# ---------------------------------------------------------------------------
def compute_sharpness(gray: np.ndarray) -> tuple[float, float]:
    """Laplacian 方差 + 边缘密度。

    返回 ``(sharpness_0_1, laplacian_variance)``。

    - Laplacian 方差是经典的对焦度量（模糊会显著降低它）。
    - 边缘密度（Canny 非零比例）过低说明整体缺乏纹理或完全虚化，
      纯靠 Laplacian 容易把「平坦天空」误判为模糊，因此用两者取加权。
    """
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    variance = float(np.var(lap))
    # 经验映射：方差 0~800 映射到 0~1（log 压缩，避免过曝噪点主导）
    sharpness = float(np.clip(math.log1p(variance) / math.log1p(800.0), 0.0, 1.0))

    edges = cv2.Canny(gray, 60, 160)
    edge_density = float(np.count_nonzero(edges)) / max(1, edges.size)
    # 边缘密度过低（<2%）时降低置信，避免平坦图得高分
    density_penalty = float(np.clip(edge_density / 0.02, 0.0, 1.0))
    sharpness = float(np.clip(sharpness * (0.35 + 0.65 * density_penalty), 0.0, 1.0))
    return sharpness, variance


# ---------------------------------------------------------------------------
# 算子 2：曝光准确度
# ---------------------------------------------------------------------------
def compute_exposure(gray: np.ndarray) -> tuple[float, float, float, float, float]:
    """返回 ``(exposure_score, bias_ev, highlight_ratio, shadow_ratio, mean_luma)``。

    思路：
    - 用直方图统计接近全白（>=250）与接近全黑（<=5）的像素占比作为过曝/欠曝比例。
    - 用平均亮度相对「理想中灰 128」的偏离折算成 EV 补偿建议。
    - 分数 = 1 - 惩罚（过曝比欠曝惩罚更重，因为高光不可逆）。
    """
    total = gray.size
    highlight_ratio = float(np.count_nonzero(gray >= 250)) / total
    # 暗部阈值取 12 而非 5：JPEG 有损压缩会把暗部噪点抬到 10 左右，
    # 阈值太低会把正常暗调照片误判为欠曝。
    shadow_ratio = float(np.count_nonzero(gray <= 12)) / total
    mean_luma = float(np.mean(gray))

    # EV 偏差：EV = log2(mean / 128)
    if mean_luma > 1:
        bias_ev = float(math.log2(mean_luma / 128.0))
    else:
        bias_ev = -6.0
    bias_ev = float(np.clip(bias_ev, -6.0, 6.0))

    # 惩罚项：高光裁切权重 2.0，暗部权重 1.0，亮度偏离权重 0.35
    penalty = (
        2.0 * min(highlight_ratio / 0.05, 1.0)
        + 1.0 * min(shadow_ratio / 0.20, 1.0)
        + 0.35 * min(abs(bias_ev) / 2.0, 1.0)
    )
    score = float(np.clip(1.0 - penalty / 3.35, 0.0, 1.0))
    return score, bias_ev, highlight_ratio, shadow_ratio, mean_luma


# ---------------------------------------------------------------------------
# 算子 3：噪声
# ---------------------------------------------------------------------------
def compute_noise(gray: np.ndarray) -> float:
    """估计噪声水平，返回 0~1（**越大越干净**）。

    采用平坦区噪声估计（flat-field MAD）——这是图像质量评估的常规做法：

    * 把图切成 32x32 块，每块用 ``中值滤波残差的 MAD`` 估一个噪声 sigma；
    * **只在平坦块（局部活动度最低的一批）上取样**：平坦区几乎没有真实纹理，
      残差主要来自传感器/压缩噪声，是噪声最干净的观测窗口；
    * 硬边缘与强纹理块被排除，避免把细节误当成噪声。

    为什么不再用「整体活动度 detail_factor」惩罚低纹理图（历史 bug）：
    人像的大面积柔和肤色、虚化背景本身纹理就少，但那不是噪声。旧实现把
    「纹理少」当成「噪声不可信」，用 detail_factor 把这类图的噪声分硬砍到
    0.25，于是干净的人像被大量误判为「噪声偏重」，甚至出现「加噪后分数反而
    上升」的颠倒现象。噪声分只应衡量画面有多干净，与纹理多少无关。

    参数 ``sigma`` 的经验尺度：JPEG 压缩噪声 sigma≈1~3，明显颗粒 sigma>5。
    """
    h, w = gray.shape[:2]
    block = 32
    sigmas: list[float] = []
    activities: list[float] = []

    for y in range(0, max(1, h - block + 1), block):
        for x in range(0, max(1, w - block + 1), block):
            tile = gray[y:y + block, x:x + block]
            if tile.shape[0] < 8 or tile.shape[1] < 8:
                continue
            resid = tile.astype(np.float32) - cv2.medianBlur(tile, 3).astype(np.float32)
            mad = float(np.median(np.abs(resid - np.median(resid))))
            sigma = mad * 1.4826
            lap_var = float(np.var(cv2.Laplacian(tile, cv2.CV_64F)))
            sigmas.append(sigma)
            activities.append(lap_var)

    if not sigmas:
        return 1.0

    sig = np.array(sigmas)
    act = np.array(activities)

    # 平坦区 = 活动度最低的 35% 块：这里残差以噪声为主，纹理最少
    flat_thresh = float(np.percentile(act, 35))
    flat_sig = sig[act <= flat_thresh]
    if flat_sig.size >= 3:
        sigma = float(np.median(flat_sig))
        confidence = 1.0
    else:
        # 极端情况（如全图都是强纹理）：退回全图中位数并打折
        sigma = float(np.median(sig))
        confidence = 0.5

    # sigma 0 → 1.0（极干净），sigma≥10 → 0.0（噪声严重）
    score = float(np.clip(1.0 - sigma / 10.0, 0.0, 1.0))
    return float(np.clip(score * (0.7 + 0.3 * confidence), 0.0, 1.0))


# ---------------------------------------------------------------------------
# 算子 4：白平衡 / 色偏
# ---------------------------------------------------------------------------
def compute_white_balance(rgb: np.ndarray) -> tuple[float, float]:
    """灰世界假设下的色偏强度，返回 ``(score_0_1, cast_0_1)``。

    灰世界假设：中性场景三通道均值应相等。
    偏离越大，色偏越强（可能是白平衡不准，也可能是场景本身偏色，
    因此这里只作为**弱信号**，权重在融合层被压低）。
    """
    means = rgb.reshape(-1, 3).mean(axis=0)
    total = float(means.sum())
    if total <= 1e-6:
        return 1.0, 0.0
    ratios = means / total
    # 偏离中性 (1/3, 1/3, 1/3) 的平均绝对偏差
    cast = float(np.mean(np.abs(ratios - 1.0 / 3.0)) * 3.0)
    cast = float(np.clip(cast, 0.0, 1.0))
    score = float(np.clip(1.0 - cast * 2.2, 0.0, 1.0))
    return score, cast


# ---------------------------------------------------------------------------
# 算子 5：水平线 / 倾斜
# ---------------------------------------------------------------------------
def compute_level(gray: np.ndarray) -> tuple[float, float]:
    """检测明显倾斜的水平线，返回 ``(score_0_1, tilt_degrees)``。

    用 Canny + 霍夫直线找接近水平的长直线（建筑/地平线/海平面）。
    找不到地平线时给满分（很多照片本身没有参考线）。
    """
    edges = cv2.Canny(gray, 80, 200)
    h, w = gray.shape[:2]
    min_len = max(40, int(w * 0.25))
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 1800.0, threshold=60,
        minLineLength=min_len, maxLineGap=8,
    )
    if lines is None:
        return 1.0, 0.0

    angles: list[float] = []
    weights: list[float] = []
    # HoughLinesP 返回 (N,1,4)，但只有一条线时 OpenCV 会退化成 (N,4)
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        dx, dy = float(x2 - x1), float(y2 - y1)
        length = math.hypot(dx, dy)
        if length < 1e-6:
            continue
        ang = math.degrees(math.atan2(dy, dx))
        # 归一到 [-90, 90)，只看接近水平的线（|ang| < 30°）
        if ang >= 90:
            ang -= 180
        elif ang < -90:
            ang += 180
        if abs(ang) > 30:
            continue
        angles.append(ang)
        weights.append(length)

    if not angles:
        return 1.0, 0.0

    w = np.array(weights, dtype=np.float64)
    a = np.array(angles, dtype=np.float64)
    # 用中位数比均值更稳健（少数错误直线不主导结果）
    tilt = float(np.median(a))
    # 0° 得满分，5° 扣一半，15° 归零
    score = float(np.clip(1.0 - abs(tilt) / 15.0, 0.0, 1.0))
    _ = w
    return score, tilt


# ---------------------------------------------------------------------------
# 组合入口
# ---------------------------------------------------------------------------
def analyze_image(img: Image.Image) -> DeterministicMetrics:
    """对单张 PIL 图像跑全部 5 个算子。"""
    gray = _to_gray_array(img)
    rgb = _to_rgb_array(img)

    sharpness, focus_score = compute_sharpness(gray)
    exposure, bias_ev, hl, sh, mean_luma = compute_exposure(gray)
    noise = compute_noise(gray)
    wb, cast = compute_white_balance(rgb)
    level, tilt = compute_level(gray)

    return DeterministicMetrics(
        sharpness=sharpness,
        exposure=exposure,
        noise=noise,
        white_balance=wb,
        level=level,
        exposure_bias_ev=bias_ev,
        tilt_degrees=tilt,
        highlight_ratio=hl,
        shadow_ratio=sh,
        color_cast=cast,
        focus_score=focus_score,
        mean_luma=mean_luma,
    )


def analyze_path(path: Path | str) -> DeterministicMetrics:
    """打开文件并跑全部算子。"""
    # 局部导入，避免 scoring <-> pipeline 的循环依赖
    from ..pipeline.scanner import open_image

    img = open_image(Path(path))
    try:
        return analyze_image(img)
    finally:
        img.close()


# ---------------------------------------------------------------------------
# 模板化后期建议（离线兜底，不依赖大模型）
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class PostSuggestion:
    """一条参数级后期建议。"""

    tool: str
    param: str
    value: str
    reason: str
    priority: int = 2  # 1 高 / 2 中 / 3 低

    def as_dict(self) -> dict[str, object]:
        return {
            "tool": self.tool,
            "param": self.param,
            "value": self.value,
            "reason": self.reason,
            "priority": self.priority,
        }


def template_suggestions(
    metrics: DeterministicMetrics,
    sharpness_percentile: float = 0.5,
    noise_percentile: float = 0.5,
) -> list[PostSuggestion]:
    """由 L1 数值直接映射出参数级后期建议（对齐 Lightroom 语义）。

    ``sharpness_percentile`` / ``noise_percentile`` 为该指标在**本批次内**的分位数，
    因为「绝对 Laplacian 值」跨题材不可比，批内相对位置才有意义。
    """
    out: list[PostSuggestion] = []

    # 曝光
    if metrics.highlight_ratio > 0.01:
        out.append(PostSuggestion(
            tool="Lightroom", param="高光", value=f"-{min(80, int(metrics.highlight_ratio * 2000))}",
            reason=f"高光溢出像素占 {metrics.highlight_ratio * 100:.1f}%，高光细节已丢失",
            priority=1,
        ))
    if metrics.exposure_bias_ev < -0.4:
        ev = round(max(-2.0, metrics.exposure_bias_ev), 1)
        out.append(PostSuggestion(
            tool="Lightroom", param="曝光", value=f"{ev:+}EV",
            reason=f"整体偏暗（平均亮度 {metrics.mean_luma:.0f}/255），建议提亮并同步提阴影",
            priority=1,
        ))
    elif metrics.exposure_bias_ev > 0.5:
        ev = round(min(2.0, metrics.exposure_bias_ev), 1)
        out.append(PostSuggestion(
            tool="Lightroom", param="曝光", value=f"{ev:+}EV",
            reason=f"整体偏亮（平均亮度 {metrics.mean_luma:.0f}/255）",
            priority=2,
        ))
    if metrics.shadow_ratio > 0.08:
        out.append(PostSuggestion(
            tool="Lightroom", param="阴影", value=f"+{min(60, int(metrics.shadow_ratio * 400))}",
            reason=f"暗部死黑像素占 {metrics.shadow_ratio * 100:.1f}%",
            priority=2,
        ))

    # 锐度
    if sharpness_percentile < 0.2:
        out.append(PostSuggestion(
            tool="Lightroom", param="清晰度", value="+15 ~ +25",
            reason=f"合焦指标处于本批次后 20%（Laplacian 方差 {metrics.focus_score:.0f}），疑似轻微脱焦",
            priority=1,
        ))
    elif sharpness_percentile < 0.4:
        out.append(PostSuggestion(
            tool="Lightroom", param="清晰度", value="+8 ~ +12",
            reason="合焦指标偏弱，可轻度锐化提升观感",
            priority=3,
        ))

    # 噪声（仅按批内相对位置给建议，不臆测成因）
    if noise_percentile < 0.25:
        out.append(PostSuggestion(
            tool="Lightroom", param="降噪", value="10 ~ 20（亮度）",
            reason="噪声控制处于本批次后 25%，如需更干净可适当降噪",
            priority=2,
        ))

    # 色偏
    if metrics.color_cast > 0.06:
        direction = "偏暖" if metrics.color_cast > 0 else ""
        out.append(PostSuggestion(
            tool="Lightroom", param="色温", value="±300K（向冷/暖回调）",
            reason=f"三通道均值失衡 {metrics.color_cast * 100:.1f}%，疑似白平衡偏差（{direction}）",
            priority=2,
        ))

    # 倾斜
    if abs(metrics.tilt_degrees) > 1.5:
        rot = round(-metrics.tilt_degrees, 1)
        out.append(PostSuggestion(
            tool="Lightroom", param="旋转", value=f"{rot:+}°",
            reason=f"检测到水平线倾斜 {metrics.tilt_degrees:+.1f}°",
            priority=2,
        ))

    out.sort(key=lambda s: s.priority)
    return out


#: 把 5 个算子聚合成「技术维度」单分（0~1）。这里用等权，批内分位数处理在融合层。
def technical_subscores(m: DeterministicMetrics) -> dict[str, float]:
    """技术维度的子项得分。"""
    return {
        "sharpness": m.sharpness,
        "exposure": m.exposure,
        "noise": m.noise,
        "white_balance": m.white_balance,
        "level": m.level,
    }
