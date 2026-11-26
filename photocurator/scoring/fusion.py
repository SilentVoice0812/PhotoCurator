"""L3 融合层：归一化 → 批内分位数 → 分类权重融合 → 总分 0~100。

**为什么用批内分位数而不是绝对阈值**：
美学类模型在不同题材上的分数分布漂移明显（一张阴天的城市街拍和一张日出风景，
nima 分数可能完全不可比）。同一批次内部的相对排序远比跨批绝对分可靠。
所以流程是：模型原始分 → 按 score_range 归一到 0~1 → 批内分位数映射 → 权重融合。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .templates import DIMENSIONS, TEMPLATE_VERSION, get_template, mix_weights, primary_category


def percentile_rank(values: Sequence[float]) -> np.ndarray:
    """把一批原始值映射到 0~1 的分位数排名。

    使用 ``rankdata`` 的平均秩处理并列值；全部相同时返回 0.5，避免除零。
    """
    arr = np.asarray(values, dtype=np.float64)
    n = arr.size
    if n == 0:
        return arr
    if n == 1:
        return np.array([0.5])
    order = arr.argsort()
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = np.arange(1, n + 1, dtype=np.float64)
    # 处理并列：相同值取平均秩
    _, inverse, counts = np.unique(arr, return_inverse=True, return_counts=True)
    sums = np.zeros(counts.size, dtype=np.float64)
    np.add.at(sums, inverse, ranks)
    ranks = (sums / counts)[inverse]
    return (ranks - 1) / (n - 1)


def normalize_metric(
    raw: float | None,
    score_min: float | None = None,
    score_max: float | None = None,
    lower_better: bool = False,
) -> float | None:
    """按模型声明的量纲把原始分归一到 0~1。

    ``lower_better=True``（如 brisque/niqe 越小越好）会做反向映射。
    """
    if raw is None:
        return None
    if score_min is None or score_max is None or abs(score_max - score_min) < 1e-12:
        return None
    v = (raw - score_min) / (score_max - score_min)
    v = float(np.clip(v, 0.0, 1.0))
    return 1.0 - v if lower_better else v


@dataclass(slots=True)
class DimensionInput:
    """单个维度的输入分（已归一到 0~1）。"""

    technical: float = 0.0
    perceptual: float = 0.0
    composition: float = 0.0
    aesthetic: float = 0.0
    #: 原始子项，用于生成扣分原因
    sub_scores: dict[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class FusedScore:
    """融合结果。"""

    total: float
    dims: dict[str, float]
    category: str
    weights: dict[str, float]
    reasons: list[str] = field(default_factory=list)
    percentile: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        return {
            "total": round(self.total, 2),
            "dims": {k: round(v, 4) for k, v in self.dims.items()},
            "category": self.category,
            "weights": {k: round(v, 4) for k, v in self.weights.items()},
            "reasons": self.reasons,
            "percentile": {k: round(v, 4) for k, v in self.percentile.items()},
        }


class BatchNormalizer:
    """批内分位数归一化器。

    流程：对每个 metric，收集本批次所有照片的归一分 → 计算分位数 →
    每张照片的该 metric 分位值即为其「批内相对表现」。

    使用示例::

        norm = BatchNormalizer()
        norm.fit({"sharpness": [...], "aesthetic": [...]})
        p = norm.transform({"sharpness": 0.42, "aesthetic": 0.71})
    """

    def __init__(self) -> None:
        #: metric -> 排序后的原始值数组
        self._values: dict[str, np.ndarray] = {}
        #: metric -> 与 _values 一一对应的分位数数组
        self._ranks: dict[str, np.ndarray] = {}
        self._fit = False

    def fit(self, values_by_metric: dict[str, Sequence[float]]) -> "BatchNormalizer":
        """用本批次的原始归一分拟合分位数表。"""
        self._values = {}
        self._ranks = {}
        for metric, vals in values_by_metric.items():
            arr = np.asarray([v for v in vals if v is not None], dtype=np.float64)
            if arr.size == 0:
                continue
            ranks = percentile_rank(arr)
            # 按原始值升序排列，ranks 同步重排，得到可二分查找的表
            order = np.argsort(arr, kind="stable")
            self._values[metric] = arr[order]
            self._ranks[metric] = ranks[order]
        self._fit = True
        return self

    @property
    def is_fitted(self) -> bool:
        return self._fit

    def transform(self, values_by_metric: dict[str, float]) -> dict[str, float]:
        """把原始归一分映射为批内分位数（0~1）。"""
        out: dict[str, float] = {}
        for metric, raw in values_by_metric.items():
            vals = self._values.get(metric)
            if vals is None or vals.size == 0:
                out[metric] = 0.5
                continue
            if vals.size == 1:
                out[metric] = 0.5
                continue
            ranks = self._ranks[metric]
            pos = int(np.searchsorted(vals, raw, side="left"))
            lo = max(0, min(pos, vals.size - 1))
            hi = max(0, min(pos + 1, vals.size - 1))
            if lo == hi:
                out[metric] = float(ranks[lo])
            else:
                # 线性插值：raw 落在 (vals[lo], vals[hi]] 区间
                span = float(vals[hi] - vals[lo])
                t = 0.0 if span < 1e-12 else (raw - float(vals[lo])) / span
                t = float(np.clip(t, 0.0, 1.0))
                out[metric] = float(ranks[lo] + t * (ranks[hi] - ranks[lo]))
        return out

    def percentile_of(self, metric: str, raw: float) -> float:
        """单个指标的分位数（用于给建议提供上下文）。"""
        return self.transform({metric: raw}).get(metric, 0.5)


def fuse(
    dimension_inputs: Sequence[DimensionInput],
    categories: Sequence[list[tuple[str, float]]],
    technical_weight: float = 0.30,
    perceptual_weight: float = 0.20,
    composition_weight: float = 0.25,
    aesthetic_weight: float = 0.25,
    category_threshold: float = 0.0,
) -> list[FusedScore]:
    """按类别权重模板融合一批照片的总分。

    每个维度的权重来自**该照片自己类别**的模板（多标签时混合），因此
    「不同类别的照片不可直接比绝对分」是设计预期 —— 但批内分位数已经在
    维度层面做了统一，所以横向比较仍然可用。
    """
    results: list[FusedScore] = []
    for dim_in, cats in zip(dimension_inputs, categories, strict=False):
        weights = mix_weights(cats)
        tpl = get_template(primary_category(cats, category_threshold))
        dims = {
            "technical": dim_in.technical,
            "perceptual": dim_in.perceptual,
            "composition": dim_in.composition,
            "aesthetic": dim_in.aesthetic,
        }
        base = sum(dims[d] * weights.get(d, 0.0) for d in DIMENSIONS)
        total = float(np.clip(base * 100.0, 0.0, 100.0))
        results.append(FusedScore(
            total=total,
            dims=dims,
            category=primary_category(cats, category_threshold),
            weights=weights,
            reasons=build_reasons(dim_in, tpl),
        ))
    return results


def build_reasons(dim_in: DimensionInput, tpl) -> list[str]:
    """根据子项得分生成「扣分原因」文本（可解释性的核心）。"""
    reasons: list[str] = []
    subs = dim_in.sub_scores
    if not subs:
        return reasons

    # 按子项得分从低到高，取前 2 个作为主要扣分点
    ordered = sorted(subs.items(), key=lambda kv: kv[1])
    labels = {
        "sharpness": "合焦/清晰度",
        "exposure": "曝光",
        "noise": "噪声",
        "white_balance": "白平衡",
        "level": "水平线",
        "perceptual": "整体感知质量",
        "composition": "构图",
        "aesthetic": "美学",
    }
    for name, value in ordered[:2]:
        if value >= 0.6:
            continue
        reason = labels.get(name, name)
        if name == "sharpness":
            reasons.append(f"{reason}偏弱（{value * 100:.0f}/100），疑似轻微脱焦或运动模糊")
        elif name == "exposure":
            reasons.append(f"{reason}偏离（{value * 100:.0f}/100），存在过曝或欠曝")
        elif name == "noise":
            reasons.append(f"{reason}偏重（{value * 100:.0f}/100），高 ISO 或暗光拍摄")
        elif name == "white_balance":
            reasons.append(f"{reason}有偏差（{value * 100:.0f}/100），三通道均值失衡")
        elif name == "level":
            reasons.append(f"{reason}不水平（{value * 100:.0f}/100），需旋转校正")
        else:
            reasons.append(f"{reason}低于均值（{value * 100:.0f}/100）")

    if not reasons:
        reasons.append("各技术子项均在批内中上水平，未检出明显缺陷")
    return reasons


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman 秩相关系数（用于与人工排序做回归对比）。"""
    ra = percentile_rank(list(a))
    rb = percentile_rank(list(b))
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])
