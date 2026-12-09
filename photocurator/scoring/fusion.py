"""L3 融合层：归一化 → 分数映射 → 分类权重融合 → 总分 0~100。

默认使用**绝对分**：每个指标按自身声明的 score_range 归一到 0~1 后直接作为
质量分，不依赖批次成员。因此同一张照片在任何批次、任何时间重新评分都得到
相同分数，不会「变来变去」。

可选 ``percentile`` 模式保留旧的批内分位映射：适合比较同一批照片的相对好坏，
但批次成员一变，所有人的分数都会重排。一般用户不需要开启。
"""

from __future__ import annotations

import math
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


class AbsoluteNormalizer:
    """绝对分归一化器：归一分直接作为质量分，不依赖批次成员。

    与 :class:`BatchNormalizer` 接口完全一致（``fit`` / ``transform`` /
    ``percentile_of``），因此可以就地替换。``fit`` 是空操作——绝对分没有
    「一批照片」的概念，单张照片、100 张照片或隔天重评，同一指标的分数
    都只由它自身的归一分决定。

    注意 ``percentile_of`` 这个名字是历史接口残留，在绝对分模式下它返回的
    是绝对归一分（0~1），不是统计分位。
    """

    def fit(self, values_by_metric: dict[str, Sequence[float]]) -> "AbsoluteNormalizer":
        return self

    @property
    def is_fitted(self) -> bool:
        return True

    def transform(self, values_by_metric: dict[str, float]) -> dict[str, float]:
        out: dict[str, float] = {}
        for metric, raw in values_by_metric.items():
            if raw is None:
                out[metric] = 0.5
                continue
            try:
                out[metric] = float(np.clip(float(raw), 0.0, 1.0))
            except (TypeError, ValueError):
                out[metric] = 0.5
        return out

    def percentile_of(self, metric: str, raw: float) -> float:
        return self.transform({metric: raw}).get(metric, 0.5)


def make_normalizer(mode: str = "absolute") -> BatchNormalizer | AbsoluteNormalizer:
    """按评分模式构造归一化器。

    ``absolute``（默认）→ 绝对分；``percentile`` → 旧批内分位。其它值一律
    回落到绝对分，避免配置写错导致分数体系意外切换。
    """
    return BatchNormalizer() if mode == "percentile" else AbsoluteNormalizer()


def weighted_metric_mean(
    items: Sequence[tuple[str, float]],
    weights: dict[str, float] | None = None,
) -> float:
    """对 (metric, value) 列表按用户权重求加权平均。

    未配置的模型权重取 1.0，所以空字典等价于等权取平均（旧行为）。
    全部权重为 0 或列表为空时回落到等权平均，绝不除零。
    """
    if not items:
        return 0.5
    wmap = weights or {}
    ws: list[float] = []
    for name, _ in items:
        raw = wmap.get(name, 1.0)
        try:
            w = float(raw)
        except (TypeError, ValueError):
            w = 1.0
        ws.append(w if math.isfinite(w) and w > 0 else 0.0)
    if sum(ws) <= 0:
        return float(np.mean([v for _, v in items]))
    return float(sum(v * w for (_, v), w in zip(items, ws)) / sum(ws))


def fuse(
    dimension_inputs: Sequence[DimensionInput],
    categories: Sequence[list[tuple[str, float]]],
    technical_weight: float = 0.30,
    perceptual_weight: float = 0.20,
    composition_weight: float = 0.25,
    aesthetic_weight: float = 0.25,
    category_threshold: float = 0.0,
    score_mode: str = "absolute",
) -> list[FusedScore]:
    """按类别权重模板融合一批照片的总分。

    每个维度的权重来自**该照片自己类别**的模板（多标签时混合）。
    默认 ``absolute`` 模式下维度分是绝对质量分，跨批稳定、可直接横向比较；
    ``percentile`` 模式下是批内分位，批次成员变化会让所有分数一起重排。
    """
    results: list[FusedScore] = []
    relative = score_mode == "percentile"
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
            reasons=build_reasons(dim_in, tpl, relative=relative),
        ))
    return results


def blend_with_llm(
    local_dims: dict[str, float],
    llm_dims: dict[str, object] | None,
    category: str | None,
    llm_weight: float,
) -> tuple[dict[str, float], float, float]:
    """把本地四维（0~1）与大模型四维（0~100）按权重融合。

    返回 ``(融合后四维 0~1, 融合总分 0~100, 大模型单独总分 0~100)``。
    大模型某个维度给 null 时该维度保留本地分，不用臆测值污染结果。
    """
    w = float(np.clip(llm_weight, 0.0, 1.0))
    weight_map = get_template(category or "general").normalized()
    blended: dict[str, float] = {}
    llm_01: dict[str, float] = {}
    for dim in DIMENSIONS:
        local = float(np.clip(local_dims.get(dim, 0.5), 0.0, 1.0))
        raw = (llm_dims or {}).get(dim)
        if raw is None:
            blended[dim] = local
            continue
        try:
            model_value = float(np.clip(float(raw) / 100.0, 0.0, 1.0))
        except (TypeError, ValueError):
            blended[dim] = local
            continue
        llm_01[dim] = model_value
        blended[dim] = local * (1.0 - w) + model_value * w

    def weighted_total(values: dict[str, float]) -> float:
        return float(np.clip(
            sum(values.get(d, 0.0) * weight_map.get(d, 0.0) for d in DIMENSIONS) * 100.0,
            0.0, 100.0,
        ))

    return blended, weighted_total(blended), weighted_total(llm_01)


def build_reasons(dim_in: DimensionInput, tpl, relative: bool = True) -> list[str]:
    """根据子项得分生成「扣分原因」文本（可解释性的核心）。

    ``relative=True``（旧批内分位模式）描述「批内相对靠后」，并把百分位
    说清楚；``relative=False``（绝对分模式）描述绝对分偏低。两种模式都
    不断言成因（高 ISO / 脱焦等）——算法没有这些证据，硬下结论会误导用户
    （例如纹理少但干净的人像常被误报噪声偏重）。
    """
    reasons: list[str] = []
    subs = dim_in.sub_scores
    if not subs:
        return reasons

    # 只提示真正偏弱的子项（得分 < 0.30）；中游属于正常波动，不该当缺陷报
    ordered = sorted(subs.items(), key=lambda kv: kv[1])
    labels = {
        "sharpness": "合焦/清晰度",
        "exposure": "曝光",
        "noise": "噪声控制",
        "white_balance": "白平衡",
        "level": "水平线",
        "perceptual": "整体感知质量",
        "composition": "构图",
        "aesthetic": "美学",
    }
    threshold = 0.30
    for name, value in ordered[:2]:
        if value >= threshold:
            continue
        reason = labels.get(name, name)
        if relative:
            pct = (1.0 - value) * 100.0  # 处于批内后百分之几
            reasons.append(f"{reason}位于本批次后 {pct:.0f}%，可与同批其他照片对比确认")
        else:
            reasons.append(f"{reason}绝对分偏低（{value * 100.0:.0f}/100），建议结合原片确认")

    if not reasons:
        reasons.append(
            "各技术子项在本批次中表现正常，未检出明显短板" if relative
            else "各技术子项表现正常，未检出明显短板"
        )
    return reasons


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    """Spearman 秩相关系数（用于与人工排序做回归对比）。"""
    ra = percentile_rank(list(a))
    rb = percentile_rank(list(b))
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])
