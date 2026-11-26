"""评分层：L1 确定性算法、L2 模型与分类、L3 融合。"""

from .classifier import ClassificationResult, classify_image, classifier_status
from .deterministic import (
    ALGO_VERSION,
    DeterministicMetrics,
    analyze_image,
    analyze_path,
    template_suggestions,
    technical_subscores,
)
from .fusion import BatchNormalizer, DimensionInput, FusedScore, fuse, normalize_metric, percentile_rank, spearman
from .models import MODEL_VERSION, MetricResult, get_backend, model_status
from .templates import CATEGORY_LABELS, DIMENSIONS, DIMENSION_LABELS, TEMPLATES, get_template, mix_weights

__all__ = [
    "ALGO_VERSION", "MODEL_VERSION", "DeterministicMetrics", "analyze_image", "analyze_path",
    "template_suggestions", "technical_subscores", "BatchNormalizer", "DimensionInput",
    "FusedScore", "fuse", "normalize_metric", "percentile_rank", "spearman",
    "MetricResult", "get_backend", "model_status", "ClassificationResult",
    "classify_image", "classifier_status", "CATEGORY_LABELS", "DIMENSIONS",
    "DIMENSION_LABELS", "TEMPLATES", "get_template", "mix_weights",
]
