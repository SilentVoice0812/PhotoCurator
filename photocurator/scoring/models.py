"""L2 本地模型层：pyiqa 感知质量 / 美学分 / CLIP 分类向量。

**核心设计：优雅降级**。pyiqa 依赖 PyTorch（体积大），本机未安装或首次下载权重
失败时，整个模块降级为「不可用」，上层照常跑 L1 确定性算法，界面明确提示
「模型层未启用」。绝不因为缺模型让整个流程失败。

pyiqa 提供的关键能力：
- 统一接口覆盖 NR-IQA / 美学 / 人脸质量；
- 每个 metric 暴露 ``lower_better`` 与 ``score_range``，正是跨模型归一化融合所需的接口。
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

#: 模型层版本号，变更模型时递增使缓存失效
MODEL_VERSION = "L2-v1"

#: 默认启用的 pyiqa 指标（缺哪个算哪个）
DEFAULT_METRICS: tuple[str, ...] = ("topiq_nr", "clipiqa+", "nima")

#: 指标的分数区间与方向（pyiqa 运行时也会给出，这里作为兜底）
_METRIC_META: dict[str, dict[str, Any]] = {
    "topiq_nr": {"score_min": 0.0, "score_max": 100.0, "lower_better": False},
    "topiq_nr-frm": {"score_min": 0.0, "score_max": 100.0, "lower_better": False},
    "clipiqa": {"score_min": 0.0, "score_max": 1.0, "lower_better": False},
    "clipiqa+": {"score_min": 0.0, "score_max": 100.0, "lower_better": False},
    "nima": {"score_min": 1.0, "score_max": 10.0, "lower_better": False},
    "musiq": {"score_min": 0.0, "score_max": 100.0, "lower_better": False},
    "maniqa": {"score_min": 0.0, "score_max": 100.0, "lower_better": False},
    "hyperiqa": {"score_min": 0.0, "score_max": 100.0, "lower_better": False},
    "brisque": {"score_min": 0.0, "score_max": 150.0, "lower_better": True},
    "niqe": {"score_min": 0.0, "score_max": 100.0, "lower_better": True},
    "liqe": {"score_min": 0.0, "score_max": 100.0, "lower_better": False},
    "arniqa": {"score_min": 0.0, "score_max": 100.0, "lower_better": False},
}


@dataclass(slots=True)
class MetricResult:
    """单个模型指标的输出。"""

    metric: str
    raw: float | None
    score_min: float | None
    score_max: float | None
    lower_better: bool
    version: str = MODEL_VERSION
    error: str | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "metric": self.metric,
            "raw": self.raw,
            "score_min": self.score_min,
            "score_max": self.score_max,
            "lower_better": self.lower_better,
            "version": self.version,
            "error": self.error,
        }


@dataclass(slots=True)
class ModelBackend:
    """pyiqa 后端封装（惰性加载，失败即降级）。"""

    metrics: list[str] = field(default_factory=lambda: list(DEFAULT_METRICS))
    device: str = "cpu"
    _models: dict[str, Any] = field(default_factory=dict, repr=False)
    _available: bool | None = field(default=None, repr=False)
    _error: str | None = field(default=None, repr=False)

    # -- 可用性 ---------------------------------------------------------
    @property
    def available(self) -> bool:
        if self._available is None:
            self._probe()
        return bool(self._available)

    @property
    def error(self) -> str | None:
        if self._available is None:
            self._probe()
        return self._error

    def _probe(self) -> None:
        try:
            import torch  # noqa: F401
            import pyiqa  # noqa: F401
        except Exception as exc:
            self._available = False
            self._error = f"pyiqa/torch 未安装：{type(exc).__name__}: {exc}"
            log.warning("模型层不可用：%s", self._error)
            return
        self._available = True
        self._error = None

    # -- 推理 -----------------------------------------------------------
    def _get_model(self, metric: str):
        if metric in self._models:
            return self._models[metric]
        import pyiqa

        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        model = pyiqa.create_metric(metric, device=self.device)
        self._models[metric] = model
        return model

    def evaluate(self, img: Image.Image, metrics: list[str] | None = None) -> list[MetricResult]:
        """对一张图跑多个指标；单个指标失败不影响其他指标。"""
        out: list[MetricResult] = []
        if not self.available:
            err = self.error or "模型层不可用"
            for m in (metrics or self.metrics):
                out.append(MetricResult(m, None, None, None, False, error=err))
            return out

        import numpy as np

        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
        for metric in (metrics or self.metrics):
            meta = _METRIC_META.get(metric, {})
            try:
                model = self._get_model(metric)
                raw = float(model(arr))
                # 优先用模型自己声明的量纲
                smin = getattr(model, "score_min", None)
                smax = getattr(model, "score_max", None)
                lb = getattr(model, "lower_better", None)
                if smin is None:
                    smin = meta.get("score_min")
                if smax is None:
                    smax = meta.get("score_max")
                if lb is None:
                    lb = meta.get("lower_better", False)
                out.append(MetricResult(metric, raw, smin, smax, bool(lb)))
            except Exception as exc:
                out.append(MetricResult(
                    metric, None, meta.get("score_min"), meta.get("score_max"),
                    bool(meta.get("lower_better", False)),
                    error=f"{type(exc).__name__}: {exc}"[:300],
                ))
        return out

    def close(self) -> None:
        self._models.clear()


#: 全局单例（避免重复加载权重）
_BACKEND: ModelBackend | None = None


def get_backend(device: str = "cpu") -> ModelBackend:
    """获取全局模型后端单例。"""
    global _BACKEND
    if _BACKEND is None:
        _BACKEND = ModelBackend(device=device)
    return _BACKEND


def model_status() -> dict[str, object]:
    """给界面用的模型层状态。"""
    backend = get_backend()
    return {
        "available": backend.available,
        "error": backend.error,
        "metrics": backend.metrics,
        "device": backend.device,
        "version": MODEL_VERSION,
    }
