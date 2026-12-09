"""P2：pyiqa 无参考图像质量评估（NR-IQA）增强层。

**定位**：本地手工画质算子（高频能量 / 局部对比度 / 块效应）只衡量「技术上
的清晰度」，与人类感知质量相关性有限。pyiqa 提供在 LIVE / KonIQ 等数据集上
训练并 benchmark 过的深度 NR-IQA 模型，作为画质维度的学术增强。

**设计原则**（与项目其它可选层一致）：
- **默认关闭**：``use_pyiqa=False``，需用户显式开启；
- **优雅降级**：依赖缺失 / 权重下载失败 / 推理异常时返回 None，上层保留本地分；
- **镜像下载**：权重托管在 HuggingFace，国内直连常 502，统一走 hf-mirror.com；
- **可复现**：模型名与版本写入 score 记录，便于追溯分数来源。

**权重体积**（首次使用需联网下载，界面已提示）：
- MUSIQ（默认）：约 100MB；
- CLIP-IQA+：OpenAI CLIP RN50 约 244MB + learned prompts；
缓存在 ``~/.cache/torch/hub/pyiqa/``，不随安装包分发。
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

import numpy as np
from PIL import Image

log = logging.getLogger(__name__)

#: 默认指标：MUSIQ 权重约 100MB，在真实失真数据集（KonIQ）上 benchmark 最强，
#: 且不依赖 CLIP 文本编码器，是画质评估的更优选择。
DEFAULT_METRIC = "musiq"
#: 备用指标：CLIP-IQA+ 需下载 OpenAI CLIP RN50（244MB）+ learned prompts，
#: 权重更大，但零样本泛化好，适合没有可用 benchmark 的场景。
ALTERNATE_METRIC = "clipiqa+"

_METRIC_CACHE: dict[str, object] = {}
_CACHE_LOCK = threading.Lock()
_FAILED: set[str] = set()

#: 各指标的输出范围，统一归一化到 0~1（越大越好）
_SCALE = {
    "clipiqa": 1.0,
    "clipiqa+": 1.0,
    "musiq": 100.0,
}

#: 推理输入边长上限。MUSIQ / CLIP-IQA 内部都会把输入缩到固定尺寸，
#: 直接喂 4000×6000 的原图只会白烧 CPU（单张几十秒、吃满所有核心，
#: 用户端表现为整机卡死）。先缩到 1024 再推理，分数几乎不变，速度提升一个数量级。
MAX_EDGE = 1024


def _limit_threads() -> None:
    """限制 torch 线程数，避免推理占满所有 CPU 核心。"""
    try:
        import torch

        n = max(1, min(4, (os.cpu_count() or 2) // 2))
        torch.set_num_threads(n)
    except Exception:
        pass


def _prepare_rgb(image) -> np.ndarray:
    """把输入图片缩到长边 ``MAX_EDGE`` 并转成 RGB 数组。"""
    if hasattr(image, "convert"):
        work = image.convert("RGB")
        work.thumbnail((MAX_EDGE, MAX_EDGE), Image.Resampling.LANCZOS)
        return np.asarray(work, dtype=np.uint8)
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    return arr


def available() -> tuple[bool, str]:
    """检查 pyiqa 是否可用（导入 + torch 检查），返回 (可用, 说明)。"""
    try:
        import pyiqa  # noqa: F401
        import torch  # noqa: F401
    except ImportError as exc:
        return False, f"pyiqa/torch 未安装：{exc}"
    return True, "ok"


def supported_metrics() -> list[str]:
    """返回可用的无参考指标列表（供界面下拉展示）。"""
    return [DEFAULT_METRIC, ALTERNATE_METRIC, "clipiqa"]


def iqa_status() -> dict[str, object]:
    """给配置界面展示的依赖状态（不触发模型下载）。"""
    ok, why = available()
    frozen = bool(getattr(__import__("sys"), "frozen", False))
    if frozen and not ok:
        why = "桌面打包版未包含模型层；源码环境安装 pyiqa 后可用"
    return {"available": ok, "reason": why, "metrics": supported_metrics()}


def _get_metric(name: str):
    """懒加载并缓存 pyiqa metric；失败后不再重试。"""
    if name in _METRIC_CACHE:
        return _METRIC_CACHE[name]
    if name in _FAILED:
        return None
    with _CACHE_LOCK:
        if name in _METRIC_CACHE or name in _FAILED:
            return _METRIC_CACHE.get(name)
        try:
            import os

            # pyiqa 权重托管在 HuggingFace，国内直连常返回 502；统一走镜像。
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
            import pyiqa
            import torch

            device = torch.device("cpu")  # 桌面版统一 CPU，避免 DirectML 兼容问题
            metric = pyiqa.create_metric(name, device=device)
            metric.eval()
            _METRIC_CACHE[name] = metric
            return metric
        except Exception as exc:
            log.warning("pyiqa 指标 %s 加载失败（已降级）：%s", name, exc)
            _FAILED.add(name)
            return None


def assess_quality_multi(
    image,
    metric_names: list[str] | tuple[str, ...] | str,
    image_path=None,
    models_dir=None,
) -> float | None:
    """用多个 pyiqa 指标评估同一张图，返回**平均分**（0~1）。

    **为什么可以取平均**：MUSIQ 与 CLIP-IQA+ 衡量的是不同的失真维度
    （前者偏锐度/噪声，后者偏语义合理性），两者对同一张照片的判断
    往往相关但不等价。取平均能同时吸收两边的信息，比只用一个更稳；
    而且某个模型加载失败时，其余模型的结果照常参与平均，不会让整张
    照片丢掉模型层分数。

    全部失败才返回 None（上层降级为纯本地分）。
    """
    if isinstance(metric_names, str):
        metric_names = [metric_names]
    names = [m for m in metric_names if m]
    if not names:
        return None
    if len(names) == 1:
        return assess_quality(image, names[0], image_path=image_path, models_dir=models_dir)

    scores: list[float] = []
    for name in names:
        s = assess_quality(image, name, image_path=image_path, models_dir=models_dir)
        if s is not None:
            scores.append(float(s))
    if not scores:
        return None
    return float(sum(scores) / len(scores))


def assess_quality(
    image,
    metric_name: str = DEFAULT_METRIC,
    image_path=None,
    models_dir=None,
) -> float | None:
    """用 pyiqa 评估单张图质量，返回 0~1；失败返回 None（上层降级）。

    优先用本进程（源码环境）；打包版没有 torch 时，若用户已通过
    「本地模型」下载了外部运行时，则走常驻子进程推理。

    Args:
        image: PIL.Image 或 numpy RGB 数组。
        metric_name: pyiqa 指标名，见 :data:`supported_metrics`。
        image_path: 原图文件路径；走外部 worker 时必填。
        models_dir: 用户模型目录（AppConfig.models_dir），用于定位外部运行时。
    """
    ok, why = available()
    if ok:
        metric = _get_metric(metric_name)
        if metric is None:
            return None
        try:
            import torch

            _limit_threads()
            rgb = _prepare_rgb(image)
            tensor = torch.as_tensor(rgb, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
            with torch.no_grad():
                raw = float(metric(tensor).item())
            scale = _SCALE.get(metric_name, 1.0)
            return float(np.clip(raw / scale, 0.0, 1.0))
        except Exception as exc:
            log.warning("pyiqa 评估失败（%s）：%s", metric_name, exc)
            return None

    # ---- 打包版：走用户下载的外部运行时 ----
    if models_dir is None:
        return None
    from pathlib import Path

    from ..localmodels import detect_runtime, get_worker, runtime_python

    rt = detect_runtime(Path(models_dir))
    py = runtime_python(Path(models_dir))
    if not rt["external_available"] or py is None:
        log.debug("外部 IQA 运行时不可用：%s", why)
        return None
    path = image_path or getattr(image, "filename", None)
    if not path or not Path(path).exists():
        log.debug("外部 IQA 缺少可用的图片路径")
        return None
    return get_worker(py).score(metric_name, path)
