"""分类器测试：启发式规则、CLIP 混合策略、置信度语义。

不依赖 CLIP 权重是否下载完成 —— CLIP 不可用时应自动降级到启发式，
测试必须在两种环境下都通过。
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from photocurator.scoring.classifier import (
    ClassificationResult,
    _yunet_path,
    classify_image,
    classifier_status,
    extract_features,
    heuristic_classify,
)
from photocurator.scoring.templates import CLASS_PROMPTS, TEMPLATES


def make_portrait() -> Image.Image:
    """构造一张肤色人脸图。"""
    img = Image.new("RGB", (400, 500), (60, 66, 82))
    d = ImageDraw.Draw(img)
    d.ellipse([100, 60, 300, 300], fill=(228, 190, 165))
    d.ellipse([160, 150, 180, 175], fill=(40, 32, 28))
    d.ellipse([220, 150, 240, 175], fill=(40, 32, 28))
    d.ellipse([170, 210, 230, 240], fill=(190, 120, 115))
    return img


def make_landscape() -> Image.Image:
    """构造一张天空 + 绿地风景图。"""
    img = Image.new("RGB", (400, 300), (120, 170, 225))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 200, 400, 300], fill=(30, 90, 40))
    d.ellipse([300, 30, 350, 80], fill=(255, 245, 200))
    return img


def make_night() -> Image.Image:
    """构造一张夜景图。"""
    img = Image.new("RGB", (400, 300), (10, 12, 22))
    d = ImageDraw.Draw(img)
    for x in range(0, 400, 40):
        d.ellipse([x, 60, x + 14, 74], fill=(255, 210, 90))
    return img


def test_heuristic_detects_portrait() -> None:
    """肤色人脸应判为人像。"""
    res = heuristic_classify(make_portrait())
    assert res.primary == "portrait", f"实际 {res.primary}"
    assert res.confidence > 0.3


def test_heuristic_detects_landscape() -> None:
    """天空 + 绿地应判为风景。"""
    res = heuristic_classify(make_landscape())
    assert res.primary == "landscape", f"实际 {res.primary}"


def test_heuristic_detects_night() -> None:
    """极暗图应判为夜景。"""
    res = heuristic_classify(make_night())
    assert res.primary == "night", f"实际 {res.primary}"


def test_sky_detection_excludes_skin() -> None:
    """关键回归：肤色不能被算成天空。

    否则室内人像（浅色背景）会被判为风景 —— 这是一个真实修过的 bug。
    """
    f = extract_features(make_portrait())
    assert f.skin_ratio > 0.05, "应检测到肤色"
    assert f.sky_ratio < 0.10, f"人像图的 sky_ratio 应很低，实际 {f.sky_ratio}"


def test_all_categories_have_prompts() -> None:
    """每个权重模板类别都要有 CLIP 提示。"""
    for key in TEMPLATES:
        if key == "general":
            continue
        assert key in CLASS_PROMPTS, f"{key} 缺少 CLIP 提示"


def test_classify_image_never_raises() -> None:
    """无论 CLIP 是否可用，分类都不应抛异常。"""
    img = make_portrait()
    res = classify_image(img)
    assert isinstance(res, ClassificationResult)
    assert res.categories


def test_classification_result_confidence_in_range() -> None:
    """置信度必须在 0~1。"""
    for img in (make_portrait(), make_landscape(), make_night()):
        r = heuristic_classify(img)
        assert 0.0 <= r.confidence <= 1.0


def test_classifier_status_reports_backend() -> None:
    """状态接口应报告当前后端。"""
    st = classifier_status()
    assert "clip_available" in st
    assert st["fallback"] == "heuristic"
    assert isinstance(st["categories"], list)


def test_empty_image_does_not_crash() -> None:
    """纯色图不应崩溃（边缘/天空检测的退化路径）。"""
    img = Image.new("RGB", (100, 100), (128, 128, 128))
    r = heuristic_classify(img)
    assert r.categories
    assert 0.0 <= r.confidence <= 1.0


def test_tiny_image_does_not_crash() -> None:
    """极小图不应崩溃。"""
    img = Image.new("RGB", (8, 8), (10, 20, 30))
    r = heuristic_classify(img)
    assert r.categories


def make_flower() -> Image.Image:
    """绿背景 + 橙红花冠：YCrCb 会把花瓣当成肤色，但没有真实人脸。"""
    img = Image.new("RGB", (640, 480), (42, 96, 38))
    d = ImageDraw.Draw(img)
    d.ellipse([250, 150, 390, 290], fill=(242, 92, 42))
    d.ellipse([290, 190, 350, 250], fill=(255, 140, 70))
    return img


def test_yunet_model_is_bundled() -> None:
    """人脸检测模型必须随源码/安装包存在，否则打包版花瓣会继续误判人像。"""
    path = _yunet_path()
    assert path is not None and path.exists(), f"YuNet 模型缺失：{path}"
    assert path.stat().st_size > 100_000


def test_flower_is_not_portrait() -> None:
    """关键回归：橙色花瓣（与肤色同色）应判为花草，不能判成人像。"""
    img = make_flower()
    f = extract_features(img)
    assert f.face_count == 0
    assert f.petal_ratio > 0.04
    r = heuristic_classify(img)
    assert r.primary == "flower", f"实际 {r.primary}（{r.categories[:2]}）"


def test_flower_category_has_template_and_clip_prompt() -> None:
    """新增花草后，评分模板与 CLIP 提示必须同步。"""
    assert "flower" in TEMPLATES
    assert "flower" in CLASS_PROMPTS
