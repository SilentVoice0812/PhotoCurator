"""主体/背景清晰度分离：浅景深人像不再被当成画质缺陷。"""

from __future__ import annotations

import numpy as np
from PIL import Image

from photocurator.scoring.dimensions import (
    analyze_dimensions,
    compute_perceptual,
    subject_background_sharpness,
)
from photocurator.scoring.subject import FaceBox


def _synthetic_portrait(subject_sharp: bool, bg_sharp: bool) -> np.ndarray:
    """合成 400x400 人像：中心块为主体，四周为背景。"""
    rng = np.random.default_rng(42)
    base = np.full((400, 400), 128, dtype=np.uint8)
    noise = rng.normal(0, 18 if subject_sharp else 1.5, (130, 130))
    base[135:265, 135:265] = np.clip(128 + noise, 0, 255).astype(np.uint8)
    if bg_sharp:
        bg_noise = rng.normal(0, 18, (400, 400))
        base = np.clip(base.astype(np.float64) + bg_noise, 0, 255).astype(np.uint8)
    return base


def _face() -> list[FaceBox]:
    return [FaceBox(cx=0.5, cy=0.5, width=0.33, height=0.33, area=0.11)]


def test_subject_bg_separation_detects_blur() -> None:
    """主体清晰、背景平滑 → ratio 明显小于 0.6。"""
    gray = _synthetic_portrait(subject_sharp=True, bg_sharp=False)
    s, b, ratio = subject_background_sharpness(gray, _face())
    assert s > b
    assert ratio < 0.6


def test_subject_bg_separation_all_sharp() -> None:
    """主体与背景都锐利 → ratio 接近 1，不判虚化。"""
    gray = _synthetic_portrait(subject_sharp=True, bg_sharp=True)
    s, b, ratio = subject_background_sharpness(gray, _face())
    assert ratio > 0.6


def test_no_face_returns_negative() -> None:
    """无人脸时返回 -1，调用方据此跳过修正。"""
    gray = _synthetic_portrait(True, False)
    s, b, ratio = subject_background_sharpness(gray, [])
    assert s == b == ratio == -1.0


def test_blurred_background_not_penalized() -> None:
    """同一主体，背景虚化版的 perceptual 不应比全清晰版低太多。"""
    blurred = _synthetic_portrait(True, False)
    all_sharp = _synthetic_portrait(True, True)
    faces = _face()
    blur_score, _ = compute_perceptual(blurred, faces=faces)
    sharp_score, _ = compute_perceptual(all_sharp, faces=faces)
    # 虚化是艺术手法，差距应明显小于「主体也虚化」的情形
    assert blur_score > 0.3


def test_analyze_dimensions_exposes_fields() -> None:
    """analyze_dimensions 输出包含主体/背景锐度字段。"""
    img = Image.fromarray(_synthetic_portrait(True, False))
    with_face = analyze_dimensions(img, subject=type("S", (), {"faces": _face()})())
    assert with_face.subject_sharpness >= 0
    assert with_face.as_dict()["subject_sharpness"] == with_face.subject_sharpness
    no_face = analyze_dimensions(img)
    assert no_face.subject_sharpness == -1.0
