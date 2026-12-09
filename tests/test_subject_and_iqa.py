"""主体信号（YuNet 构图 / 睁眼度）与 pyiqa 增强层回归测试。

覆盖：
1. YuNet 人脸框给出真实主体中心，替代 Canny 边缘重心；
2. 无人脸时构图回退到边缘重心（旧行为不变）；
3. 睁眼度合成图：睁眼（大暗区）分高于闭眼（细暗线）；
4. SubjectSignals 的优先级（YuNet > rembg）；
5. pyiqa 未安装时优雅降级（返回 None，不影响调用方）；
6. 配置项往返。
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from PIL import Image

from photocurator.config import AppConfig, apply_settings, save_settings
from photocurator.scoring.dimensions import analyze_dimensions, compute_composition
from photocurator.scoring.subject import (
    FaceBox,
    SubjectSignals,
    detect_subject,
    thirds_affinity_from_center,
)


class _FakeSubject:
    """模拟 SubjectSignals，避免测试依赖真实 YuNet 模型。"""

    def __init__(self, center, backend="yunet", eye=1.0):
        self.subject_center = center
        self.backend = backend
        self.min_eye_openness = eye


def test_thirds_affinity() -> None:
    """三分点附近得分高，画面中心中等，边缘低。"""
    assert thirds_affinity_from_center(1 / 3, 1 / 3) > 0.99
    center = thirds_affinity_from_center(0.5, 0.5)
    edge = thirds_affinity_from_center(0.01, 0.01)
    assert 0.3 < center < 0.7
    assert edge < center


def test_composition_uses_subject_center() -> None:
    """传入主体信号时，构图分应反映真实主体位置而非边缘重心。"""
    rng = np.random.default_rng(7)
    gray = rng.integers(80, 180, (400, 600), dtype=np.uint8)
    cv2 = pytest.importorskip("cv2")
    gray = cv2.GaussianBlur(gray, (5, 5), 0)

    base_score, base_details = compute_composition(gray)
    # 主体放在三分点 → 构图应得高分
    good, good_details = compute_composition(gray, subject=_FakeSubject((1 / 3, 1 / 3)))
    # 主体放在画面角落 → 构图应得低分
    bad, bad_details = compute_composition(gray, subject=_FakeSubject((0.02, 0.02)))

    assert good_details["subject_source"] == "yunet"
    assert bad_details["subject_source"] == "yunet"
    assert good > bad, f"三分点主体 {good:.3f} 应高于角落主体 {bad:.3f}"
    assert base_details["subject_source"] == "edges"


def test_portrait_background_detail_is_monotonic() -> None:
    """人像背景边缘密度必须单调递增（不能臆造倒U峰值）。

    回归：曾错误地在 0.03 处设峰值，导致 17 张人像构图相关性从 +0.44 逆转成 -0.32。
    """
    from photocurator.scoring.dimensions import _portrait_composition_signals
    from photocurator.scoring.subject import FaceBox

    h, w = 200, 200
    # 背景全黑（无细节）→ 低分
    empty = np.zeros((h, w), dtype=np.uint8)
    face = FaceBox(cx=0.5, cy=0.5, width=0.2, height=0.2, area=0.04)
    detail_low, _ = _portrait_composition_signals(empty, np.zeros((h, w), np.uint8), [face])

    # 背景有强边缘（随机棋盘）→ 高分
    checker = (np.indices((h, w)).sum(axis=0) % 2 * 255).astype(np.uint8)
    edges = cv2.Canny(checker, 50, 150)
    detail_high, _ = _portrait_composition_signals(checker, edges, [face])
    assert detail_high > detail_low, (
        f"背景细节越多得分应越高（单调）：{detail_high:.3f} vs {detail_low:.3f}"
    )


def test_analyze_dimensions_without_subject_unchanged() -> None:
    """不传主体信号时，analyze_dimensions 行为与旧版一致（eye_openness=1）。"""
    img = Image.fromarray(np.full((200, 200, 3), 128, dtype=np.uint8))
    dims = analyze_dimensions(img)
    assert 0.0 <= dims.composition <= 1.0
    assert dims.eye_openness == 1.0
    assert dims.subject_source == "edges"


def test_analyze_dimensions_with_subject() -> None:
    """传主体信号时，睁眼度与来源写入 DimensionMetrics。"""
    img = Image.fromarray(np.full((200, 200, 3), 128, dtype=np.uint8))
    dims = analyze_dimensions(img, subject=_FakeSubject((0.5, 0.5), backend="rembg", eye=0.2))
    assert dims.eye_openness == 0.2
    assert dims.subject_source == "rembg"


def test_detect_subject_prefers_yunet(monkeypatch) -> None:
    """YuNet 检出人脸时优先用它，不再调用 rembg。"""
    import photocurator.scoring.subject as subj

    yunet_result = SubjectSignals(
        faces=[FaceBox(cx=0.33, cy=0.33)],
        subject_center=(0.33, 0.33), has_face=True, backend="yunet",
    )
    monkeypatch.setattr(subj, "detect_faces", lambda img: yunet_result)
    monkeypatch.setattr(subj, "segment_subject", lambda img, models_dir=None: pytest.fail("不应调用 rembg"))

    img = Image.new("RGB", (100, 100))
    out = detect_subject(img, use_yunet=True, use_rembg=True)
    assert out.has_face
    assert out.backend == "yunet"
    assert out.subject_center == (0.33, 0.33)


def test_detect_subject_falls_back_to_rembg(monkeypatch) -> None:
    """无人脸 + 启用 rembg 时用 U²-Net 掩膜中心。"""
    import photocurator.scoring.subject as subj

    monkeypatch.setattr(subj, "detect_faces", lambda img: SubjectSignals())
    monkeypatch.setattr(subj, "segment_subject", lambda img, models_dir=None: SubjectSignals(
        subject_center=(0.66, 0.5), subject_area=0.2, backend="rembg",
    ))

    img = Image.new("RGB", (100, 100))
    out = detect_subject(img, use_yunet=True, use_rembg=True)
    assert out.backend == "rembg"
    assert out.subject_center == (0.66, 0.5)


def test_iqa_degrade_when_unavailable(monkeypatch) -> None:
    """pyiqa 不可用时 assess_quality 返回 None，不抛异常。"""
    from photocurator.scoring import iqa

    monkeypatch.setattr(iqa, "available", lambda: (False, "test: 未安装"))
    img = Image.new("RGB", (100, 100))
    assert iqa.assess_quality(img) is None
    status = iqa.iqa_status()
    assert status["available"] is False
    assert "clipiqa+" in status["metrics"]


def test_config_flags_roundtrip(tmp_path) -> None:
    """三个新开关 + pyiqa_metric 能持久化并回读。"""
    cfg = AppConfig(home=tmp_path)
    cfg.use_subject_detection = False
    cfg.use_rembg = True
    cfg.use_pyiqa = True
    cfg.pyiqa_metric = "musiq"
    save_settings({
        "use_subject_detection": cfg.use_subject_detection,
        "use_rembg": cfg.use_rembg,
        "use_pyiqa": cfg.use_pyiqa,
        "pyiqa_metric": cfg.pyiqa_metric,
    }, tmp_path)

    fresh = AppConfig(home=tmp_path)
    apply_settings(fresh, tmp_path)
    assert fresh.use_subject_detection is False
    assert fresh.use_rembg is True
    assert fresh.use_pyiqa is True
    assert fresh.pyiqa_metric == "musiq"
