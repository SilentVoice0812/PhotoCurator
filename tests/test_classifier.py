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


def make_cos_in_green_scene() -> Image.Image:
    """Cos 人像：绿背景 + 橙红服装 + 肤色脸。YuNet 漏检时会落到花草/风景。"""
    img = Image.new("RGB", (480, 640), (48, 96, 42))
    d = ImageDraw.Draw(img)
    d.ellipse([150, 40, 330, 260], fill=(226, 186, 160))   # 脸
    d.ellipse([190, 130, 210, 155], fill=(42, 34, 30))
    d.ellipse([270, 130, 290, 155], fill=(42, 34, 30))
    d.rectangle([100, 260, 380, 640], fill=(232, 82, 64))  # 橙红服装
    d.rectangle([0, 0, 480, 60], fill=(150, 190, 230))     # 亮天空
    return img


def test_person_evidence_beats_green_scene(monkeypatch: pytest.MonkeyPatch) -> None:
    """回归：绿背景 + 亮天空 + 橙红服装的 cos 人像不能被判成风景/花草。

    模拟 YuNet 已检出人脸（真实照片在 0.7 阈值下会漏检，已由 0.6 兜底补检）。
    """
    monkeypatch.setattr(
        "photocurator.scoring.classifier.face_boxes",
        lambda _: [(0.3, 0.1, 0.4, 0.5)],
    )
    r = heuristic_classify(make_cos_in_green_scene())
    assert r.primary in ("portrait", "cos"), f"实际 {r.primary}（{r.categories[:3]}）"


def test_flower_without_face_stays_flower(monkeypatch: pytest.MonkeyPatch) -> None:
    """反向回归：没有人脸证据时，橙红花 + 绿背景仍必须判为花草。"""
    monkeypatch.setattr("photocurator.scoring.classifier.face_boxes", lambda _: [])
    r = heuristic_classify(make_flower())
    assert r.primary == "flower", f"实际 {r.primary}（{r.categories[:3]}）"


def test_two_pass_face_detection_thresholds() -> None:
    """0.6 兜底阈值必须存在：Cos 妆造人脸在 0.7 下会漏检。"""
    from photocurator.scoring.classifier import (
        FACE_FALLBACK_THRESHOLD,
        FACE_SCORE_THRESHOLD,
    )

    assert FACE_SCORE_THRESHOLD == 0.7
    assert 0.5 <= FACE_FALLBACK_THRESHOLD < FACE_SCORE_THRESHOLD


def make_colorful_costume() -> Image.Image:
    """Cos 妆造：人脸 + 大面积鲜艳服装 + 丰富服饰细节（密集条纹）。"""
    img = Image.new("RGB", (480, 640), (200, 60, 180))
    d = ImageDraw.Draw(img)
    d.ellipse([160, 60, 320, 240], fill=(226, 186, 160))
    d.ellipse([200, 140, 220, 165], fill=(42, 34, 30))
    d.ellipse([260, 140, 280, 165], fill=(42, 34, 30))
    # 密集交替条纹 → 高边缘密度，模拟服饰细节
    for y in range(260, 640, 12):
        d.rectangle([60, y, 420, y + 5], fill=(40, 90, 200) if y % 24 else (250, 80, 60))
    return img


def test_cos_requires_both_colorful_costume_and_detail(monkeypatch: pytest.MonkeyPatch) -> None:
    """Cos 判据收紧：鲜艳服装 + 丰富细节才算 Cos；普通素色人像不算。"""
    monkeypatch.setattr(
        "photocurator.scoring.classifier.face_boxes",
        lambda _: [(0.32, 0.10, 0.34, 0.28)],
    )
    cos = heuristic_classify(make_colorful_costume())
    assert cos.primary == "cos", f"实际 {cos.primary}（{cos.categories[:3]}）"

    plain = heuristic_classify(make_portrait())   # 素色背景 + 低细节
    assert plain.primary == "portrait", f"实际 {plain.primary}（{plain.categories[:3]}）"


def make_single_pink_flower() -> Image.Image:
    """单朵居中粉花 + 满屏绿背景：会被 YCrCb 肤色连通块兜底误当成一张脸。"""
    img = Image.new("RGB", (400, 500), (35, 105, 40))
    d = ImageDraw.Draw(img)
    d.ellipse([120, 120, 280, 300], fill=(240, 130, 160))
    return img


def test_flower_skin_blob_is_not_face_support(monkeypatch: pytest.MonkeyPatch) -> None:
    """回归：单朵粉花的居中肤色块不能再触发人像兜底。"""
    from dataclasses import replace

    monkeypatch.setattr("photocurator.scoring.classifier.face_boxes", lambda _: [])
    img = make_single_pink_flower()
    f = extract_features(img)
    assert f.face_support is False, f"粉花被当成脸（skin={f.skin_ratio:.3f}）"
    res = heuristic_classify(img)
    assert res.primary == "flower", f"实际 {res.primary}"


def test_cos_evidence_scoring_nonblack_hair(monkeypatch: pytest.MonkeyPatch) -> None:
    """回归：非自然发色 + 夸张妆容是 Cos 强证据，素色写真没有。"""
    from dataclasses import replace

    base = extract_features(make_portrait())
    monkeypatch.setattr(
        "photocurator.scoring.classifier.face_boxes",
        lambda _: [(0.32, 0.10, 0.34, 0.28)],
    )
    cos_feats = replace(base, face_count=1, face_support=True,
                        vivid_hair_ratio=0.12, makeup_intensity=0.42,
                        petal_ratio=0.16, edge_density=0.08)
    monkeypatch.setattr("photocurator.scoring.classifier.extract_features", lambda _: cos_feats)
    cos_res = heuristic_classify(make_portrait())
    assert cos_res.primary == "cos", f"实际 {cos_res.primary}"
    assert cos_res.cos_evidence >= 3

    # 红裙写真：服装鲜艳但发色/妆容证据为零 → 必须判人像
    plain_feats = replace(base, face_count=1, face_support=True,
                          vivid_hair_ratio=0.001, makeup_intensity=0.10,
                          petal_ratio=0.31, edge_density=0.08)
    monkeypatch.setattr("photocurator.scoring.classifier.extract_features", lambda _: plain_feats)
    plain_res = heuristic_classify(make_portrait())
    assert plain_res.primary == "portrait", f"实际 {plain_res.primary}"
    assert plain_res.cos_evidence < 3


def test_clip_cos_veto_without_pixel_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    """回归：启发式无 Cos 证据时，CLIP 的 Cos 结论不得覆盖人像。"""
    from photocurator.scoring.classifier import ClassificationResult, _CLIP

    heur = ClassificationResult(
        categories=[("portrait", 0.8), ("cos", 0.2)],
        face_count=1, face_support=True, cos_evidence=0,
    )
    monkeypatch.setattr("photocurator.scoring.classifier.heuristic_classify", lambda _: heur)

    class FakeClip:
        @property
        def available(self) -> bool:
            return True

        def classify(self, _) -> ClassificationResult:
            return ClassificationResult(categories=[("cos", 0.9), ("portrait", 0.1)])

    monkeypatch.setattr("photocurator.scoring.classifier._CLIP", FakeClip())
    res = classify_image(make_portrait())
    assert res.primary == "portrait", f"实际 {res.primary}"


def test_exif_orientation_is_applied_to_features(tmp_path: Path) -> None:
    """回归：带 EXIF 旋转标签的照片，颜色统计必须在正立图上进行。

    Nikon 照片 89% 带 orientation=6/8；此前分类器漏处理 EXIF，把发区采样到
    横躺画面的侧边，导致 623 张漫展 Cos 中大量被误判为人像。
    """
    from photocurator.scoring.classifier import _oriented_rgb, _to_bgr

    # 横向渐变图：未转置时上行偏红，转正后同行从左到右应一致
    img = Image.new("RGB", (200, 100))
    px = img.load()
    for x in range(200):
        for y in range(100):
            px[x, y] = (x, 50, 50)
    exif = img.getexif()
    exif[274] = 8  # 逆时针 90°
    oriented = _oriented_rgb(img)
    assert oriented.size == (100, 200), f"EXIF 未转正：{oriented.size}"
    # OpenCV 路径与 PIL 转正结果必须同尺寸、同朝向
    bgr = _to_bgr(img)
    assert (bgr.shape[1], bgr.shape[0]) == oriented.size


def test_silver_wig_is_cos_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    """回归：银白/浅灰假发发区极亮但饱和度低，旧判据完全漏掉。"""
    from dataclasses import replace

    base = extract_features(make_portrait())
    feats = replace(base, face_count=1, face_support=True,
                    vivid_hair_ratio=0.002, makeup_intensity=0.09,
                    hair_brightness=0.88, hair_colorfulness=0.10,
                    contrast=0.40, dark_ratio=0.02)
    monkeypatch.setattr("photocurator.scoring.classifier.extract_features", lambda _: feats)
    res = heuristic_classify(make_portrait())
    assert res.primary == "cos", f"实际 {res.primary}"
    assert res.cos_evidence >= 3


def test_high_contrast_showroom_gates_cos(monkeypatch: pytest.MonkeyPatch) -> None:
    """回归：展厅高反差灯光会伪造高饱和妆容，必须提高 Cos 门槛。"""
    from dataclasses import replace

    base = extract_features(make_portrait())
    # 车展人像：浓妆 + 鲜艳服装，但高对比 + 明显暗部
    feats = replace(base, face_count=1, face_support=True,
                    vivid_hair_ratio=0.08, makeup_intensity=0.42,
                    hair_brightness=0.50, hair_colorfulness=0.20,
                    petal_ratio=0.10, edge_density=0.08,
                    contrast=0.58, dark_ratio=0.20)
    monkeypatch.setattr("photocurator.scoring.classifier.extract_features", lambda _: feats)
    res = heuristic_classify(make_portrait())
    assert res.primary == "portrait", f"实际 {res.primary}"


def test_scene_evidence_requires_makeup(monkeypatch: pytest.MonkeyPatch) -> None:
    """回归：低对比纯色背景不能单独把普通人像推成 Cos。"""
    from dataclasses import replace

    base = extract_features(make_portrait())
    feats = replace(base, face_count=1, face_support=True,
                    vivid_hair_ratio=0.0, makeup_intensity=0.05,
                    hair_brightness=0.30, hair_colorfulness=0.10,
                    petal_ratio=0.20, edge_density=0.08,
                    contrast=0.35, dark_ratio=0.02)
    monkeypatch.setattr("photocurator.scoring.classifier.extract_features", lambda _: feats)
    res = heuristic_classify(make_portrait())
    assert res.primary == "portrait", f"实际 {res.primary}"


# ---- v10：浅色/亮色假发（额前亮发带）----
# 根因：发区采样带取到 by-0.8*bh 混入深色货架背景，把粉发/银白发亮度稀释；
# 且粉发亮像素在 YCrCb 里落进肤色椭圆被排除。改为紧贴额头的亮发带统计。

def _v10_base() -> "object":
    from dataclasses import replace
    base = extract_features(make_portrait())
    return replace(base, face_count=1, face_support=True, vivid_hair_ratio=0.0,
                   makeup_intensity=0.05, hair_brightness=0.30,
                   hair_colorfulness=0.10, petal_ratio=0.10, edge_density=0.06,
                   contrast=0.40, dark_ratio=0.05,
                   hair_bright_ratio=0.0, hair_nonnatural_ratio=0.0)


def test_bright_wig_becomes_cos(monkeypatch: pytest.MonkeyPatch) -> None:
    """回归：额前亮发带 >0.55 的浅色假发应判 Cos（高反差漫展场景）。"""
    from dataclasses import replace
    feats = replace(_v10_base(), hair_bright_ratio=0.80, contrast=0.55, dark_ratio=0.20)
    monkeypatch.setattr("photocurator.scoring.classifier.extract_features", lambda _: feats)
    res = heuristic_classify(make_portrait())
    assert res.primary == "cos", f"实际 {res.primary} ev={res.cos_evidence}"


def test_bright_wig_lowers_threshold_in_high_contrast(monkeypatch: pytest.MonkeyPatch) -> None:
    """回归：极强亮发(>0.65)应把高反差场景的 Cos 门槛从 5 降到 3。"""
    from dataclasses import replace
    feats = replace(_v10_base(), hair_bright_ratio=0.70, contrast=0.58, dark_ratio=0.25)
    monkeypatch.setattr("photocurator.scoring.classifier.extract_features", lambda _: feats)
    res = heuristic_classify(make_portrait())
    assert res.primary == "cos", f"实际 {res.primary} ev={res.cos_evidence}"


def test_nonnatural_alone_is_not_cos_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    """回归：非自然色比例单独高（车展展厅灯光伪造）不能判 Cos。
    该特征在漫展 Cos(中位0.39) 与人像(中位0.37) 分布重叠，单独用会误判 8%→29%。"""
    from dataclasses import replace
    feats = replace(_v10_base(), hair_nonnatural_ratio=0.50, hair_bright_ratio=0.0)
    monkeypatch.setattr("photocurator.scoring.classifier.extract_features", lambda _: feats)
    res = heuristic_classify(make_portrait())
    assert res.primary == "portrait", f"实际 {res.primary}"


def test_bright_plus_nonnatural_rescues_silver_wig(monkeypatch: pytest.MonkeyPatch) -> None:
    """回归：刘海遮挡的银白假发（亮发 0.38 + 非自然色 0.29）应判 Cos。"""
    from dataclasses import replace
    # 真实 9632 的 v9 基础分 1 分（contrast 0.45≤0.50 且 makeup 0.27≥0.12）
    feats = replace(_v10_base(), makeup_intensity=0.28,
                    hair_bright_ratio=0.38, hair_nonnatural_ratio=0.29,
                    contrast=0.45, dark_ratio=0.21)
    monkeypatch.setattr("photocurator.scoring.classifier.extract_features", lambda _: feats)
    res = heuristic_classify(make_portrait())
    assert res.primary == "cos", f"实际 {res.primary} ev={res.cos_evidence}"


# ---- v11：暗光漫展 Cos（黑发+戏服）与 CLIP 满置信放行 ----

def test_high_nonnatural_with_low_contrast_is_cos(monkeypatch: pytest.MonkeyPatch) -> None:
    """回归：极高非自然色(>=0.6) + 中低反差(<=0.55) 的暗光漫展 Cos 应加分。

    真实样本 9521（蓝发+翅膀）v9 基础分 3（vivid 高），这里用妆容 +1
    模拟有妆造证据的漫展 Cos：①e +2 后 ev=3 过门槛。
    """
    from dataclasses import replace
    feats = replace(_v10_base(), hair_nonnatural_ratio=0.75,
                    makeup_intensity=0.14, contrast=0.45, dark_ratio=0.15)
    monkeypatch.setattr("photocurator.scoring.classifier.extract_features", lambda _: feats)
    res = heuristic_classify(make_portrait())
    assert res.primary == "cos", f"实际 {res.primary} ev={res.cos_evidence}"


def test_high_nonnatural_high_contrast_stays_portrait(monkeypatch: pytest.MonkeyPatch) -> None:
    """回归：红棕染发时尚模特（nonnat 0.73 但 contrast 0.60）不得判 Cos。"""
    from dataclasses import replace
    feats = replace(_v10_base(), vivid_hair_ratio=0.33, hair_nonnatural_ratio=0.73,
                    hair_bright_ratio=0.0, contrast=0.60, dark_ratio=0.20)
    monkeypatch.setattr("photocurator.scoring.classifier.extract_features", lambda _: feats)
    res = heuristic_classify(make_portrait())
    assert res.primary == "portrait", f"实际 {res.primary}"


def test_strong_vivid_wig_lowers_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    """回归：蓝假发占头部 30%+ 且中低反差时，门槛降为 3。"""
    from dataclasses import replace
    feats = replace(_v10_base(), vivid_hair_ratio=0.35, hair_bright_ratio=0.0,
                    contrast=0.50, dark_ratio=0.14)
    monkeypatch.setattr("photocurator.scoring.classifier.extract_features", lambda _: feats)
    res = heuristic_classify(make_portrait())
    assert res.primary == "cos", f"实际 {res.primary} ev={res.cos_evidence}"


def test_accessory_and_costume_detail_is_cos_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    """回归：头饰(>=0.08) + 戏服细节(>=0.09) 组合应加 1 分证据。"""
    from dataclasses import replace
    # v9 基础 2 分（妆容+1、戏服+1）+ 头饰 1 分 = 3，过门槛 3
    feats = replace(_v10_base(), makeup_intensity=0.14, petal_ratio=0.19,
                    edge_density=0.10, accessory_score=0.09,
                    contrast=0.42, dark_ratio=0.05)
    monkeypatch.setattr("photocurator.scoring.classifier.extract_features", lambda _: feats)
    res = heuristic_classify(make_portrait())
    assert res.primary == "cos", f"实际 {res.primary} ev={res.cos_evidence}"


def test_clip_full_confidence_cos_with_weak_evidence_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    """v11 回归：CLIP 满置信(>=0.95) Cos + 启发式 2 分证据 + 中低反差 → 放行。"""
    from photocurator.scoring.classifier import ClassificationResult

    heur = ClassificationResult(
        categories=[("portrait", 0.6), ("cos", 0.3)],
        face_count=1, face_support=True, cos_evidence=2, contrast=0.45,
    )
    monkeypatch.setattr("photocurator.scoring.classifier.heuristic_classify", lambda _: heur)

    class FakeClip:
        @property
        def available(self) -> bool:
            return True

        def classify(self, _) -> ClassificationResult:
            return ClassificationResult(categories=[("cos", 0.99), ("portrait", 0.01)])

    monkeypatch.setattr("photocurator.scoring.classifier._CLIP", FakeClip())
    res = classify_image(make_portrait())
    assert res.primary == "cos", f"实际 {res.primary}"


def test_clip_full_confidence_cos_blocked_by_high_contrast(monkeypatch: pytest.MonkeyPatch) -> None:
    """v11 回归：高反差(contrast>0.55) 时 CLIP 满置信不得走放行通道。"""
    from photocurator.scoring.classifier import ClassificationResult

    # ev=2 (<3) + contrast 0.60 → 放行条件不满足，走硬 veto → portrait
    heur = ClassificationResult(
        categories=[("portrait", 0.6), ("cos", 0.3)],
        face_count=1, face_support=True, cos_evidence=2, contrast=0.60,
    )
    monkeypatch.setattr("photocurator.scoring.classifier.heuristic_classify", lambda _: heur)

    class FakeClip:
        @property
        def available(self) -> bool:
            return True

        def classify(self, _) -> ClassificationResult:
            return ClassificationResult(categories=[("cos", 0.99), ("portrait", 0.01)])

    monkeypatch.setattr("photocurator.scoring.classifier._CLIP", FakeClip())
    res = classify_image(make_portrait())
    assert res.primary == "portrait", f"实际 {res.primary}"


# ---------------------------------------------------------------------------
# v12：人物掩码（PP-HumanSeg）与 CLIP 独立二分
# ---------------------------------------------------------------------------
def _features(**kw):
    """构造一份 VisualFeatures（只填关心的字段，其余走中性默认值）。"""
    from photocurator.scoring.classifier import VisualFeatures

    base = dict(
        mean_rgb=(128.0, 128.0, 128.0), saturation=0.25, brightness=0.5,
        contrast=0.4, warm_ratio=0.1, edge_density=0.05, face_like=0.0,
        sky_ratio=0.0, green_ratio=0.0, dark_ratio=0.05,
        highlight_ratio=0.05, petal_ratio=0.0, skin_ratio=0.0,
    )
    base.update(kw)
    return VisualFeatures(**base)


def test_back_view_cos_rescued_by_person_mask() -> None:
    """v12：背身 cos（无脸）靠人物掩码 + 头部彩色假发判为 cos。

    回归真实案例：COMIC-20261128 的 15 张背身 cos 检不到人脸，
    旧判据认为「画面里没有人」，风景加成生效后全部被判成 landscape。
    """
    res = heuristic_classify(features=_features(
        face_count=0, face_support=False,
        person_ratio=0.35, person_support=True, person_height=0.88,
        head_vivid_ratio=0.64, costume_vivid_ratio=0.22,
        sky_ratio=0.30, green_ratio=0.05, saturation=0.13, contrast=0.40,
    ))
    assert res.primary == "cos", f"实际 {res.primary}（{res.categories[:3]}）"


def test_person_mask_does_not_turn_plain_scene_into_person() -> None:
    """反向回归：分割占比达标但头部没有彩色假发时，不得判成 cos。"""
    res = heuristic_classify(features=_features(
        face_count=0, face_support=False,
        person_ratio=0.20, person_support=True, person_height=0.60,
        head_vivid_ratio=0.05, sky_ratio=0.35, green_ratio=0.30,
    ))
    assert res.primary != "cos", f"实际 {res.primary}（{res.categories[:3]}）"


def test_face_support_blocks_back_view_cos_rule() -> None:
    """v12 回归：已有肤色人脸兜底证据时，不得走「背身 cos」规则。

    否则素色背景的普通人像会被这条规则抢走（曾导致 3 个回归测试失败）。
    """
    res = heuristic_classify(features=_features(
        face_count=0, face_support=True,
        person_ratio=0.38, person_support=True,
        head_vivid_ratio=0.99, skin_ratio=0.20,
    ))
    assert res.primary != "cos", f"实际 {res.primary}（{res.categories[:3]}）"


def test_clip_binary_rescues_cos_from_portrait(monkeypatch: pytest.MonkeyPatch) -> None:
    """v12：CLIP 独立二分高分时，把被判成人像的 cos 扶回 cos。"""
    heur = ClassificationResult(
        categories=[("portrait", 0.6), ("cos", 0.3)],
        face_count=1, face_support=True, cos_evidence=1, contrast=0.42,
    )
    monkeypatch.setattr("photocurator.scoring.classifier.heuristic_classify", lambda _: heur)

    class FakeClip:
        @property
        def available(self) -> bool:
            return True

        def classify(self, _img, _crop=None) -> ClassificationResult:
            return ClassificationResult(
                categories=[("portrait", 0.9), ("cos", 0.1)],
                clip_person=0.80, clip_cos=0.90,
            )

    monkeypatch.setattr("photocurator.scoring.classifier._CLIP", FakeClip())
    monkeypatch.setattr("photocurator.scoring.classifier.person_crop", lambda _: None)
    res = classify_image(make_portrait())
    assert res.primary == "cos", f"实际 {res.primary}"


def test_clip_binary_blocked_by_high_contrast(monkeypatch: pytest.MonkeyPatch) -> None:
    """v12 回归：高反差（展厅灯光）下 CLIP 二分不得扶回 cos。"""
    heur = ClassificationResult(
        categories=[("portrait", 0.6), ("cos", 0.3)],
        face_count=1, face_support=True, cos_evidence=1, contrast=0.62,
    )
    monkeypatch.setattr("photocurator.scoring.classifier.heuristic_classify", lambda _: heur)

    class FakeClip:
        @property
        def available(self) -> bool:
            return True

        def classify(self, _img, _crop=None) -> ClassificationResult:
            return ClassificationResult(
                categories=[("portrait", 0.9), ("cos", 0.1)],
                clip_person=0.80, clip_cos=0.95,
            )

    monkeypatch.setattr("photocurator.scoring.classifier._CLIP", FakeClip())
    monkeypatch.setattr("photocurator.scoring.classifier.person_crop", lambda _: None)
    res = classify_image(make_portrait())
    assert res.primary == "portrait", f"实际 {res.primary}"


def test_clip_binary_blocked_without_face(monkeypatch: pytest.MonkeyPatch) -> None:
    """v12 回归：没有真实人脸时，CLIP 二分不得把照片扶成 cos。"""
    heur = ClassificationResult(
        categories=[("landscape", 0.6), ("cos", 0.2)],
        face_count=0, face_support=False, cos_evidence=0, contrast=0.30,
    )
    monkeypatch.setattr("photocurator.scoring.classifier.heuristic_classify", lambda _: heur)

    class FakeClip:
        @property
        def available(self) -> bool:
            return True

        def classify(self, _img, _crop=None) -> ClassificationResult:
            return ClassificationResult(
                categories=[("landscape", 0.9)],
                clip_person=0.30, clip_cos=0.95,
            )

    monkeypatch.setattr("photocurator.scoring.classifier._CLIP", FakeClip())
    monkeypatch.setattr("photocurator.scoring.classifier.person_crop", lambda _: None)
    res = classify_image(make_portrait())
    assert res.primary != "cos", f"实际 {res.primary}"


# ---------------------------------------------------------------------------
# CLIP 后处理与 ONNX 后端（桌面安装包用）
# ---------------------------------------------------------------------------

def test_clip_preprocess_shape_and_normalisation() -> None:
    """ONNX 后端的预处理：224×224、CHW、CLIP 均值方差归一化。"""
    from photocurator.scoring.classifier import _clip_preprocess

    img = Image.new("RGB", (640, 480), (128, 128, 128))
    arr = _clip_preprocess(img)
    assert arr.shape == (1, 3, 224, 224)
    assert arr.dtype == np.float32
    # 纯灰 128 → (0.502 - mean) / std，三通道各自不同但都是有限值
    assert np.isfinite(arr).all()
    assert abs(float(arr[0, 0].mean()) - (128 / 255 - 0.48145466) / 0.26862954) < 1e-4


def test_clip_preprocess_crops_centre_of_non_square() -> None:
    """短边缩放 + 中心裁剪：竖图应保留中间一条，而不是拉伸变形。"""
    from photocurator.scoring.classifier import _clip_preprocess

    img = Image.new("RGB", (200, 400), (0, 0, 0))
    ImageDraw.Draw(img).rectangle([0, 0, 200, 80], fill=(255, 255, 255))
    arr = _clip_preprocess(img)
    # 缩放后 224×448，中心裁剪取 y∈[112, 336)；顶部白条只到 y≈90，应被整条裁掉
    assert float(arr.max()) < 1.0


def test_clip_prompt_hash_tracks_templates(monkeypatch: pytest.MonkeyPatch) -> None:
    """改提示模板必须改变 hash —— 否则会拿旧文本库算出错误分类。"""
    from photocurator.scoring import classifier as clf

    before = clf.clip_prompt_hash()
    monkeypatch.setattr(clf, "CLASS_FALLBACK_PROMPT", "a totally different fallback prompt")
    assert clf.clip_prompt_hash() != before


def test_clip_decide_falls_back_to_general_on_tie() -> None:
    """top1/top2 势均力敌时落 general，不强行归类。"""
    from photocurator.scoring.classifier import _clip_decide

    keys = ["portrait", "landscape"]
    # 两个类别向量完全相同 → 相似度并列 → advantage=1.0 < 1.05
    class_features = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0]],
                              dtype=np.float32)
    person = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    cos = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    feat = np.array([1.0, 0.0], dtype=np.float32)

    res = _clip_decide(keys, class_features, person, cos, feat, feat)
    assert res.primary == "general"
    assert 0.0 <= res.clip_person <= 1.0
    assert 0.0 <= res.clip_cos <= 1.0


def test_clip_decide_picks_clear_winner() -> None:
    """top1 明显领先时给出具体类别，且二分概率与向量方向一致。"""
    from photocurator.scoring.classifier import _clip_decide

    keys = ["portrait", "landscape"]
    class_features = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]],
                              dtype=np.float32)
    person = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    cos = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    feat = np.array([1.0, 0.0], dtype=np.float32)

    res = _clip_decide(keys, class_features, person, cos, feat, feat)
    assert res.primary == "portrait"
    assert res.clip_person > 0.9
    assert res.clip_cos > 0.9


def test_onnx_backend_unavailable_without_model() -> None:
    """模型文件不存在时优雅降级，不抛异常。"""
    from photocurator.scoring.classifier import ClipOnnxClassifier

    backend = ClipOnnxClassifier(model_name="__definitely_missing__.onnx")
    assert backend.available is False
    assert backend.error
    res = backend.classify(make_portrait())
    assert res.categories == []
    assert res.backend == "unavailable"
    assert backend.embed(make_portrait()) is None


def test_onnx_backend_rejects_stale_text_bank(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """文本库与当前提示模板不一致时必须禁用，而不是静默用旧向量。"""
    import numpy as np

    from photocurator.scoring.classifier import ClipOnnxClassifier

    keys = list(CLASS_PROMPTS.keys())
    n = len(keys)
    np.savez(
        tmp_path / "clip_text_bank.npz",
        class_features=np.zeros((2 * n + 1, 4), dtype=np.float32),
        person_features=np.zeros((2, 4), dtype=np.float32),
        cos_features=np.zeros((2, 4), dtype=np.float32),
        class_keys=np.asarray(keys),
        prompt_hash=np.asarray("stale-hash"),
        model_name=np.asarray("ViT-B-32"),
    )
    (tmp_path / "clip_vitb32_visual_int8.onnx").write_bytes(b"not-a-real-model")
    monkeypatch.setenv("PHOTOCURATOR_CLIP_DIR", str(tmp_path))

    backend = ClipOnnxClassifier()
    assert backend.available is False
    assert "不一致" in (backend.error or "")


def test_get_clip_honours_backend_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """PHOTOCURATOR_CLIP_BACKEND=onnx 时强制走 ONNX 后端（不触发模型加载）。"""
    from photocurator.scoring import classifier as clf

    monkeypatch.setattr(clf, "_CLIP", None)
    monkeypatch.setenv("PHOTOCURATOR_CLIP_BACKEND", "onnx")
    assert isinstance(clf.get_clip(), clf.ClipOnnxClassifier)
