"""融合层与权重模板的单元测试。"""

from __future__ import annotations

import numpy as np
import pytest

from photocurator.scoring.fusion import (
    AbsoluteNormalizer,
    BatchNormalizer,
    DimensionInput,
    fuse,
    make_normalizer,
    normalize_metric,
    percentile_rank,
    spearman,
)
from photocurator.scoring.templates import DIMENSIONS, TEMPLATES, get_template, mix_weights


def test_normalize_metric_respects_direction() -> None:
    """lower_better 的指标要做反向映射。"""
    assert normalize_metric(50, 0, 100, False) == pytest.approx(0.5)
    assert normalize_metric(50, 0, 100, True) == pytest.approx(0.5)
    assert normalize_metric(80, 0, 100, True) == pytest.approx(0.2)
    assert normalize_metric(20, 0, 100, False) == pytest.approx(0.2)


def test_normalize_metric_handles_bad_input() -> None:
    """缺失或非法量纲返回 None，不抛异常。"""
    assert normalize_metric(None, 0, 100) is None
    assert normalize_metric(50, 0, 0) is None
    assert normalize_metric(50, None, None) is None


def test_percentile_rank_spreads_values() -> None:
    """分位数映射应把值铺开到 0~1。"""
    ranks = percentile_rank([1.0, 2.0, 3.0, 4.0, 5.0])
    assert ranks.min() == pytest.approx(0.0)
    assert ranks.max() == pytest.approx(1.0)
    assert ranks[2] == pytest.approx(0.5)


def test_percentile_rank_handles_ties() -> None:
    """并列值取平均秩，不应崩溃。"""
    ranks = percentile_rank([1.0, 1.0, 1.0, 2.0])
    assert ranks[0] == pytest.approx(ranks[1])
    assert ranks[0] == pytest.approx(ranks[2])


def test_percentile_rank_single_value() -> None:
    """单值时返回 0.5，不除零。"""
    assert percentile_rank([0.7])[0] == pytest.approx(0.5)


def test_batch_normalizer_maps_to_relative_position() -> None:
    """批内分位数：最高的值应映射到接近 1。"""
    norm = BatchNormalizer().fit({"m": [0.1, 0.2, 0.3, 0.4, 0.5]})
    out = norm.transform({"m": 0.5})
    assert out["m"] > 0.9
    out2 = norm.transform({"m": 0.1})
    assert out2["m"] < 0.1


def test_absolute_normalizer_is_batch_independent() -> None:
    """绝对分：同一张照片的分数不随批次成员变化。"""
    norm = AbsoluteNormalizer().fit({"m": [0.1, 0.2, 0.3]})
    base = norm.percentile_of("m", 0.3)
    # 换一批完全不同的照片，同一归一分结果不变
    norm2 = AbsoluteNormalizer().fit({"m": [0.9, 0.95]})
    assert norm2.percentile_of("m", 0.3) == pytest.approx(base)
    assert base == pytest.approx(0.3)
    # 对照：批内分位会因批次多了一张高分照片而重排
    batch_a = BatchNormalizer().fit({"m": [0.1, 0.2, 0.3]})
    batch_b = BatchNormalizer().fit({"m": [0.1, 0.2, 0.3, 0.9]})
    assert batch_a.percentile_of("m", 0.3) != batch_b.percentile_of("m", 0.3)


def test_make_normalizer_mode_and_fallback() -> None:
    """工厂按模式构造，非法配置安全回落到绝对分。"""
    assert isinstance(make_normalizer("absolute"), AbsoluteNormalizer)
    assert isinstance(make_normalizer("percentile"), BatchNormalizer)
    assert isinstance(make_normalizer("typo"), AbsoluteNormalizer)


def test_all_templates_weights_sum_to_one() -> None:
    """每个类别的权重归一化后必须和为 1。"""
    for key, tpl in TEMPLATES.items():
        w = tpl.normalized()
        assert set(w.keys()) == set(DIMENSIONS), f"{key} 维度不全"
        assert sum(w.values()) == pytest.approx(1.0), f"{key} 权重和不为 1"


def test_category_templates_differ_by_focus() -> None:
    """不同类别的权重必须有区分度（风景重构图，人像重技术，cos 重美学）。"""
    landscape = get_template("landscape").normalized()
    portrait = get_template("portrait").normalized()
    cos = get_template("cos").normalized()

    assert landscape["composition"] > landscape["aesthetic"]
    assert portrait["technical"] > portrait["composition"]
    assert cos["aesthetic"] == max(cos.values())


def test_unknown_category_falls_back_to_general() -> None:
    """未知类别回落到 general。"""
    assert get_template("不存在的类别").key == "general"
    assert get_template(None).key == "general"


def test_mix_weights_blends_by_confidence() -> None:
    """多标签混合：置信度高的类别权重更大。"""
    w = mix_weights([("portrait", 0.8), ("cos", 0.2)])
    assert sum(w.values()) == pytest.approx(1.0)
    # portrait 的技术权重(0.35)高于 cos(0.25)，混合后应居中
    assert 0.25 < w["technical"] < 0.35


def test_mix_weights_empty_returns_general() -> None:
    """空分类回落到通用模板。"""
    w = mix_weights([])
    assert w == get_template("general").normalized()


def test_fuse_produces_total_in_range() -> None:
    """融合总分必须落在 0~100。"""
    dims = [DimensionInput(technical=0.9, perceptual=0.8, composition=0.7, aesthetic=0.6)]
    cats = [[("landscape", 0.9)]]
    out = fuse(dims, cats)
    assert 0 <= out[0].total <= 100


def test_fuse_respects_category_weights() -> None:
    """同一条分数在不同类别下总分应不同（证明分类确实驱动评分）。"""
    dims = [DimensionInput(technical=1.0, perceptual=0.0, composition=0.0, aesthetic=0.0)]
    land = fuse(dims, [[("landscape", 1.0)]])[0]
    cos = fuse(dims, [[("cos", 1.0)]])[0]
    # 纯技术分：人像技术权重 0.35 > 风景 0.30 > cos 0.25
    assert land.total > cos.total


def test_fuse_generates_reasons() -> None:
    """低分照片必须给出可解释的扣分原因。"""
    dims = [DimensionInput(
        technical=0.1, perceptual=0.1, composition=0.1, aesthetic=0.1,
        sub_scores={"sharpness": 0.05, "exposure": 0.1, "noise": 0.9,
                    "white_balance": 0.8, "level": 0.7},
    )]
    out = fuse(dims, [[("portrait", 1.0)]])[0]
    assert out.reasons
    assert any("合焦" in r or "曝光" in r for r in out.reasons)


def test_reasons_describe_percentile_without_guessing_cause() -> None:
    """批内分位模式：说明相对位置，不把分位误标成强度分、不臆测成因。"""
    dims = [DimensionInput(
        technical=0.1, perceptual=0.5, composition=0.5, aesthetic=0.5,
        sub_scores={"sharpness": 0.05, "noise": 0.12, "exposure": 0.9,
                    "white_balance": 0.8, "level": 0.7},
    )]
    out = fuse(dims, [[("portrait", 1.0)]], score_mode="percentile")[0]
    text = " ".join(out.reasons)
    assert "本批次后" in text, f"应说明是批内相对位置：{text}"
    assert "/100" not in text, f"不得把分位误标成强度分：{text}"
    assert "高 ISO" not in text and "暗光" not in text and "脱焦" not in text, text


def test_reasons_describe_absolute_score_without_guessing_cause() -> None:
    """绝对分模式：说明绝对分偏低，同样不臆测成因。"""
    dims = [DimensionInput(
        technical=0.1, perceptual=0.5, composition=0.5, aesthetic=0.5,
        sub_scores={"sharpness": 0.05, "noise": 0.12, "exposure": 0.9,
                    "white_balance": 0.8, "level": 0.7},
    )]
    out = fuse(dims, [[("portrait", 1.0)]], score_mode="absolute")[0]
    text = " ".join(out.reasons)
    assert "绝对分偏低" in text, f"应说明是绝对分：{text}"
    assert "本批次" not in text, f"绝对分不应再提批次：{text}"
    assert "高 ISO" not in text and "暗光" not in text and "脱焦" not in text, text


def test_spearman_correlation() -> None:
    """Spearman：完全一致 → 1，完全相反 → -1。"""
    a = [1, 2, 3, 4, 5]
    assert spearman(a, a) == pytest.approx(1.0)
    assert spearman(a, list(reversed(a))) == pytest.approx(-1.0)
    assert spearman(a, [5, 4, 3, 2, 1]) == pytest.approx(-1.0)
