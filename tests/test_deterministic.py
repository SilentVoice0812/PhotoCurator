"""L1 确定性算法的单元测试。

用合成图片构造已知缺陷（模糊 / 过曝 / 欠曝 / 噪声 / 倾斜），
断言算子能检出。这是 P2 的验收依据。
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from photocurator.scoring.deterministic import (
    analyze_image,
    compute_exposure,
    compute_noise,
    compute_sharpness,
    compute_white_balance,
    template_suggestions,
)


def make_scene(width: int = 640, height: int = 480) -> Image.Image:
    """构造一张有细节的测试图（棋盘 + 圆形 + 线条）。"""
    img = Image.new("RGB", (width, height), (120, 130, 140))
    draw = ImageDraw.Draw(img)
    # 棋盘
    cell = 20
    for i in range(0, width, cell):
        for j in range(0, height, cell):
            if (i // cell + j // cell) % 2 == 0:
                draw.rectangle([i, j, i + cell - 1, j + cell - 1], fill=(40, 45, 55))
    # 高对比圆形
    draw.ellipse([width // 3, height // 4, 2 * width // 3, 2 * height // 3],
                 fill=(240, 60, 40))
    # 细线
    for k in range(0, width, 7):
        draw.line([(k, 0), (k, height)], fill=(250, 250, 250), width=1)
    return img


def test_sharpness_detects_blur() -> None:
    """模糊图的合焦分必须显著低于清晰图。"""
    sharp = make_scene()
    blurred = sharp.filter(ImageFilter.GaussianBlur(radius=4.0))

    s_sharp, _ = compute_sharpness(np.asarray(sharp.convert("L"), dtype=np.uint8))
    s_blur, _ = compute_sharpness(np.asarray(blurred.convert("L"), dtype=np.uint8))

    assert s_sharp > s_blur, f"清晰图分 {s_sharp} 应高于模糊图 {s_blur}"
    assert s_blur < 0.35, f"模糊图合焦分应低于 0.35，实际 {s_blur}"


def test_exposure_detects_overexposure() -> None:
    """过曝图的高光占比必须被检出，且曝光分低于正常图。"""
    normal = make_scene()
    overexposed = normal.point(lambda v: min(255, int(v * 1.6 + 90)))

    e_normal, bias_n, hl_n, _, _ = compute_exposure(np.asarray(normal.convert("L"), dtype=np.uint8))
    e_over, bias_o, hl_o, _, _ = compute_exposure(np.asarray(overexposed.convert("L"), dtype=np.uint8))

    assert hl_o > hl_n, "过曝图高光像素占比应更高"
    assert e_over < e_normal, "过曝图曝光分应更低"
    assert bias_o > bias_n, "过曝图 EV 偏差应更正"


def test_exposure_detects_underexposure() -> None:
    """欠曝图的欠曝占比必须被检出。"""
    normal = make_scene()
    dark = normal.point(lambda v: int(v * 0.18))

    _, _, _, sh_n, _ = compute_exposure(np.asarray(normal.convert("L"), dtype=np.uint8))
    _, _, _, sh_d, _ = compute_exposure(np.asarray(dark.convert("L"), dtype=np.uint8))

    assert sh_d > sh_n, "欠曝图暗部占比应更高"
    assert sh_d > 0.3, f"欠曝图暗部占比应超过 30%，实际 {sh_d:.2f}"


def test_noise_detects_noise() -> None:
    """加噪图的噪声分必须低于干净图。"""
    clean = make_scene()
    arr = np.asarray(clean.convert("L"), dtype=np.float32)
    rng = np.random.default_rng(42)
    noisy = Image.fromarray(
        np.clip(arr + rng.normal(0, 18, arr.shape), 0, 255).astype(np.uint8)
    )

    n_clean = compute_noise(np.asarray(clean.convert("L"), dtype=np.uint8))
    n_noisy = compute_noise(np.asarray(noisy.convert("L"), dtype=np.uint8))

    assert n_noisy < n_clean, f"噪声图分 {n_noisy} 应低于干净图 {n_clean}"
    assert n_noisy < 0.75


def test_smooth_portrait_not_flagged_as_noisy() -> None:
    """平滑人像（纹理少但无噪声）不得被误判为噪声偏重。

    历史 bug：旧实现用整体活动度 detail_factor 惩罚低纹理图，把干净人像
    的噪声分砍到 0.25；且加噪后活动度上升反而让分数升高（逻辑颠倒）。
    """
    import cv2

    rng = np.random.default_rng(7)
    # 大面积柔和肤色 + 虚化背景：平滑但几乎没有噪声
    portrait = np.full((600, 600), 150, np.uint8)
    cv2.ellipse(portrait, (300, 260), (90, 120), 0, 0, 360, 180, -1)
    cv2.ellipse(portrait, (300, 230), (95, 60), 0, 0, 360, 90, -1)
    portrait = cv2.GaussianBlur(portrait, (0, 0), 3)

    clean = compute_noise(portrait)
    noisy = compute_noise(
        np.clip(portrait.astype(np.int16) + rng.normal(0, 8, portrait.shape), 0, 255).astype(np.uint8)
    )
    assert clean >= 0.85, f"干净平滑人像噪声分应很高，实际 {clean}"
    assert noisy < clean, f"加噪后噪声分应下降：{noisy} 应 < {clean}"


def test_noise_suggestion_does_not_guess_iso() -> None:
    """降噪建议只描述批内相对位置，不臆测高 ISO / 暗光成因。"""
    metrics = analyze_image(make_scene())
    suggestions = template_suggestions(metrics, sharpness_percentile=0.9, noise_percentile=0.1)
    noise_sugs = [s for s in suggestions if s.param == "降噪"]
    assert noise_sugs, "批内后 10% 应给出降噪建议"
    for s in noise_sugs:
        assert "高 ISO" not in s.reason and "暗光" not in s.reason


def test_white_balance_detects_color_cast() -> None:
    """偏色图的色偏分必须低于中性图。"""
    neutral = make_scene()
    arr = np.asarray(neutral, dtype=np.float32)
    cast = Image.fromarray(np.clip(arr * np.array([1.25, 1.0, 0.78]), 0, 255).astype(np.uint8))

    wb_neutral, cast_neutral = compute_white_balance(np.asarray(neutral, dtype=np.uint8))
    wb_cast, cast_val = compute_white_balance(np.asarray(cast, dtype=np.uint8))

    assert cast_val > cast_neutral, "偏色图的色偏强度应更高"
    assert wb_cast < wb_neutral, "偏色图白平衡分应更低"


def test_analyze_image_returns_all_metrics() -> None:
    """analyze_image 必须产出全部 5 个指标。"""
    m = analyze_image(make_scene())
    d = m.as_dict()
    for key in ("sharpness", "exposure", "noise", "white_balance", "level"):
        assert key in d
        assert 0.0 <= d[key] <= 1.0, f"{key} 应在 0~1，实际 {d[key]}"


def test_template_suggestions_generates_actionable_items() -> None:
    """模板化建议必须给出 param/value，且与缺陷对应。"""
    m = analyze_image(make_scene().point(lambda v: min(255, int(v * 1.6 + 90))))
    suggestions = template_suggestions(m, sharpness_percentile=0.1, noise_percentile=0.1)

    assert suggestions, "过曝图应产生至少一条建议"
    for s in suggestions:
        assert s.param and s.value, "每条建议必须有参数名和值"
        assert s.reason, "每条建议必须有可解释依据"

    params = {s.param for s in suggestions}
    assert "曝光" in params or "高光" in params, f"过曝图应给出曝光/高光建议，实际 {params}"


def test_analyze_path_handles_real_file(tmp_path) -> None:
    """从文件路径读取也应正常工作。"""
    from photocurator.scoring.deterministic import analyze_path

    p = tmp_path / "test.jpg"
    make_scene().save(p, "JPEG", quality=92)
    m = analyze_path(p)
    assert m.sharpness > 0
