"""生成演示图库（19 张合成照片）。

用途：
- P1~P7 各阶段的冒烟测试素材；
- 分类器准确率回归基线（每张图有已知题材）；
- 连拍分组测试（burst_0/1/2 是同一张图的三次「拍摄」）。

所有图片都是**程序合成**的，不含任何真实照片或版权素材。

运行::

    python demo/make_demo.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = Path(__file__).parent / "photos"


def sky_gradient(w: int, h: int, top: tuple, bottom: tuple) -> Image.Image:
    """竖直渐变天空。"""
    img = Image.new("RGB", (w, h))
    d = ImageDraw.Draw(img)
    for y in range(h):
        t = y / h
        d.line([(0, y), (w, y)],
               fill=tuple(int(top[i] * (1 - t) + bottom[i] * t) for i in range(3)))
    return img


def landscape(rng, blur: bool = False, bright: bool = False) -> Image.Image:
    """风景：渐变天空 + 层叠山峦 + 前景树 + 太阳。"""
    w, h = 800, 533
    img = sky_gradient(w, h, (120, 170, 225), (240, 225, 195))
    d = ImageDraw.Draw(img)
    for color, base in [((90, 110, 120), 380), ((60, 85, 95), 420), ((35, 60, 70), 460)]:
        pts = [(0, h)]
        x = 0
        while x <= w:
            pts.append((x, base + int(rng.integers(-40, 40))))
            x += int(rng.integers(60, 140))
        pts.append((w, h))
        d.polygon(pts, fill=color)
    for _ in range(12):
        x, y = int(rng.integers(0, w)), int(rng.integers(440, 520))
        d.ellipse([x - 18, y - 30, x + 18, y + 10], fill=(25, 60, 35))
    d.ellipse([620, 60, 700, 140], fill=(255, 245, 200))
    if bright:
        img = img.point(lambda v: min(255, int(v * 1.5 + 70)))
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(radius=3.2))
    return img


def portrait(rng, blur: bool = False) -> Image.Image:
    """人像：暗背景 + 肤色面部 + 蓝色身体。"""
    w, h = 700, 900
    img = Image.new("RGB", (w, h), (58, 66, 82))
    d = ImageDraw.Draw(img)
    d.ellipse([120, 90, 580, 550], fill=(226, 190, 165))
    d.ellipse([230, 250, 270, 300], fill=(40, 32, 28))
    d.ellipse([430, 250, 470, 300], fill=(40, 32, 28))
    d.ellipse([300, 370, 400, 440], fill=(190, 120, 115))
    d.ellipse([180, 470, 520, 900], fill=(40, 90, 150))
    for _ in range(60):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        d.ellipse([x, y, x + 6, y + 6], fill=(200, 200, 200))
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(radius=4.0))
    return img


def street(rng, bright: bool = False) -> Image.Image:
    """街拍：楼宇立面 + 窗灯 + 路面标线。"""
    w, h = 800, 533
    img = Image.new("RGB", (w, h), (72, 78, 88))
    d = ImageDraw.Draw(img)
    for i in range(8):
        x = i * 100
        d.rectangle([x, 100 + int(rng.integers(0, 80)), x + 80, 533],
                    fill=(int(rng.integers(40, 110)), int(rng.integers(40, 110)),
                          int(rng.integers(50, 120))))
    for _ in range(40):
        x, y = int(rng.integers(0, w)), int(rng.integers(120, 400))
        d.ellipse([x, y, x + 10, y + 10], fill=(255, int(rng.integers(180, 255)), 90))
    d.rectangle([0, 400, w, 533], fill=(45, 45, 50))
    for i in range(0, w, 60):
        d.rectangle([i, 470, i + 30, 478], fill=(230, 230, 220))
    if bright:
        img = img.point(lambda v: min(255, int(v * 1.4 + 60)))
    return img


def cos(rng) -> Image.Image:
    """Cos 照：紫背景 + 高饱和洋红服装 + 暖妆面。"""
    w, h = 700, 900
    img = Image.new("RGB", (w, h), (140, 120, 200))
    d = ImageDraw.Draw(img)
    d.ellipse([150, 80, 550, 480], fill=(235, 205, 185))
    d.ellipse([240, 230, 275, 265], fill=(60, 40, 90))
    d.ellipse([425, 230, 460, 265], fill=(60, 40, 90))
    d.polygon([(150, 480), (550, 480), (620, 900), (80, 900)], fill=(225, 60, 120))
    for _ in range(30):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        d.ellipse([x, y, x + 8, y + 8], fill=(255, 255, 200))
    return img


def architecture(rng) -> Image.Image:
    """建筑：重复窗格的立面。"""
    w, h = 800, 533
    img = sky_gradient(w, h, (150, 185, 225), (200, 215, 235))
    d = ImageDraw.Draw(img)
    for i in range(5):
        x = 40 + i * 150
        d.rectangle([x, 120, x + 110, 533], fill=(190, 185, 175))
        for ry in range(140, 500, 45):
            for rx in range(x + 12, x + 100, 25):
                d.rectangle([rx, ry, rx + 16, ry + 26], fill=(85, 105, 125))
    return img


def night(rng) -> Image.Image:
    """夜景：黑底 + 散景光点 + 噪点。"""
    w, h = 800, 533
    img = Image.new("RGB", (w, h), (12, 14, 26))
    d = ImageDraw.Draw(img)
    for _ in range(30):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, 300))
        r = int(rng.integers(3, 10))
        d.ellipse([x - r, y - r, x + r, y + r],
                  fill=(255, int(rng.integers(150, 255)), int(rng.integers(60, 140))))
    arr = np.asarray(img, dtype=np.float32) + rng.normal(0, 7, (h, w, 3))
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def build() -> list[tuple[str, Image.Image]]:
    """构造全部演示图片。"""
    rng = np.random.default_rng(20261126)
    specs: list[tuple[str, Image.Image]] = [
        ("landscape_01.jpg", landscape(rng)),
        ("landscape_02.jpg", landscape(rng)),
        ("landscape_blur.jpg", landscape(rng, blur=True)),
        ("landscape_over.jpg", landscape(rng, bright=True)),
        ("portrait_01.jpg", portrait(rng)),
        ("portrait_02.jpg", portrait(rng)),
        ("portrait_blur.jpg", portrait(rng, blur=True)),
        ("cos_01.jpg", cos(rng)),
        ("cos_02.jpg", cos(rng)),
        ("street_01.jpg", street(rng)),
        ("street_02.jpg", street(rng)),
        ("street_over.jpg", street(rng, bright=True)),
        ("arch_01.jpg", architecture(rng)),
        ("arch_02.jpg", architecture(rng)),
        ("night_01.jpg", night(rng)),
        ("night_02.jpg", night(rng)),
    ]
    # 连拍组：3 张几乎相同（用于验证 pHash 分组只出 1 张）
    for i in range(3):
        specs.append((f"burst_{i}.jpg", landscape(rng)))
    return specs


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    specs = build()
    for name, img in specs:
        img.save(OUT / name, "JPEG", quality=92)
    print(f"生成 {len(specs)} 张演示照片 -> {OUT.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
