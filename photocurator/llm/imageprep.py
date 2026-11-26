"""图片压缩流水线：大模型送图前的预处理。

MiniMax 限制：单图 ≤ 10 MB、请求体 ≤ 64 MB。相机原图（6000×4000 的 JPEG 常见 8~15 MB）
直接 base64 会超标，且浪费 token。

策略（阶梯降档）：
1. 长边缩到 1568 px（JPEG q85）—— 通常 < 1 MB；
2. 若仍 > 8 MB，逐级降到 1280 / 1024 并提高压缩率；
3. 仍超限则最后兜底降到 768 px。
"""

from __future__ import annotations

import base64
import io
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

#: 阶梯降档配置：(长边, JPEG 质量)
_FALLBACK_STEPS: tuple[tuple[int, int], ...] = (
    (1568, 85),
    (1280, 80),
    (1024, 75),
    (768, 70),
)


@dataclass(slots=True)
class PreparedImage:
    """压缩后的图片。"""

    b64: str
    bytes_len: int
    edge: int
    quality: int
    steps: int

    def as_dict(self) -> dict[str, object]:
        return {
            "bytes": self.bytes_len,
            "edge": self.edge,
            "quality": self.quality,
            "steps": self.steps,
        }


def encode_prepared(
    img: Image.Image,
    max_bytes: int = 8 * 1024 * 1024,
    steps: tuple[tuple[int, int], ...] = _FALLBACK_STEPS,
) -> PreparedImage:
    """把 PIL 图像压到满足体积限制并返回 base64。"""
    work = img.convert("RGB")
    last: tuple[bytes, int, int] | None = None

    for i, (edge, quality) in enumerate(steps):
        resized = work.copy()
        resized.thumbnail((edge, edge), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        resized.save(buf, "JPEG", quality=quality, optimize=True)
        data = buf.getvalue()
        last = (data, edge, quality)
        if len(data) <= max_bytes:
            return PreparedImage(
                b64=base64.b64encode(data).decode("ascii"),
                bytes_len=len(data),
                edge=edge,
                quality=quality,
                steps=i + 1,
            )

    assert last is not None
    data, edge, quality = last
    return PreparedImage(
        b64=base64.b64encode(data).decode("ascii"),
        bytes_len=len(data),
        edge=edge,
        quality=quality,
        steps=len(steps),
    )


def prepare_path(path: Path | str, max_bytes: int = 8 * 1024 * 1024) -> PreparedImage:
    """从文件路径读取并压缩。"""
    from ..pipeline.scanner import open_image

    img = open_image(Path(path))
    try:
        return encode_prepared(img, max_bytes=max_bytes)
    finally:
        img.close()
