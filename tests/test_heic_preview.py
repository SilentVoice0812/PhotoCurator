"""HEIC/HEIF 全屏预览回归测试。

样本来源：
- ``samples/heic_external/`` 下的公开 HEIF 一致性样本（nokiatech/heif_conformance）
  与 pillow-heif 生成的 .heic/.heif 文件（目录已 gitignore）。
- 没有 pillow-heif 或没有样本时自动跳过；有样本时走完整
  open_image → JPEG 高质量缓存 → /api/preview 链路。
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

pytest.importorskip("pillow_heif")

from photocurator.config import AppConfig  # noqa: E402
from photocurator.pipeline.scanner import open_image  # noqa: E402
from photocurator.server.api import create_app  # noqa: E402
from photocurator.storage.db import Database  # noqa: E402

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "samples" / "heic_external"
SAMPLES = (
    sorted(p for p in SAMPLE_DIR.glob("*") if p.is_file() and p.suffix.lower() in {".heic", ".heif"})
    if SAMPLE_DIR.exists()
    else []
)

pytestmark = pytest.mark.skipif(not SAMPLES, reason="将 HEIC/HEIF 样本放到 samples/heic_external/ 后执行")


@pytest.mark.parametrize("src", SAMPLES, ids=lambda p: p.suffix.lower() + ":" + p.stem)
def test_real_heic_preview_via_api(src: Path, tmp_path: Path) -> None:
    """HEIC/HEIF 经 pillow-heif 解码转成原分辨率 JPEG，并写入 _hq 缓存。"""
    with open_image(src) as decoded:
        expected_size = decoded.size

    cfg = AppConfig(home=tmp_path / "home", source_dir=tmp_path)
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    digest = hashlib.sha1(str(src).encode("utf-8")).hexdigest()
    pid = db.upsert_photo(
        {
            "path": str(src),
            "rel_path": src.name,
            "source_root": str(src.parent),
            "size_bytes": src.stat().st_size,
            "mtime": src.stat().st_mtime,
            "sha256": digest,
            "phash": None,
            "width": expected_size[0],
            "height": expected_size[1],
            "format": src.suffix.lower().lstrip("."),
            "thumb_path": None,
            "decode_error": None,
            "meta_version": 3,
        }
    )

    client = TestClient(create_app(cfg))
    with client:
        r = client.get(f"/api/preview/{pid}")
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("image/jpeg")
    with Image.open(io.BytesIO(r.content)) as preview:
        assert preview.format == "JPEG"
        assert preview.size == expected_size

    cached = cfg.thumb_dir / "preview" / f"{digest}_hq.jpg"
    assert cached.exists()
    with Image.open(cached) as saved:
        assert saved.size == expected_size


def test_heif_plugin_registered() -> None:
    """scanner 导入时必须注册 HEIF opener，否则 open_image 会走 PIL 默认失败分支。"""
    from photocurator.pipeline.scanner import _HAS_HEIF

    assert _HAS_HEIF is True
