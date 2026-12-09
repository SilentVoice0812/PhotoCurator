"""真实相机 RAW 素材的全屏预览回归测试。

素材来自 raw.pixls.us 的 CC0 样本镜像：
https://github.com/tellodaniel/revelraw-sample-raw-files/releases
下载后放到 ``samples/raw_external/``（该目录已 gitignore）。没有素材时自动跳过，
有素材时逐个走完整的 open_image → JPEG 高质量缓存 → /api/preview 链路。
"""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from photocurator.config import AppConfig
from photocurator.pipeline.scanner import RAW_EXTENSIONS, open_image
from photocurator.server.api import create_app
from photocurator.storage.db import Database

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "samples" / "raw_external"
SAMPLES = (
    sorted(p for p in SAMPLE_DIR.glob("*") if p.is_file() and p.suffix.lower() in RAW_EXTENSIONS)
    if SAMPLE_DIR.exists()
    else []
)

pytestmark = pytest.mark.skipif(
    not SAMPLES,
    reason="将各品牌 RAW 样本放到 samples/raw_external/ 后才会执行",
)


@pytest.mark.parametrize("src", SAMPLES, ids=lambda p: p.suffix.lower() + ":" + p.stem)
def test_real_raw_preview_via_api(src: Path, tmp_path: Path) -> None:
    """每种底片都能转出与原尺寸一致的 JPEG，并写入 _hq 缓存。"""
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
