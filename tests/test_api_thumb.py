"""缩略图按需生成回归测试。"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from photocurator.config import AppConfig
from photocurator.server.api import create_app
from photocurator.storage.db import Database
from tests.test_pipeline import make_test_image


def test_thumb_endpoint_generates_missing_thumbnail(tmp_path: Path) -> None:
    src = tmp_path / "photo.jpg"
    make_test_image(src, 3)
    cfg = AppConfig(home=tmp_path / "home", source_dir=tmp_path)
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    pid = db.upsert_photo(
        {
            "path": str(src), "rel_path": "photo.jpg", "source_root": str(tmp_path),
            "size_bytes": src.stat().st_size, "mtime": src.stat().st_mtime,
            "sha256": "abc123", "phash": None, "width": 320, "height": 240,
            "format": "jpg", "thumb_path": None, "decode_error": None,
            "meta_version": 3,
        }
    )
    with TestClient(create_app(cfg)) as client:
        r = client.get(f"/api/thumb/{pid}")
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("image/jpeg")
    row = db.query_one("SELECT thumb_path FROM photos WHERE id=?", (pid,))
    assert row and row["thumb_path"]
    assert Path(row["thumb_path"]).exists()
