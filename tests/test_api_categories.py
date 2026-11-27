"""分类计数接口回归：计数必须基于全库，不随当前过滤条件变化。

原实现用过滤后的 photos 列表在前端统计，点进某个分类标签后
其他分类数量全部变成 0；改为后端按 assessments 全量分组统计。
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from photocurator.config import AppConfig
from photocurator.server.api import create_app
from photocurator.storage.db import Database
from tests.test_pipeline import make_test_image


def _seed_photo(db: Database, src: Path, root: Path, rel: str) -> int:
    make_test_image(src, int(rel[0]) if rel[0].isdigit() else 1)
    pid = db.upsert_photo({
        "path": str(src), "rel_path": rel, "source_root": str(root),
        "size_bytes": src.stat().st_size, "mtime": src.stat().st_mtime,
        "sha256": rel, "phash": None, "width": 320, "height": 240,
        "format": "jpg", "thumb_path": None, "decode_error": None,
        "meta_version": 3,
    })
    db.execute(
        "INSERT INTO assessments(photo_id, total, dims, category, is_group_best, "
        "template_version, updated_at) VALUES(?,?,?,?,NULL,'T-test',strftime('%s','now'))",
        (pid, 60.0, "{}", "portrait" if "a" in rel else "landscape"),
    )
    return pid


def test_category_counts_ignore_filter(tmp_path: Path) -> None:
    root = tmp_path / "photos"
    root.mkdir()
    cfg = AppConfig(home=tmp_path / "home", source_dir=root)
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    _seed_photo(db, root / "a1.jpg", root, "a1.jpg")
    _seed_photo(db, root / "a2.jpg", root, "a2.jpg")
    _seed_photo(db, root / "b1.jpg", root, "b1.jpg")

    app = create_app(cfg)
    with TestClient(app) as client:
        # 未过滤时三类计数正确
        all_counts = client.get("/api/category-counts").json()
        assert all_counts["portrait"] == 2
        assert all_counts["landscape"] == 1

        # 关键回归：请求列表时带 category 过滤，分类计数接口仍返回全量
        filtered = client.get("/api/photos?category=portrait").json()
        assert filtered["total"] == 2
        counts_after = client.get("/api/category-counts").json()
        assert counts_after == all_counts, "分类计数不应随列表过滤条件变化"
