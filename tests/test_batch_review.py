"""批量 AI 点评回归：按筛选条件或多选解析目标，缓存命中不重复计费。"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from photocurator.config import AppConfig
from photocurator.server.api import create_app
from photocurator.storage.db import Database


def _add_photo(db: Database, root: Path, name: str, total: float, category: str = "portrait") -> int:
    src = root / name
    src.write_bytes(b"fake-jpeg-" + name.encode())
    pid = db.upsert_photo(
        {
            "path": str(src), "rel_path": name, "source_root": str(root),
            "size_bytes": src.stat().st_size, "mtime": 0, "sha256": name,
            "phash": None, "width": 100, "height": 100, "format": "jpg",
            "taken_at": None, "thumb_path": None, "decode_error": None,
            "meta_version": 3,
        }
    )
    db.set_assessment(pid, total=total, dims="{}", category=category,
                      group_id=None, is_group_best=1, reasons="[]", template_version="v1")
    return pid


def _cfg_db(tmp_path: Path):
    root = tmp_path / "photos"
    root.mkdir()
    cfg = AppConfig(home=tmp_path / "home", source_dir=root)
    cfg.ensure_dirs()
    return cfg, Database(cfg.db_path), root


def test_review_count_by_filter(tmp_path: Path) -> None:
    cfg, db, root = _cfg_db(tmp_path)
    _add_photo(db, root, "DSC_1111.JPG", 90.0, "cos")
    _add_photo(db, root, "DSC_2222.JPG", 50.0, "portrait")
    _add_photo(db, root, "IMG_3333.JPG", 30.0, "portrait")

    with TestClient(create_app(cfg)) as client:
        # 全部
        r = client.post("/api/review/count", json={"use_filter": True, "scope": "source"})
        assert r.status_code == 200
        assert r.json()["count"] == 3
        assert r.json()["mode"] == "ids"
        # 按分类
        r = client.post("/api/review/count", json={
            "use_filter": True, "scope": "source", "category": "portrait"})
        assert r.json()["count"] == 2
        # 按分数区间
        r = client.post("/api/review/count", json={
            "use_filter": True, "scope": "history", "min_score": 80})
        assert r.json()["count"] == 1
        # 按文件名搜索
        r = client.post("/api/review/count", json={
            "use_filter": True, "scope": "source", "search": "DSC_"})
        assert r.json()["count"] == 2
        # 无匹配
        r = client.post("/api/review/count", json={
            "use_filter": True, "scope": "source", "search": "ZZZ"})
        assert r.json()["count"] == 0


def test_review_count_by_selected_ids(tmp_path: Path) -> None:
    cfg, db, root = _cfg_db(tmp_path)
    p1 = _add_photo(db, root, "a.jpg", 90.0)
    p2 = _add_photo(db, root, "b.jpg", 50.0)
    _add_photo(db, root, "c.jpg", 30.0)

    with TestClient(create_app(cfg)) as client:
        r = client.post("/api/review/count", json={"photo_ids": [p1, p2]})
        assert r.status_code == 200
        assert r.json()["count"] == 2
        assert r.json()["mode"] == "ids"


def test_review_count_topn_mode(tmp_path: Path) -> None:
    """未指定目标时为 Top-N 模式，返回候选总数供前端显示。"""
    cfg, db, root = _cfg_db(tmp_path)
    _add_photo(db, root, "a.jpg", 90.0)
    _add_photo(db, root, "b.jpg", 50.0)

    with TestClient(create_app(cfg)) as client:
        r = client.post("/api/review/count", json={})
        assert r.status_code == 200
        assert r.json()["mode"] == "topn"
        assert r.json()["count"] == 2
