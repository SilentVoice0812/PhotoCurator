"""文件名模糊搜索回归：列表 / 导出 / 删除共用同一筛选条件。"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from photocurator.config import AppConfig
from photocurator.pipeline.exporter import select_photo_rows
from photocurator.server.api import create_app
from photocurator.storage.db import Database


def _add_photo(db: Database, tmp_path: Path, name: str, digest: str) -> int:
    src = tmp_path / name
    src.write_bytes(b"fake-jpeg-" + name.encode())
    pid = db.upsert_photo(
        {
            "path": str(src), "rel_path": name, "source_root": str(tmp_path),
            "size_bytes": src.stat().st_size, "mtime": 0, "sha256": digest,
            "phash": None, "width": 100, "height": 100, "format": "jpg",
            "taken_at": None, "thumb_path": None, "decode_error": None,
            "meta_version": 3,
        }
    )
    db.set_assessment(pid, total=50.0, dims="{}", category="portrait",
                      group_id=None, is_group_best=1, reasons="[]", template_version="v1")
    return pid


def _cfg_db(tmp_path: Path):
    cfg = AppConfig(home=tmp_path / "home", source_dir=tmp_path)
    cfg.ensure_dirs()
    return cfg, Database(cfg.db_path)


def test_select_photo_rows_search_is_case_insensitive_and_substring(tmp_path: Path) -> None:
    cfg, db = _cfg_db(tmp_path)
    _add_photo(db, tmp_path, "DSC_9485.JPG", "s1")
    _add_photo(db, tmp_path, "dsc_9664.jpg", "s2")
    _add_photo(db, tmp_path, "IMG_0001.JPG", "s3")

    # 子串 + 大小写不敏感
    rows = select_photo_rows(db, tmp_path, scope="source", search="dsc_")
    assert len(rows) == 2
    # 指定更精确的子串
    assert len(select_photo_rows(db, tmp_path, scope="source", search="9485")) == 1
    # 空搜索等于不过滤
    assert len(select_photo_rows(db, tmp_path, scope="source", search="  ")) == 3
    # 无匹配
    assert select_photo_rows(db, tmp_path, scope="source", search="zzzz") == []


def test_select_photo_rows_search_escapes_wildcards(tmp_path: Path) -> None:
    cfg, db = _cfg_db(tmp_path)
    _add_photo(db, tmp_path, "DSC_9485.JPG", "w1")
    _add_photo(db, tmp_path, "DSC_9664.JPG", "w2")

    # 用户输入的下划线应作为字面量，而非 SQL 通配符
    assert len(select_photo_rows(db, tmp_path, scope="source", search="DSC_9485")) == 1
    assert len(select_photo_rows(db, tmp_path, scope="source", search="DSC_")) == 2
    # 百分号无匹配时不应匹配全部
    assert select_photo_rows(db, tmp_path, scope="source", search="%") == []


def test_list_photos_api_search(tmp_path: Path) -> None:
    cfg, db = _cfg_db(tmp_path)
    _add_photo(db, tmp_path, "DSC_9485.JPG", "a1")
    _add_photo(db, tmp_path, "IMG_0001.JPG", "a2")

    app = create_app(cfg)
    with TestClient(app) as client:
        r = client.get("/api/photos", params={"scope": "source", "search": "9485"})
        assert r.status_code == 200
        assert r.json()["total"] == 1
        assert r.json()["items"][0]["name"] == "DSC_9485.JPG"
