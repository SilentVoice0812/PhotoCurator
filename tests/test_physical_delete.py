"""物理删除器与接口回归测试。"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from photocurator.config import AppConfig
from photocurator.pipeline.deleter import build_delete_plan, execute_delete
from photocurator.server.api import create_app
from photocurator.storage.db import Database


def _add_photo(db: Database, tmp_path: Path, name: str, digest: str,
               total: float = 50.0, category: str = "portrait") -> tuple[int, Path]:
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
    db.set_assessment(pid, total=total, dims="{}", category=category,
                      group_id=None, is_group_best=1, reasons="[]", template_version="v1")
    return pid, src


def _cfg_db(tmp_path: Path):
    cfg = AppConfig(home=tmp_path / "home", source_dir=tmp_path)
    cfg.ensure_dirs()
    return cfg, Database(cfg.db_path)


def test_delete_plan_and_execute_removes_file_and_db_row(tmp_path: Path) -> None:
    cfg, db = _cfg_db(tmp_path)
    pid, src = _add_photo(db, tmp_path, "a.jpg", "del1")

    plan = build_delete_plan(db, tmp_path, selected_ids=[pid], scope="source")
    assert plan.count == 1
    result = execute_delete(db, plan)
    assert result.deleted == 1
    assert result.db_removed == 1
    assert not src.exists()
    assert db.query_one("SELECT id FROM photos WHERE id=?", (pid,)) is None


def test_delete_plan_respects_score_filter(tmp_path: Path) -> None:
    cfg, db = _cfg_db(tmp_path)
    low, _ = _add_photo(db, tmp_path, "low.jpg", "dlow", total=10)
    high, _ = _add_photo(db, tmp_path, "high.jpg", "dhigh", total=90)
    plan = build_delete_plan(db, tmp_path, min_score=80, scope="source")
    assert [i.photo_id for i in plan.items] == [high]


def test_delete_raw_matches_by_stem(tmp_path: Path) -> None:
    cfg, db = _cfg_db(tmp_path)
    pid, _ = _add_photo(db, tmp_path, "DSC_0001.JPG", "draw1")
    raw_dir = tmp_path / "NEF"
    raw_dir.mkdir()
    raw = raw_dir / "DSC_0001.NEF"
    raw.write_bytes(b"fake-nef")

    plan = build_delete_plan(db, tmp_path, selected_ids=[pid], scope="source",
                             delete_raw=True, raw_source_dir=str(raw_dir))
    assert plan.raw_count == 1
    assert plan.raw_items[0].path == raw
    result = execute_delete(db, plan)
    assert result.raw_deleted == 1
    assert not raw.exists()


def test_delete_plan_missing_raw_dir_records_conflict(tmp_path: Path) -> None:
    cfg, db = _cfg_db(tmp_path)
    pid, _ = _add_photo(db, tmp_path, "x.jpg", "dx")
    plan = build_delete_plan(db, tmp_path, selected_ids=[pid], scope="source",
                             delete_raw=True, raw_source_dir=str(tmp_path / "none"))
    assert plan.raw_count == 0
    assert plan.raw_missing and "底片目录不存在" in plan.raw_missing[0]


def test_delete_api_requires_confirm(tmp_path: Path) -> None:
    cfg, db = _cfg_db(tmp_path)
    pid, src = _add_photo(db, tmp_path, "api.jpg", "dapi")
    with TestClient(create_app(cfg)) as client:
        # plan 不删文件
        r = client.post("/api/delete/plan", json={"selected_ids": [pid], "scope": "source"})
        assert r.status_code == 200
        assert r.json()["count"] == 1
        assert src.exists()
        # run 未确认 → 400
        r = client.post("/api/delete/run", json={"selected_ids": [pid], "scope": "source"})
        assert r.status_code == 400
        assert src.exists()
        # 确认后删除
        r = client.post("/api/delete/run", json={
            "selected_ids": [pid], "scope": "source", "confirm": True,
        })
        assert r.status_code == 200
        assert r.json()["deleted"] == 1
        assert not src.exists()


def test_delete_api_delete_raw_requires_path(tmp_path: Path) -> None:
    cfg, db = _cfg_db(tmp_path)
    pid, _ = _add_photo(db, tmp_path, "r.jpg", "dr")
    with TestClient(create_app(cfg)) as client:
        r = client.post("/api/delete/plan", json={
            "selected_ids": [pid], "scope": "source", "delete_raw": True,
        })
        assert r.status_code == 400
