"""评分状态筛选回归：未评分 / 已本地评分 / 已 AI 评分。

覆盖三条链路的一致性：
1. ``/api/photos`` 列表；
2. ``select_photo_rows``（导出、物理删除共用）；
3. 批量点评的筛选模式（``/api/review/count``）。
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from photocurator.config import AppConfig
from photocurator.pipeline.exporter import select_photo_rows
from photocurator.server.api import create_app
from photocurator.storage.db import Database, score_status_sql


def _add_photo(db: Database, tmp_path: Path, name: str, digest: str,
               status: str | None) -> int:
    """status=None 表示不落评分记录；local/ai 分别写入对应来源。"""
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
    if status is None:
        return pid
    db.set_assessment(pid, total=72.0, dims="{}", category="general",
                      group_id=None, is_group_best=None, reasons="[]",
                      template_version="v1")
    if status == "ai":
        db.apply_llm_score(pid, total=80.0, dims="{}")
    return pid


def _cfg_db(tmp_path: Path):
    cfg = AppConfig(home=tmp_path / "home", source_dir=tmp_path)
    cfg.ensure_dirs()
    return cfg, Database(cfg.db_path)


def _seed(tmp_path: Path):
    """用 create_app 内部的 db 实例写入，避免多连接快照差异影响断言。"""
    cfg, _ = _cfg_db(tmp_path)
    app = create_app(cfg)
    db = app.state.pc.db
    _add_photo(db, tmp_path, "unscored.jpg", "s0", None)
    _add_photo(db, tmp_path, "local.jpg", "s1", "local")
    _add_photo(db, tmp_path, "ai.jpg", "s2", "ai")
    return cfg, db, app


def test_score_status_sql_semantics() -> None:
    """SQL 片段：unscored 看 total，ai 看 llm_blend，local 兼容历史空值。"""
    sql, params = score_status_sql("unscored")
    assert sql == "a.total IS NULL" and params == []
    sql, params = score_status_sql("ai")
    assert "llm_blend" in params and "score_source" in sql
    assert "total IS NOT NULL" in sql
    sql, params = score_status_sql("local")
    assert "COALESCE" in sql and "total IS NOT NULL" in sql
    # 未知值/空值不做任何过滤，避免误伤
    assert score_status_sql(None) == ("", [])
    assert score_status_sql("bogus") == ("", [])


def test_list_photos_by_score_status(tmp_path: Path) -> None:
    cfg, db, app = _seed(tmp_path)
    with TestClient(app) as client:
        r = client.get("/api/photos", params={"scope": "source", "score_status": "unscored"})
        assert r.status_code == 200
        assert [x["name"] for x in r.json()["items"]] == ["unscored.jpg"]

        r = client.get("/api/photos", params={"scope": "source", "score_status": "local"})
        assert [x["name"] for x in r.json()["items"]] == ["local.jpg"]

        r = client.get("/api/photos", params={"scope": "source", "score_status": "ai"})
        assert [x["name"] for x in r.json()["items"]] == ["ai.jpg"]

        # 不传 / 传空：全部返回
        assert client.get("/api/photos", params={"scope": "source"}).json()["total"] == 3
        assert client.get("/api/photos", params={
            "scope": "source", "score_status": "",
        }).json()["total"] == 3


def test_select_photo_rows_matches_list(tmp_path: Path) -> None:
    """导出/删除与列表必须使用同一套评分状态条件。"""
    cfg, db, app = _seed(tmp_path)
    for status, expected in (
        ("unscored", "unscored.jpg"),
        ("local", "local.jpg"),
        ("ai", "ai.jpg"),
    ):
        rows = select_photo_rows(db, tmp_path, scope="source", score_status=status)
        assert [Path(r["rel_path"]).name for r in rows] == [expected]


def test_review_count_by_score_status(tmp_path: Path) -> None:
    """批量点评按未评分筛选时，只命中未评分照片。"""
    cfg, db, app = _seed(tmp_path)
    with TestClient(app) as client:
        r = client.post("/api/review/count", json={
            "use_filter": True, "scope": "source", "score_status": "unscored",
        })
        assert r.status_code == 200
        assert r.json()["count"] == 1
