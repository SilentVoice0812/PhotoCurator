"""批量读写与事务的回归测试。

覆盖本轮性能优化引入的新接口，锁死「行为与逐条写法一致」这件事：
- ``transaction()``：合并提交、嵌套只在最外层落盘、异常回滚；
- ``set_scores_bulk`` / ``get_scores_bulk``：与逐条 set_score 等价，且能取到最新版；
- ``get_classifications_bulk`` / ``get_overrides_bulk`` / ``latest_llm_reviews_bulk``：
  与逐张查询结果一致；
- ``set_assessment`` 的溯源关键字：``_UNSET`` 保持原值、``None`` 显式写 NULL；
- ``set_assessment_group_flags``：只动分组两列，不重写 dims/reasons；
- 重启后 ``source_root`` 必须按保存的源目录恢复（旧实现会被重置成 None）。
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from photocurator.config import AppConfig
from photocurator.server.api import create_app
from photocurator.storage.db import Database


def _db(tmp_path: Path) -> Database:
    return Database(tmp_path / "home" / "test.db")


def _photo(db: Database, tmp_path: Path, name: str = "a.jpg") -> int:
    src = tmp_path / name
    src.write_bytes(b"fake")
    return db.upsert_photo({
        "path": str(src), "rel_path": name, "source_root": str(tmp_path),
        "size_bytes": 4, "mtime": 0, "sha256": name, "phash": None,
        "width": 10, "height": 10, "format": "jpg", "taken_at": None,
        "thumb_path": None, "decode_error": None, "meta_version": 3,
    })


def test_transaction_commits_once_and_rolls_back(tmp_path: Path) -> None:
    db = _db(tmp_path)
    pid = _photo(db, tmp_path)

    with db.transaction():
        db.set_score(pid, "sharpness", 0.5, 0.0, 1.0, False, "v1")
        db.set_score(pid, "exposure", 0.6, 0.0, 1.0, False, "v1")
    assert db.scalar("SELECT COUNT(*) FROM scores") == 2

    # 异常必须整体回滚：一条都不该留下
    with pytest.raises(RuntimeError):
        with db.transaction():
            db.set_score(pid, "noise", 0.7, 0.0, 1.0, False, "v1")
            raise RuntimeError("boom")
    assert db.scalar("SELECT COUNT(*) FROM scores WHERE metric='noise'") == 0
    db.close()


def test_nested_transaction_commits_at_outermost(tmp_path: Path) -> None:
    db = _db(tmp_path)
    pid = _photo(db, tmp_path)

    with db.transaction():
        db.set_score(pid, "sharpness", 0.5, 0.0, 1.0, False, "v1")
        with db.transaction():
            db.set_score(pid, "exposure", 0.6, 0.0, 1.0, False, "v1")
        # 内层退出后仍未提交，外层回滚应把两条都撤掉
        assert db._in_tx is True
    assert db.scalar("SELECT COUNT(*) FROM scores") == 2

    with pytest.raises(RuntimeError):
        with db.transaction():
            with db.transaction():
                db.set_score(pid, "noise", 0.7, 0.0, 1.0, False, "v1")
            raise RuntimeError("boom")
    assert db.scalar("SELECT COUNT(*) FROM scores WHERE metric='noise'") == 0
    db.close()


def test_set_scores_bulk_matches_set_score(tmp_path: Path) -> None:
    db = _db(tmp_path)
    pid = _photo(db, tmp_path)
    db.set_scores_bulk([
        (pid, "sharpness", 0.5, 0.0, 1.0, False, "v1"),
        (pid, "exposure", 0.6, None, None, True, "v1"),
    ])
    rows = db.get_scores(pid, "v1")
    assert rows["sharpness"]["raw_value"] == 0.5
    assert rows["exposure"]["lower_better"] == 1
    assert rows["exposure"]["score_min"] is None

    # 同一主键再写一次 = 覆盖（与 set_score 的 upsert 语义一致）
    db.set_scores_bulk([(pid, "sharpness", 0.9, 0.0, 1.0, False, "v1")])
    assert db.get_scores(pid, "v1")["sharpness"]["raw_value"] == 0.9
    db.close()


def test_get_scores_bulk_picks_latest_version(tmp_path: Path) -> None:
    db = _db(tmp_path)
    pid = _photo(db, tmp_path)
    db.set_score(pid, "sharpness", 0.1, 0.0, 1.0, False, "v1")
    db.set_score(pid, "sharpness", 0.8, 0.0, 1.0, False, "v2")
    db.set_score(pid, "noise", 0.3, 0.0, 1.0, False, "v1")

    got = db.get_scores_bulk([pid], latest=True)
    assert got[pid]["sharpness"]["raw_value"] == 0.8
    assert got[pid]["noise"]["raw_value"] == 0.3

    only_v1 = db.get_scores_bulk([pid], version="v1", latest=False)
    assert only_v1[pid]["sharpness"]["raw_value"] == 0.1

    # 指标过滤：不该带回 noise
    filtered = db.get_scores_bulk([pid], metrics=("sharpness",))
    assert set(filtered[pid]) == {"sharpness"}
    db.close()


def test_bulk_classifications_overrides_and_reviews(tmp_path: Path) -> None:
    db = _db(tmp_path)
    p1 = _photo(db, tmp_path, "a.jpg")
    p2 = _photo(db, tmp_path, "b.jpg")
    db.set_classification(p1, [("portrait", 0.8), ("general", 0.2)], "v1")
    db.set_override(p1, decision="keep", category="portrait")
    db.set_llm_review(p1, "m1", "pv1", {"dimensions": {"technical": 70}}, None, 1, 1)
    db.set_llm_review(p1, "m2", "pv2", {"dimensions": {"technical": 90}}, None, 1, 1)

    cls = db.get_classifications_bulk([p1, p2], "v1")
    assert [r["category"] for r in cls[p1]] == ["portrait", "general"]
    assert cls.get(p2, []) == []

    ov = db.get_overrides_bulk([p1, p2])
    assert ov[p1]["decision"] == "keep" and p2 not in ov

    latest = db.latest_llm_reviews_bulk([p1, p2])
    assert latest[p1]["model"] == "m2"  # 最近一次写入的那条
    assert p2 not in latest
    db.close()


def test_set_assessment_provenance_kwargs(tmp_path: Path) -> None:
    db = _db(tmp_path)
    pid = _photo(db, tmp_path)

    # 不传溯源列：保持默认（score_source 默认 local）
    db.set_assessment(pid, 60.0, {"technical": 0.6}, "general", None, None, [], "v1")
    row = db.query_one("SELECT * FROM assessments WHERE photo_id=?", (pid,))
    assert row["score_source"] == "local" and row["local_dims"] is None

    # 传值：写入
    db.set_assessment(
        pid, 70.0, {"technical": 0.7}, "general", None, None, [], "v1",
        local_dims={"technical": 0.6}, local_total=60.0,
        llm_dims={"technical": 80}, llm_total=80.0, score_source="llm_blend",
    )
    row = db.query_one("SELECT * FROM assessments WHERE photo_id=?", (pid,))
    assert row["local_total"] == 60.0 and row["llm_total"] == 80.0
    assert row["score_source"] == "llm_blend"

    # 不传（哨兵）：保持原值；显式传 None：清空
    db.set_assessment(pid, 72.0, {"technical": 0.72}, "general", None, None, [], "v1")
    row = db.query_one("SELECT * FROM assessments WHERE photo_id=?", (pid,))
    assert row["llm_total"] == 80.0, "未传 llm_total 时必须保持原值"

    db.set_assessment(
        pid, 72.0, {"technical": 0.72}, "general", None, None, [], "v1",
        llm_dims=None, llm_total=None,
    )
    row = db.query_one("SELECT * FROM assessments WHERE photo_id=?", (pid,))
    assert row["llm_dims"] is None and row["llm_total"] is None
    db.close()


def test_group_flags_update_only_touches_group_columns(tmp_path: Path) -> None:
    db = _db(tmp_path)
    pid = _photo(db, tmp_path)
    db.set_assessment(pid, 66.0, {"technical": 0.66}, "general", None, None,
                      ["偏暗"], "v1")
    before = db.query_one("SELECT * FROM assessments WHERE photo_id=?", (pid,))

    db.set_assessment_group_flags([("g1", 1, pid)])
    after = db.query_one("SELECT * FROM assessments WHERE photo_id=?", (pid,))
    assert after["group_id"] == "g1" and after["is_group_best"] == 1
    assert after["dims"] == before["dims"] and after["reasons"] == before["reasons"]
    assert after["total"] == before["total"]

    # 未分组必须是 NULL 而不是 0
    db.set_assessment_group_flags([(None, None, pid)])
    row = db.query_one("SELECT * FROM assessments WHERE photo_id=?", (pid,))
    assert row["group_id"] is None and row["is_group_best"] is None
    db.close()


def test_source_root_restored_on_restart(tmp_path: Path) -> None:
    """重启后必须按保存的源目录恢复过滤条件（旧实现会把它重置成 None）。"""
    root = tmp_path / "photos"
    root.mkdir()
    cfg = AppConfig(home=tmp_path / "home", source_dir=root)
    cfg.ensure_dirs()
    app = create_app(cfg)
    assert app.state.pc.source_root == str(root.resolve())


def test_expression_index_exists_for_date_filter(tmp_path: Path) -> None:
    """日期筛选用的是 REPLACE(SUBSTR(...)) 表达式，必须有同表达式索引。"""
    db = _db(tmp_path)
    names = {
        r["name"] for r in db.query(
            "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='photos'"
        )
    }
    assert "idx_photos_taken_date" in names
    plan = db.query(
        "EXPLAIN QUERY PLAN SELECT id FROM photos "
        "WHERE REPLACE(SUBSTR(taken_at,1,10), ':', '-') >= ?", ("2026-01-01",)
    )
    assert any("idx_photos_taken_date" in str(r["detail"]) for r in plan)

    scores_idx = {
        r["name"] for r in db.query(
            "SELECT name FROM sqlite_master WHERE type='index' AND tbl_name='assessments'"
        )
    }
    assert {"idx_assessments_total", "idx_assessments_group"} <= scores_idx
    db.close()


def test_schema_is_idempotent_on_reopen(tmp_path: Path) -> None:
    """重复打开同一个库不应因新建索引/迁移而报错。"""
    path = tmp_path / "home" / "test.db"
    db = Database(path)
    _photo(db, tmp_path)
    db.close()
    again = Database(path)
    assert again.scalar("SELECT COUNT(*) FROM photos") == 1
    again.close()
    # 只读打开也不该报错
    conn = sqlite3.connect(path)
    conn.execute("SELECT COUNT(*) FROM assessments").fetchall()
    conn.close()
