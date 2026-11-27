"""历史评分 / 收藏 / 分数覆写 / 跨目录唯一约束 的回归测试。"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from photocurator.config import AppConfig, load_settings, save_settings, apply_settings
from photocurator.server.api import create_app
from photocurator.storage.db import Database
from tests.test_pipeline import make_test_image


def _seed(db: Database, path: Path, root: Path, rel: str, total: float,
          sha: str | None = None, favorite: int = 0) -> int:
    make_test_image(path, 1)
    pid = db.upsert_photo({
        "path": str(path), "rel_path": rel, "source_root": str(root),
        "size_bytes": path.stat().st_size, "mtime": path.stat().st_mtime,
        "sha256": sha or rel, "phash": None, "width": 320, "height": 240,
        "format": "jpg", "thumb_path": None, "decode_error": None,
        "meta_version": 3,
    })
    db.execute(
        "INSERT INTO assessments(photo_id, total, dims, category, is_group_best, "
        "template_version, updated_at) VALUES(?,?,?,?,NULL,'T-test',?)",
        (pid, total, "{}", "portrait", 1000 + pid),
    )
    if favorite:
        db.set_favorite(pid, True)
    return pid


def test_cross_directory_same_sha_allowed(tmp_path: Path) -> None:
    """关键回归：同一文件在两个目录各存一条，不能触发 UNIQUE 冲突。"""
    db = Database(tmp_path / "home" / "x.db")
    for name in ("dir_a", "dir_b"):
        root = tmp_path / name
        root.mkdir(exist_ok=True)
        p = root / "same.jpg"
        make_test_image(p, 1)
        db.upsert_photo({
            "path": str(p), "rel_path": "same.jpg", "source_root": str(root),
            "size_bytes": p.stat().st_size, "mtime": p.stat().st_mtime,
            "sha256": "identical-hash", "phash": None, "width": 320, "height": 240,
            "format": "jpg", "thumb_path": None, "decode_error": None, "meta_version": 3,
        })
    assert db.scalar("SELECT COUNT(*) FROM photos WHERE sha256='identical-hash'") == 2


def test_legacy_schema_migration(tmp_path: Path) -> None:
    """旧库含 UNIQUE(sha,size,mtime) 时，迁移应去掉约束、加 favorite 列且保留数据。"""
    p = tmp_path / "home" / "old.db"
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = sqlite3.connect(p)
    raw.executescript("""
        CREATE TABLE photos (
            id INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT NOT NULL UNIQUE,
            rel_path TEXT, source_root TEXT, size_bytes INTEGER, mtime REAL,
            sha256 TEXT NOT NULL, phash TEXT, width INTEGER, height INTEGER,
            format TEXT, taken_at TEXT, camera TEXT, iso INTEGER, aperture REAL,
            shutter TEXT, focal_length REAL, orientation INTEGER DEFAULT 1,
            thumb_path TEXT, decode_error TEXT, meta_version INTEGER DEFAULT 0,
            scanned_at REAL NOT NULL,
            UNIQUE (sha256, size_bytes, mtime)
        );
        INSERT INTO photos(path, rel_path, source_root, size_bytes, mtime, sha256, scanned_at)
            VALUES('/tmp/old.jpg','old.jpg','/tmp',100,1.0,'oldhash',1.0);
        CREATE TABLE scores (
            photo_id INTEGER, metric TEXT, raw_value REAL, score_min REAL, score_max REAL,
            lower_better INTEGER DEFAULT 0, version TEXT, created_at REAL,
            PRIMARY KEY(photo_id, metric, version));
        INSERT INTO scores VALUES(1,'sharpness',1.0,0,1,0,'v1',1.0);
        CREATE TABLE assessments (
            photo_id INTEGER PRIMARY KEY, total REAL NOT NULL, dims TEXT, category TEXT,
            group_id TEXT, is_group_best INTEGER, reasons TEXT, template_version TEXT,
            updated_at REAL);
        INSERT INTO assessments VALUES(1,88.0,'{}','portrait',NULL,NULL,'[]','T',1.0);
        CREATE TABLE classifications (
            photo_id INTEGER, category TEXT, confidence REAL, rank INTEGER, version TEXT,
            created_at REAL, PRIMARY KEY(photo_id, version, category));
        CREATE TABLE llm_reviews (
            photo_id INTEGER, model TEXT, prompt_version TEXT, payload TEXT, raw_response TEXT,
            prompt_tokens INTEGER DEFAULT 0, completion_tokens INTEGER DEFAULT 0,
            created_at REAL, PRIMARY KEY(photo_id, model, prompt_version));
        CREATE TABLE overrides (
            photo_id INTEGER PRIMARY KEY, decision TEXT, category TEXT, total_score REAL,
            note TEXT, updated_at REAL);
        CREATE TABLE groups (group_id TEXT PRIMARY KEY, size INTEGER, kind TEXT, created_at REAL);
        CREATE TABLE group_members (group_id TEXT, photo_id INTEGER, distance REAL,
            PRIMARY KEY(group_id, photo_id));
    """)
    raw.commit()
    raw.close()

    db = Database(p)
    sql = db.query_one("SELECT sql FROM sqlite_master WHERE type='table' AND name='photos'")["sql"]
    assert "UNIQUE (sha256, size_bytes, mtime)" not in sql
    cols = {r["name"] for r in db.query("PRAGMA table_info(photos)")}
    assert "favorite" in cols
    assert db.scalar("SELECT COUNT(*) FROM photos") == 1
    assert db.scalar("SELECT COUNT(*) FROM scores") == 1
    assert db.scalar("SELECT total FROM assessments WHERE photo_id=1") == 88.0


def test_history_and_favorite_scope(tmp_path: Path) -> None:
    """历史评分跨目录、收藏过滤、分页 limit/offset 均正确。"""
    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    root_a.mkdir(); root_b.mkdir()
    db = Database(AppConfig(home=tmp_path / "home").db_path)
    a1 = _seed(db, root_a / "a1.jpg", root_a, "a1.jpg", 90)
    a2 = _seed(db, root_a / "a2.jpg", root_a, "a2.jpg", 50)
    b1 = _seed(db, root_b / "b1.jpg", root_b, "b1.jpg", 70)
    db.set_favorite(a1, True)

    cfg = AppConfig(home=tmp_path / "home", source_dir=root_a)
    cfg.ensure_dirs()
    app = create_app(cfg)
    # create_app 内部会新建 Database，指向同一个 db 文件
    with TestClient(app) as client:
        hist = client.get("/api/photos?scope=history").json()
        assert hist["total"] == 3, "历史评分应跨目录统计全部已评分照片"

        fav = client.get("/api/photos?scope=favorite").json()
        assert fav["total"] == 1
        assert fav["items"][0]["id"] == a1
        assert fav["items"][0]["favorite"] is True

        page0 = client.get("/api/photos?scope=history&limit=2&offset=0").json()
        page1 = client.get("/api/photos?scope=history&limit=2&offset=2").json()
        assert len(page0["items"]) == 2 and len(page1["items"]) == 1

        stats = client.get("/api/history/stats").json()
        assert stats["scored"] == 3 and stats["favorite"] == 1

        toggled = client.post(f"/api/favorite/{a2}").json()
        assert toggled["favorite"] is True
        assert client.get("/api/photos?scope=favorite").json()["total"] == 2


def test_override_total_score_syncs_assessment(tmp_path: Path) -> None:
    """人工分数覆写必须立刻反映到 assessments（排序/导出/显示都读它）。"""
    root = tmp_path / "a"
    root.mkdir()
    db = Database(AppConfig(home=tmp_path / "home").db_path)
    pid = _seed(db, root / "a1.jpg", root, "a1.jpg", 60)

    cfg = AppConfig(home=tmp_path / "home", source_dir=root)
    cfg.ensure_dirs()
    with TestClient(create_app(cfg)) as client:
        r = client.post("/api/override", json={
            "photo_id": pid, "decision": "unset", "total_score": 33.5,
        })
        assert r.status_code == 200
        detail = client.get(f"/api/photos/{pid}").json()
        assert detail["total"] == 33.5


def test_stale_foreign_key_repaired(tmp_path: Path) -> None:
    """回归：旧迁移留下的 photos_old_unique 外键必须自动修复，否则写入报
    "no such table: main.photos_old_unique"。

    SQLite 在 ALTER TABLE ... RENAME TO 时会自动改写子表外键引用，
    指向被删掉的旧表名，这就是这个 bug 的成因。
    """
    p = tmp_path / "home" / "fk.db"
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = sqlite3.connect(p)
    raw.executescript("""
        CREATE TABLE photos (
            id INTEGER PRIMARY KEY AUTOINCREMENT, path TEXT NOT NULL UNIQUE,
            rel_path TEXT, source_root TEXT, size_bytes INTEGER, mtime REAL,
            sha256 TEXT NOT NULL, phash TEXT, width INTEGER, height INTEGER,
            format TEXT, taken_at TEXT, camera TEXT, iso INTEGER, aperture REAL,
            shutter TEXT, focal_length REAL, orientation INTEGER DEFAULT 1,
            thumb_path TEXT, decode_error TEXT, meta_version INTEGER DEFAULT 0,
            scanned_at REAL NOT NULL);
        INSERT INTO photos(path, rel_path, source_root, size_bytes, mtime, sha256, scanned_at)
            VALUES('/tmp/a.jpg','a.jpg','/tmp',100,1.0,'h1',1.0);
        CREATE TABLE scores (
            photo_id INTEGER NOT NULL REFERENCES "photos_old_unique"(id) ON DELETE CASCADE,
            metric TEXT NOT NULL, raw_value REAL, score_min REAL, score_max REAL,
            lower_better INTEGER DEFAULT 0, version TEXT NOT NULL, created_at REAL NOT NULL,
            PRIMARY KEY (photo_id, metric, version));
        INSERT INTO scores VALUES(1,'sharpness',1.0,0,1,0,'v1',1.0);
        CREATE TABLE assessments (
            photo_id INTEGER PRIMARY KEY REFERENCES "photos_old_unique"(id) ON DELETE CASCADE,
            total REAL NOT NULL, dims TEXT, category TEXT, group_id TEXT,
            is_group_best INTEGER, reasons TEXT, template_version TEXT, updated_at REAL);
        INSERT INTO assessments VALUES(1,77.0,'{}','portrait',NULL,NULL,'[]','T',1.0);
        CREATE TABLE classifications (
            photo_id INTEGER NOT NULL REFERENCES "photos_old_unique"(id) ON DELETE CASCADE,
            category TEXT NOT NULL, confidence REAL NOT NULL, rank INTEGER NOT NULL,
            version TEXT NOT NULL, created_at REAL NOT NULL,
            PRIMARY KEY(photo_id, version, category));
        CREATE TABLE llm_reviews (
            photo_id INTEGER NOT NULL REFERENCES "photos_old_unique"(id) ON DELETE CASCADE,
            model TEXT NOT NULL, prompt_version TEXT NOT NULL, payload TEXT NOT NULL,
            raw_response TEXT, prompt_tokens INTEGER DEFAULT 0,
            completion_tokens INTEGER DEFAULT 0, created_at REAL NOT NULL,
            PRIMARY KEY(photo_id, model, prompt_version));
        CREATE TABLE overrides (
            photo_id INTEGER PRIMARY KEY REFERENCES "photos_old_unique"(id) ON DELETE CASCADE,
            decision TEXT NOT NULL, category TEXT, total_score REAL, note TEXT, updated_at REAL NOT NULL);
        CREATE TABLE groups (group_id TEXT PRIMARY KEY, size INTEGER NOT NULL,
            kind TEXT NOT NULL, created_at REAL NOT NULL);
        CREATE TABLE group_members (group_id TEXT NOT NULL,
            photo_id INTEGER NOT NULL REFERENCES "photos_old_unique"(id) ON DELETE CASCADE,
            distance REAL, PRIMARY KEY(group_id, photo_id));
    """)
    raw.commit()
    raw.close()

    db = Database(p)
    stale = [
        r["name"] for r in db.query(
            "SELECT name FROM sqlite_master WHERE type='table' AND sql LIKE '%photos_old_unique%'"
        )
    ]
    assert not stale, f"外键仍指向旧表：{stale}"
    # 数据必须在
    assert db.scalar("SELECT COUNT(*) FROM photos") == 1
    assert db.scalar("SELECT COUNT(*) FROM scores") == 1
    assert db.scalar("SELECT total FROM assessments WHERE photo_id=1") == 77.0
    # 写入必须不再报 no such table
    db.set_score(1, "sharpness", 2.0, 0.0, 1.0, False, "v2")
    db.set_assessment(1, 88.0, {}, "portrait", None, None, [], "T")


def test_settings_persistence_key(tmp_path: Path) -> None:
    """记住 API Key：保存→重载后 Key 恢复；未勾选则不落盘。"""
    home = tmp_path / "home"
    home.mkdir()
    p = save_settings({"llm_api_key": "sk-test", "llm_model": "M"}, home)
    assert "sk-test" in p.read_text(encoding="utf-8")
    assert load_settings(home)["llm_api_key"] == "sk-test"

    cfg = AppConfig(home=home)
    apply_settings(cfg, home)
    assert cfg.llm_api_key == "sk-test"
    assert cfg.llm_model == "M"

    p.unlink()
    cfg2 = AppConfig(home=home)
    apply_settings(cfg2, home)
    assert cfg2.llm_api_key == ""
