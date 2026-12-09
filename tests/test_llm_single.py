"""单张 AI 点评回归：传 photo_ids 时只点评指定照片。"""

from __future__ import annotations

from pathlib import Path

from photocurator.config import AppConfig
from photocurator.pipeline.orchestrator import Pipeline
from photocurator.storage.db import Database
from tests.test_pipeline import make_test_image

import photocurator.pipeline.orchestrator as orch


def _seed(db: Database, root: Path, name: str, total: float) -> int:
    src = root / name
    make_test_image(src, len(name))
    pid = db.upsert_photo({
        "path": str(src), "rel_path": name, "source_root": str(root),
        "size_bytes": src.stat().st_size, "mtime": src.stat().st_mtime,
        "sha256": name, "phash": None, "width": 320, "height": 240,
        "format": "jpg", "thumb_path": None, "decode_error": None,
        "meta_version": 3,
    })
    db.execute(
        "INSERT INTO assessments(photo_id, total, dims, category, is_group_best, "
        "template_version, updated_at) VALUES(?,?,?,?,NULL,'T-test',strftime('%s','now'))",
        (pid, total, "{}", "landscape"),
    )
    return pid


def test_run_llm_with_photo_ids_only_reviews_those(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "photos"
    root.mkdir()
    cfg = AppConfig(home=tmp_path / "home", source_dir=root)
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    p1 = _seed(db, root, "a.jpg", 90.0)
    p2 = _seed(db, root, "b.jpg", 60.0)
    p3 = _seed(db, root, "c.jpg", 30.0)

    reviewed: list[int] = []

    class FakeService:
        def __init__(self, provider, database):
            pass

        def review_many(self, items, detail="low", progress=None, should_stop=None):
            reviewed.extend(pid for pid, _, _ in items)
            return []

    monkeypatch.setattr(orch, "ReviewService", FakeService)
    monkeypatch.setattr(orch, "encode_prepared", lambda img: type("P", (), {"b64": "x"})())

    pipeline = Pipeline(cfg, db)
    pipeline.run_llm(root, object(), photo_ids=[p2, p3])  # type: ignore[arg-type]

    assert reviewed == [p2, p3], f"只应点评指定的两张，实际 {reviewed}"
    assert p1 not in reviewed
