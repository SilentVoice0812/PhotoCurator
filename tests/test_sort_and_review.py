"""列表排序（名称/大小/时间/分数 × 升降序）与跨目录单张点评的回归测试。"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from photocurator.config import AppConfig
from photocurator.server.api import create_app
from photocurator.storage.db import Database
from tests.test_pipeline import make_test_image


def _seed(db: Database, root: Path, rel: str, total: float, size: int = 1024,
          taken: str | None = None) -> int:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    make_test_image(path, 1)
    pid = db.upsert_photo({
        "path": str(path), "rel_path": rel, "source_root": str(root),
        "size_bytes": size, "mtime": 1000.0 + len(rel),
        "sha256": f"sha-{rel}", "phash": None, "width": 320, "height": 240,
        "format": "jpg", "taken_at": taken, "camera": None, "iso": None,
        "aperture": None, "shutter": None, "focal_length": None,
        "orientation": 1, "thumb_path": None, "decode_error": None,
        "meta_version": 3,
    })
    db.execute(
        "INSERT INTO assessments(photo_id, total, dims, category, is_group_best, "
        "template_version, updated_at) VALUES(?,?,?,?,NULL,'T-test',?)",
        (pid, total, "{}", "landscape", 1000 + pid),
    )
    return pid


def _app(tmp_path: Path, root: Path) -> TestClient:
    cfg = AppConfig(home=tmp_path / "home", source_dir=root)
    cfg.ensure_dirs()
    return TestClient(create_app(cfg))


def test_sort_by_total_asc_desc(tmp_path: Path) -> None:
    root = tmp_path / "a"
    root.mkdir()
    db = Database(AppConfig(home=tmp_path / "home").db_path)
    _seed(db, root, "low.jpg", 20.0)
    _seed(db, root, "mid.jpg", 55.0)
    _seed(db, root, "high.jpg", 90.0)

    with _app(tmp_path, root) as client:
        desc = client.get("/api/photos?scope=source&sort=total&order=desc").json()
        assert [i["rel_path"] for i in desc["items"]] == ["high.jpg", "mid.jpg", "low.jpg"]
        asc = client.get("/api/photos?scope=source&sort=total&order=asc").json()
        assert [i["rel_path"] for i in asc["items"]] == ["low.jpg", "mid.jpg", "high.jpg"]


def test_sort_by_name_size_taken(tmp_path: Path) -> None:
    root = tmp_path / "a"
    root.mkdir()
    db = Database(AppConfig(home=tmp_path / "home").db_path)
    _seed(db, root, "b.jpg", 50.0, size=300, taken="2026-01-02T10:00:00")
    _seed(db, root, "a.jpg", 50.0, size=900, taken="2026-03-04T10:00:00")
    _seed(db, root, "c.jpg", 50.0, size=500, taken=None)

    with _app(tmp_path, root) as client:
        by_name = client.get("/api/photos?scope=source&sort=name&order=asc").json()
        assert [i["rel_path"] for i in by_name["items"]] == ["a.jpg", "b.jpg", "c.jpg"]

        by_size = client.get("/api/photos?scope=source&sort=size&order=asc").json()
        assert [i["rel_path"] for i in by_size["items"]] == ["b.jpg", "c.jpg", "a.jpg"]
        by_size_desc = client.get("/api/photos?scope=source&sort=size&order=desc").json()
        assert [i["rel_path"] for i in by_size_desc["items"]] == ["a.jpg", "c.jpg", "b.jpg"]

        # 拍摄时间缺失的排在最后
        by_taken = client.get("/api/photos?scope=source&sort=taken&order=asc").json()
        names = [i["rel_path"] for i in by_taken["items"]]
        assert names[-1] == "c.jpg", f"缺拍摄时间的应排最后，实际 {names}"
        assert names[:2] == ["b.jpg", "a.jpg"]


def test_sort_stable_with_pagination(tmp_path: Path) -> None:
    """排序 + 分页：翻页后顺序不能乱，也不能重复/漏项。"""
    root = tmp_path / "a"
    root.mkdir()
    db = Database(AppConfig(home=tmp_path / "home").db_path)
    for i in range(10):
        _seed(db, root, f"p{i:02d}.jpg", float(i * 10))

    with _app(tmp_path, root) as client:
        p0 = client.get("/api/photos?scope=source&sort=total&order=desc&limit=4&offset=0").json()
        p1 = client.get("/api/photos?scope=source&sort=total&order=desc&limit=4&offset=4").json()
        ids0 = [i["id"] for i in p0["items"]]
        ids1 = [i["id"] for i in p1["items"]]
        assert len(ids0) == 4 and len(ids1) == 4
        assert not set(ids0) & set(ids1), "分页不应重复"


def test_export_scope_history_cross_directory(tmp_path: Path) -> None:
    """导出范围：history 能导出其它目录的高分照片，source 只导当前目录。

    关键回归：用户在「历史评分」视图看到 88 分的照片，导出时必须能导出来，
    否则「看到却导不出」是明显的体验断裂。
    """
    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    root_a.mkdir(); root_b.mkdir()
    db = Database(AppConfig(home=tmp_path / "home").db_path)
    _seed(db, root_a, "a_high.jpg", 90.0)
    _seed(db, root_b, "b_high.jpg", 85.0)

    target = tmp_path / "out"
    with _app(tmp_path, root_a) as client:
        src_plan = client.post("/api/export/plan", json={
            "min_score": 80, "mode": "copy", "target_dir": str(target), "scope": "source",
        }).json()
        assert src_plan["count"] == 1, "source 范围只应包含当前源目录的照片"
        assert src_plan["items"][0]["rel_path"] == "a_high.jpg"

        hist_plan = client.post("/api/export/plan", json={
            "min_score": 80, "mode": "copy", "target_dir": str(target), "scope": "history",
        }).json()
        assert hist_plan["count"] == 2, "history 范围应跨目录导出两张"
        # 跨目录同名文件要加目录前缀，避免互相覆盖
        paths = {i["rel_path"] for i in hist_plan["items"]}
        assert "a/a_high.jpg" in paths and "b/b_high.jpg" in paths


def test_review_single_photo_across_directories(tmp_path: Path) -> None:
    """关键回归：单张点评必须跨目录可用。

    旧实现按 source_root 过滤候选，在「历史评分」视图点评其它目录的照片时
    会静默返回空——点了完全没反应。
    """
    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    root_a.mkdir(); root_b.mkdir()
    db = Database(AppConfig(home=tmp_path / "home").db_path)
    # b 目录里的照片，但当前源目录设为 a
    pid_b = _seed(db, root_b, "from_b.jpg", 70.0)
    _seed(db, root_a, "from_a.jpg", 80.0)

    from photocurator.pipeline.orchestrator import Pipeline
    from photocurator.llm.provider import OpenAICompatProvider

    cfg = AppConfig(home=tmp_path / "home", source_dir=root_a)
    cfg.ensure_dirs()
    pipeline = Pipeline(cfg, Database(cfg.db_path))

    called: list[int] = []

    class _FakeService:
        def __init__(self, *a, **k): ...
        def review_many(self, items, detail="low", progress=None, should_stop=None):
            for photo_id, sha, b64 in items:
                called.append(photo_id)
            return []

    import photocurator.pipeline.orchestrator as orch
    orig = orch.ReviewService
    orch.ReviewService = _FakeService  # type: ignore[assignment]
    try:
        provider = OpenAICompatProvider(base_url="http://x/v1", api_key="k", model="m")
        out = pipeline.run_llm(root_a, provider, photo_ids=[pid_b])
    finally:
        orch.ReviewService = orig  # type: ignore[assignment]

    assert called == [pid_b], f"应点评 b 目录的 {pid_b}，实际 {called}"
    assert out == []
