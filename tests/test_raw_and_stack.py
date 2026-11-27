"""RAW 底片（格式筛选/同名跳过/匹配导出）与相似组堆叠接口的回归测试。"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from photocurator.config import AppConfig
from photocurator.pipeline.exporter import build_plan, execute_export
from photocurator.pipeline.scanner import (
    RAW_EXTENSIONS,
    expand_formats,
    raw_has_sidecar_photo,
)
from photocurator.server.api import create_app
from photocurator.storage.db import Database
from tests.test_pipeline import make_test_image


def _app(tmp_path: Path, root: Path) -> TestClient:
    cfg = AppConfig(home=tmp_path / "home", source_dir=root)
    cfg.ensure_dirs()
    return TestClient(create_app(cfg))


def _seed(db: Database, root: Path, rel: str, fmt: str = "jpg",
          group_id: str | None = None, best: int | None = None,
          total: float = 80.0) -> int:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    make_test_image(path, 1)
    pid = db.upsert_photo({
        "path": str(path), "rel_path": rel, "source_root": str(root),
        "size_bytes": 1024, "mtime": 1000.0 + len(rel),
        "sha256": f"sha-{rel}", "phash": None, "width": 320, "height": 240,
        "format": fmt, "taken_at": None, "camera": None, "iso": None,
        "aperture": None, "shutter": None, "focal_length": None,
        "orientation": 1, "thumb_path": None, "decode_error": None,
        "meta_version": 3,
    })
    db.execute(
        "INSERT INTO assessments(photo_id, total, dims, category, group_id, "
        "is_group_best, template_version, updated_at) VALUES(?,?,?,?,?,?,'T-test',?)",
        (pid, total, "{}", "landscape", group_id, best, 1000 + pid),
    )
    if group_id:
        db.execute(
            "INSERT OR IGNORE INTO groups(group_id,size,kind,created_at) VALUES(?,?,?,?)",
            (group_id, 2, "burst", 1000.0),
        )
        db.execute(
            "INSERT OR IGNORE INTO group_members(group_id,photo_id) VALUES(?,?)",
            (group_id, pid),
        )
    return pid


def test_expand_formats_raw_aggregate() -> None:
    out = expand_formats("jpg,raw")
    assert "jpg" in out
    assert "nef" in out and "cr3" in out and "arw" in out
    # "raw" 既是聚合值也是松下等相机的真实扩展名，展开后必然包含
    assert "raw" in out
    assert ".nef" in RAW_EXTENSIONS  # 集合内为带点形式
    assert expand_formats(None) == []


def test_raw_has_sidecar_photo(tmp_path: Path) -> None:
    a = tmp_path / "DSC_0001.JPG"
    b = tmp_path / "DSC_0001.NEF"
    c = tmp_path / "DSC_0002.NEF"
    keys = {(p.parent, p.stem.casefold()) for p in (a,)}
    assert raw_has_sidecar_photo(b, keys) is True   # 同名 JPG 存在 -> 跳过 RAW
    assert raw_has_sidecar_photo(c, keys) is False  # 无同名 JPG -> 展示 RAW


def test_format_filter_nef(tmp_path: Path) -> None:
    root = tmp_path / "src"
    root.mkdir()
    db = Database(AppConfig(home=tmp_path / "home").db_path)
    _seed(db, root, "a.NEF", fmt="nef")
    _seed(db, root, "b.JPG", fmt="jpg")
    client = _app(tmp_path, root)
    assert client.get("/api/photos?formats=nef").json()["total"] == 1
    assert client.get("/api/photos?formats=raw").json()["total"] == 1
    assert client.get("/api/photos?formats=jpg").json()["total"] == 1


def test_group_endpoint(tmp_path: Path) -> None:
    root = tmp_path / "src"
    root.mkdir()
    db = Database(AppConfig(home=tmp_path / "home").db_path)
    _seed(db, root, "a.jpg", group_id="G-001", best=1, total=90)
    _seed(db, root, "b.jpg", group_id="G-001", best=0, total=70)
    client = _app(tmp_path, root)
    r = client.get("/api/group/G-001").json()
    assert r["count"] == 2
    assert r["members"][0]["is_group_best"] == 1  # 顶部为最高分
    assert {m["name"] for m in r["members"]} == {"a.jpg", "b.jpg"}


def test_raw_negatives_match_and_export(tmp_path: Path) -> None:
    root = tmp_path / "src"
    root.mkdir()
    raw_dir = tmp_path / "NEF"
    raw_dir.mkdir()
    (raw_dir / "DSC_0001.NEF").write_bytes(b"RAW" * 100)
    db = Database(AppConfig(home=tmp_path / "home").db_path)
    pid = _seed(db, root, "DSC_0001.JPG")
    target = tmp_path / "out"

    plan = build_plan(db, root, target, selected_ids=[pid],
                      scope="source", raw_source_dir=str(raw_dir))
    assert plan.count == 1
    assert plan.raw_count == 1
    assert plan.raw_items[0].kind == "raw"
    assert plan.raw_items[0].src.name == "DSC_0001.NEF"

    result = execute_export(plan, write_sidecar=False, write_reports=False)
    assert result.raw_copied == 1
    assert (target / "DSC_0001.NEF").exists()

    # 未匹配到底片时只记录 missing，不阻断导出
    plan2 = build_plan(db, root, tmp_path / "out2", selected_ids=[pid],
                       scope="source", raw_source_dir=str(tmp_path / "empty"))
    assert plan2.raw_count == 0


def test_export_sidecar_report_flags(tmp_path: Path) -> None:
    root = tmp_path / "src"
    root.mkdir()
    db = Database(AppConfig(home=tmp_path / "home").db_path)
    pid = _seed(db, root, "a.jpg")
    target = tmp_path / "out"
    plan = build_plan(db, root, target, selected_ids=[pid], scope="source")
    result = execute_export(plan, write_sidecar=False, write_reports=False)
    assert result.sidecars == 0
    assert result.report_csv is None and result.report_json is None

    target2 = tmp_path / "out2"
    plan2 = build_plan(db, root, target2, selected_ids=[pid], scope="source")
    result2 = execute_export(plan2, write_sidecar=True, write_reports=True)
    assert result2.sidecars >= 1
    assert result2.report_csv is not None
