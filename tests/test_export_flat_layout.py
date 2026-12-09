"""导出目录层级回归测试：默认平铺，可选保留源目录层级。

背景：源目录下常有 P0/P1 等分类子目录，导出到用户指定的目标目录时
不应该再自动造一层子目录（``like/P0/``），照片应直接落在目标目录里。
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from photocurator.config import AppConfig
from photocurator.pipeline.exporter import build_plan, execute_export
from photocurator.server.api import create_app
from photocurator.storage.db import Database


def _app(tmp_path: Path, root: Path) -> TestClient:
    cfg = AppConfig(home=tmp_path / "home", source_dir=root)
    cfg.ensure_dirs()
    return TestClient(create_app(cfg))


def _seed(db: Database, root: Path, rel: str, total: float = 80.0) -> int:
    """把一条照片写进库（rel 可含子目录，如 ``P0/a.jpg``）。"""
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"X" * 32)
    pid = db.upsert_photo({
        "path": str(path), "rel_path": rel, "source_root": str(root),
        "size_bytes": path.stat().st_size, "mtime": 1000.0, "sha256": f"sha-{rel}",
        "phash": None, "width": 320, "height": 240, "format": "jpg",
        "taken_at": None, "camera": None, "iso": None, "aperture": None,
        "shutter": None, "focal_length": None, "orientation": 1,
        "thumb_path": None, "decode_error": None, "meta_version": 3,
    })
    db.execute(
        "INSERT INTO assessments(photo_id, total, dims, category, group_id, "
        "is_group_best, template_version, updated_at) VALUES(?,?,?,?,?,?,'T-test',?)",
        (pid, total, "{}", "cos", None, None, 1000 + pid),
    )
    return pid


def test_export_is_flat_by_default(tmp_path: Path) -> None:
    """默认导出到目标目录根下，不带源目录的 P0/ 子目录。"""
    root = tmp_path / "src"
    root.mkdir()
    db = Database(AppConfig(home=tmp_path / "home").db_path)
    pid = _seed(db, root, "P0/DSC_1111.JPG")
    target = tmp_path / "like"

    plan = build_plan(db, root, target, selected_ids=[pid], scope="source")
    assert plan.count == 1
    item = plan.items[0]
    assert item.rel_path == "P0/DSC_1111.JPG"      # 源路径保留原样
    assert item.dst_rel == "DSC_1111.JPG"        # 目标路径平铺
    assert item.dst == (target / "DSC_1111.JPG").resolve()

    result = execute_export(plan, write_sidecar=False, write_reports=False)
    assert result.copied == 1
    assert (target / "DSC_1111.JPG").exists()
    assert not (target / "P0").exists()


def test_export_can_preserve_structure(tmp_path: Path) -> None:
    """显式要求时保留源目录层级。"""
    root = tmp_path / "src"
    root.mkdir()
    db = Database(AppConfig(home=tmp_path / "home").db_path)
    pid = _seed(db, root, "P0/DSC_1111.JPG")
    target = tmp_path / "like"

    plan = build_plan(db, root, target, selected_ids=[pid], scope="source",
                      preserve_structure=True)
    assert plan.items[0].dst_rel == "P0/DSC_1111.JPG"
    execute_export(plan, write_sidecar=False, write_reports=False)
    assert (target / "P0" / "DSC_1111.JPG").exists()


def test_raw_negatives_follow_flat_layout(tmp_path: Path) -> None:
    """底片跟随照片的目标结构：平铺时落在底片目录根下。"""
    root = tmp_path / "src"
    root.mkdir()
    raw_dir = tmp_path / "NEF"
    raw_dir.mkdir()
    (raw_dir / "DSC_1111.NEF").write_bytes(b"RAW" * 50)
    db = Database(AppConfig(home=tmp_path / "home").db_path)
    pid = _seed(db, root, "P0/DSC_1111.JPG")
    target = tmp_path / "like"

    plan = build_plan(db, root, target, selected_ids=[pid], scope="source",
                      raw_source_dir=str(raw_dir))
    assert plan.raw_count == 1
    raw_item = plan.raw_items[0]
    assert raw_item.dst_rel == "DSC_1111.NEF"
    assert raw_item.dst == (target / "RAW" / "DSC_1111.NEF").resolve()

    execute_export(plan, write_sidecar=False, write_reports=False)
    assert (target / "DSC_1111.JPG").exists()
    assert (target / "RAW" / "DSC_1111.NEF").exists()
    assert not (target / "P0").exists()

    # 显式指定底片目录时同样平铺
    raw_target = tmp_path / "NEGATIVES"
    plan2 = build_plan(db, root, tmp_path / "like2", selected_ids=[pid], scope="source",
                       raw_source_dir=str(raw_dir), raw_target_dir=str(raw_target))
    assert plan2.raw_items[0].dst == (raw_target / "DSC_1111.NEF").resolve()


def test_export_api_flat_and_preserve(tmp_path: Path) -> None:
    """接口层两个开关都要生效。"""
    root = tmp_path / "src"
    root.mkdir()
    db = Database(AppConfig(home=tmp_path / "home").db_path)
    pid = _seed(db, root, "P0/DSC_2222.JPG")

    with _app(tmp_path, root) as client:
        flat = client.post("/api/export/plan", json={
            "target_dir": str(tmp_path / "out"),
            "scope": "source",
            "selected_ids": [pid],
        }).json()
        assert flat["items"][0]["dst_rel"] == "DSC_2222.JPG"
        assert flat["items"][0]["dst"].endswith("DSC_2222.JPG")

        kept = client.post("/api/export/plan", json={
            "target_dir": str(tmp_path / "out2"),
            "scope": "source",
            "selected_ids": [pid],
            "preserve_structure": True,
        }).json()
        assert kept["items"][0]["dst_rel"] == "P0/DSC_2222.JPG"


def test_history_scope_keeps_source_prefix(tmp_path: Path) -> None:
    """跨目录导出默认也平铺；保留层级时才加来源目录前缀。"""
    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    root_a.mkdir()
    root_b.mkdir()
    db = Database(AppConfig(home=tmp_path / "home").db_path)
    _seed(db, root_a, "a_high.jpg", 90.0)
    _seed(db, root_b, "b_high.jpg", 85.0)

    # 默认平铺：跨目录不带来源前缀
    plan = build_plan(db, root_a, tmp_path / "out", scope="history")
    assert {i.dst_rel for i in plan.items} == {"a_high.jpg", "b_high.jpg"}

    # 保留层级：加来源目录前缀，区分不同来源的同名文件
    kept = build_plan(db, root_a, tmp_path / "out2", scope="history",
                      preserve_structure=True)
    assert {i.dst_rel for i in kept.items} == {"a/a_high.jpg", "b/b_high.jpg"}
