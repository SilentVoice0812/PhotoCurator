"""目标目录默认值、日期区间筛选、格式筛选的回归测试。"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from photocurator.config import (
    AppConfig, apply_settings, load_config, load_settings, save_settings,
)
from photocurator.server.api import create_app
from photocurator.storage.db import Database
from tests.test_pipeline import make_test_image


def _seed(db: Database, root: Path, rel: str, total: float, fmt: str = "jpg",
          taken: str | None = None, size: int = 1024) -> int:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    make_test_image(path, 1)
    pid = db.upsert_photo({
        "path": str(path), "rel_path": rel, "source_root": str(root),
        "size_bytes": size, "mtime": 1000.0 + len(rel),
        "sha256": f"sha-{rel}", "phash": None, "width": 320, "height": 240,
        "format": fmt, "taken_at": taken, "camera": None, "iso": None,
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


def _app(tmp_path: Path, root: Path | None = None) -> TestClient:
    cfg = AppConfig(home=tmp_path / "home", source_dir=root)
    cfg.ensure_dirs()
    return TestClient(create_app(cfg))


def test_default_target_dir_is_source_like(tmp_path: Path) -> None:
    """默认目标目录 = 源目录下的 like/；未选源目录时为空（不是 'None' 字符串）。"""
    src = tmp_path / "photos"
    src.mkdir()
    cfg = AppConfig(home=tmp_path / "home", source_dir=src)
    assert cfg.default_target_dir == src / "like"

    cfg2 = AppConfig(home=tmp_path / "home")
    assert cfg2.default_target_dir is None, "未选源目录时默认值应为 None"


def test_settings_null_string_not_treated_as_path(tmp_path: Path) -> None:
    """回归：settings.json 里写成字符串 'None' 的路径必须按空处理。

    早期版本用 str(None) 落盘，界面因此显示 "None"，且所有目录操作都失败。
    """
    home = tmp_path / "home"
    home.mkdir()
    (home / "settings.json").write_text(json.dumps({
        "source_dir": "None", "target_dir": "None", "copy_mode": "copy",
    }), encoding="utf-8")

    cfg = AppConfig(home=home)
    apply_settings(cfg, home)
    assert cfg.source_dir is None
    assert cfg.target_dir is None


def test_settings_none_paths_are_saved_as_null(tmp_path: Path) -> None:
    """保存配置时空路径要写 null，不能写字符串 'None'。"""
    home = tmp_path / "home"
    home.mkdir()
    save_settings({"source_dir": None, "target_dir": None}, home)
    raw = json.loads((home / "settings.json").read_text(encoding="utf-8"))
    assert raw["source_dir"] is None
    assert raw["target_dir"] is None


def test_date_range_filter(tmp_path: Path) -> None:
    """拍摄日期区间筛选：闭区间，边界值包含。"""
    root = tmp_path / "a"
    root.mkdir()
    db = Database(AppConfig(home=tmp_path / "home").db_path)
    _seed(db, root, "old.jpg", 50.0, taken="2025:01:15 10:00:00")
    _seed(db, root, "mid.jpg", 50.0, taken="2026:03:20 10:00:00")
    _seed(db, root, "new.jpg", 50.0, taken="2026:11:05 10:00:00")
    _seed(db, root, "nodate.jpg", 50.0, taken=None)

    with _app(tmp_path, root) as client:
        r = client.get("/api/photos?scope=source&date_from=2026-01-01&date_to=2026-12-31").json()
        names = {i["rel_path"] for i in r["items"]}
        assert names == {"mid.jpg", "new.jpg"}, f"实际 {names}"

        # 下界开区间：不含 mid.jpg
        r2 = client.get("/api/photos?scope=source&date_from=2026-04-01").json()
        assert {i["rel_path"] for i in r2["items"]} == {"new.jpg"}

        # 无日期的不应被日期区间包含
        r3 = client.get("/api/photos?scope=source&date_from=2000-01-01&date_to=2099-01-01").json()
        assert "nodate.jpg" not in {i["rel_path"] for i in r3["items"]}


def test_format_filter(tmp_path: Path) -> None:
    """图片格式筛选：支持单选与多选。"""
    root = tmp_path / "a"
    root.mkdir()
    db = Database(AppConfig(home=tmp_path / "home").db_path)
    _seed(db, root, "a.jpg", 50.0, fmt="jpg")
    _seed(db, root, "b.png", 50.0, fmt="png")
    _seed(db, root, "c.jpg", 50.0, fmt="jpg")

    with _app(tmp_path, root) as client:
        only_jpg = client.get("/api/photos?scope=source&formats=jpg").json()
        assert {i["rel_path"] for i in only_jpg["items"]} == {"a.jpg", "c.jpg"}

        multi = client.get("/api/photos?scope=source&formats=jpg,png").json()
        assert multi["total"] == 3

        # 大小写不敏感
        upper = client.get("/api/photos?scope=source&formats=JPG").json()
        assert upper["total"] == 2


def test_export_respects_date_and_format(tmp_path: Path) -> None:
    """导出清单也要遵守日期与格式筛选。"""
    root = tmp_path / "a"
    root.mkdir()
    db = Database(AppConfig(home=tmp_path / "home").db_path)
    _seed(db, root, "keep.jpg", 90.0, fmt="jpg", taken="2026:05:01 10:00:00")
    _seed(db, root, "wrongdate.jpg", 90.0, fmt="jpg", taken="2024:01:01 10:00:00")
    _seed(db, root, "wrongfmt.png", 90.0, fmt="png", taken="2026:05:01 10:00:00")

    with _app(tmp_path, root) as client:
        plan = client.post("/api/export/plan", json={
            "min_score": 80, "mode": "copy",
            "target_dir": str(tmp_path / "out"),
            "scope": "source",
            "date_from": "2026-01-01", "date_to": "2026-12-31",
            "formats": "jpg",
        }).json()
        assert plan["count"] == 1, f"实际导出 {plan['count']} 张：{plan['items']}"
        assert plan["items"][0]["rel_path"] == "keep.jpg"


def test_star_range_filter_list_and_export(tmp_path: Path) -> None:
    """星级筛选等价于分数区间（如 3★=41~60），列表与导出必须一致。

    星级是分数的派生值，后端只需要支持 min_score/max_score 组合，
    覆写分数/星级都通过 assessments.total 体现，无需额外星级字段。
    """
    root = tmp_path / "stars"
    root.mkdir()
    db = Database(AppConfig(home=tmp_path / "home").db_path)
    _seed(db, root, "s1.jpg", 10.0)   # 1★
    _seed(db, root, "s3a.jpg", 41.0)  # 3★ 下边界
    _seed(db, root, "s3b.jpg", 60.0)  # 3★ 上边界
    _seed(db, root, "s5.jpg", 95.0)   # 5★

    with _app(tmp_path, root) as client:
        # 列表：3★ 区间 41~60，只有两张
        listed = client.get(
            "/api/photos?scope=source&min_score=41&max_score=60"
        ).json()
        assert listed["total"] == 2, f"列表命中 {listed['total']} 张"
        names = {i["rel_path"] for i in listed["items"]}
        assert names == {"s3a.jpg", "s3b.jpg"}, names

        # 导出：同一区间，清单与列表所见一致
        plan = client.post("/api/export/plan", json={
            "min_score": 41, "max_score": 60, "mode": "copy",
            "target_dir": str(tmp_path / "out"), "scope": "source",
        }).json()
        assert plan["count"] == 2, f"导出命中 {plan['count']} 张"
        assert {i["rel_path"] for i in plan["items"]} == {"s3a.jpg", "s3b.jpg"}


def test_star_range_filter_list_and_export(tmp_path: Path) -> None:
    """星级筛选等价于分数区间（如 3★=41~60），列表与导出必须一致。

    星级是分数的派生值，后端只需要支持 min_score/max_score 组合，
    覆写分数/星级都通过 assessments.total 体现，无需额外星级字段。
    """
    root = tmp_path / "stars"
    root.mkdir()
    db = Database(AppConfig(home=tmp_path / "home").db_path)
    _seed(db, root, "s1.jpg", 10.0)   # 1★
    _seed(db, root, "s3a.jpg", 41.0)  # 3★ 下边界
    _seed(db, root, "s3b.jpg", 60.0)  # 3★ 上边界
    _seed(db, root, "s5.jpg", 95.0)   # 5★

    with _app(tmp_path, root) as client:
        # 列表：3★ 区间 41~60，只有两张
        listed = client.get(
            "/api/photos?scope=source&min_score=41&max_score=60"
        ).json()
        assert listed["total"] == 2, f"列表命中 {listed['total']} 张"
        names = {i["rel_path"] for i in listed["items"]}
        assert names == {"s3a.jpg", "s3b.jpg"}, names

        # 导出：同一区间，清单与列表所见一致
        plan = client.post("/api/export/plan", json={
            "min_score": 41, "max_score": 60, "mode": "copy",
            "target_dir": str(tmp_path / "out"), "scope": "source",
        }).json()
        assert plan["count"] == 2, f"导出命中 {plan['count']} 张"
        assert {i["rel_path"] for i in plan["items"]} == {"s3a.jpg", "s3b.jpg"}
