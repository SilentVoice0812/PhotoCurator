"""相似组置顶 + 原图缺失自动隐藏的回归测试。"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from photocurator.config import AppConfig
from photocurator.server.api import create_app
from photocurator.storage.db import Database
from tests.test_raw_and_stack import _seed


def _client_and_db(tmp_path: Path):
    root = tmp_path / "src"
    root.mkdir()
    cfg = AppConfig(home=tmp_path / "home", source_dir=root)
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    return TestClient(create_app(cfg)), db, root


def test_set_group_best_persists_and_reorders(tmp_path: Path) -> None:
    client, db, root = _client_and_db(tmp_path)
    a = _seed(db, root, "a.jpg", group_id="g1", best=1, total=90)
    b = _seed(db, root, "b.jpg", group_id="g1", best=0, total=80)

    with client:
        r = client.post("/api/group/g1/best", json={"photo_id": b})
    assert r.status_code == 200
    assert r.json()["ok"] is True
    assert db.scalar("SELECT is_group_best FROM assessments WHERE photo_id=?", (a,)) == 0
    assert db.scalar("SELECT is_group_best FROM assessments WHERE photo_id=?", (b,)) == 1

    with client:
        members = client.get("/api/group/g1").json()["members"]
    assert [m["id"] for m in members][0] == b

    # 不属于该组 -> 404
    other = _seed(db, root, "c.jpg", group_id="g2", best=1, total=70)
    with client:
        assert client.post("/api/group/g1/best", json={"photo_id": other}).status_code == 404
        assert client.post("/api/group/g1/best", json={"photo_id": "x"}).status_code == 400


def test_missing_source_hidden_by_default(tmp_path: Path) -> None:
    client, db, root = _client_and_db(tmp_path)
    a = _seed(db, root, "a.jpg")
    b = _seed(db, root, "b.jpg")
    c = _seed(db, root, "c.jpg")
    (root / "b.jpg").unlink()

    with client:
        default = client.get("/api/photos").json()
        included = client.get("/api/photos", params={"include_missing": True}).json()
    assert default["total"] == 2
    assert default["items"][0]["id"] == c  # id DESC 排序
    assert all(i["id"] != b for i in default["items"])
    assert included["total"] == 3
    missing = [i for i in included["items"] if i["id"] == b]
    assert len(missing) == 1 and missing[0]["source_missing"] is True
    assert a in [i["id"] for i in included["items"]]

    # 相似组展开时也不展示原图已删的成员
    _seed(db, root, "g.jpg", group_id="g3", best=1)
    gone = _seed(db, root, "gone.jpg", group_id="g3", best=0)
    (root / "gone.jpg").unlink()
    with client:
        members = client.get("/api/group/g3").json()["members"]
    assert all(m["id"] != gone for m in members)


def test_group_size_matches_visible_members(tmp_path: Path) -> None:
    """角标上的「N 张相似」必须等于展开后实际能看到的张数。"""
    client, db, root = _client_and_db(tmp_path)
    keep = _seed(db, root, "keep.jpg", group_id="g4", best=1)
    gone = _seed(db, root, "gone.jpg", group_id="g4", best=0)
    (root / "gone.jpg").unlink()

    with client:
        items = client.get("/api/photos").json()["items"]
        group_sizes = {i["id"]: i["group_size"] for i in items}
        members = client.get("/api/group/g4").json()

    assert group_sizes[keep] == 1          # 只剩 1 张可见，角标写 1
    assert members["count"] == 1
    assert all(m["id"] != gone for m in members["members"])
