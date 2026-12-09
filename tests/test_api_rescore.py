"""「重新评分」API 端点测试。

覆盖用户要求的「开始扫描旁边增加一个重新评分的按钮，并实现重新评分的功能」。
"""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from photocurator.config import AppConfig
from photocurator.server.api import create_app
from photocurator.storage.db import Database
from tests.test_pipeline import make_test_image


def _setup(tmp_path: Path, n: int = 4):
    root = tmp_path / "photos"
    root.mkdir()
    for i in range(n):
        make_test_image(root / f"p_{i}.jpg", i)
    cfg = AppConfig(home=tmp_path / "home", source_dir=root)
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    return cfg, db, root


def _wait_idle(client: TestClient, timeout: float = 60.0) -> dict:
    """等后台任务结束，返回最终的 job 快照。"""
    t0 = time.time()
    while time.time() - t0 < timeout:
        job = client.get("/api/progress").json()
        if not job.get("running"):
            return job
        time.sleep(0.15)
    raise AssertionError("后台任务超时未结束")


def test_rescore_endpoint_runs_and_recomputes(tmp_path: Path) -> None:
    """重新评分端点应能跑完并重新写入评分。"""
    cfg, db, root = _setup(tmp_path)
    with TestClient(create_app(cfg)) as client:
        # 先跑一次扫描建立照片
        r = client.post("/api/scan", json={"source_dir": str(root)})
        assert r.status_code == 200
        _wait_idle(client)

        before = db.scalar("SELECT COUNT(*) FROM assessments")
        assert before == 4

        r = client.post("/api/rescore", json={"source_dir": str(root)})
        assert r.status_code == 200
        job = _wait_idle(client)
        assert job["stage"] == "done", f"重新评分应成功，实际 {job}"

        assert db.scalar("SELECT COUNT(*) FROM assessments") == 4
        # 重新评分后不应残留「50 分」的默认记录
        assert db.scalar("SELECT COUNT(*) FROM assessments WHERE total=50") == 0


def test_rescore_rejects_missing_source(tmp_path: Path) -> None:
    """源目录无效时应返回 400。"""
    cfg = AppConfig(home=tmp_path / "home")
    cfg.ensure_dirs()
    with TestClient(create_app(cfg)) as client:
        r = client.post("/api/rescore", json={"source_dir": str(tmp_path / "nope")})
        assert r.status_code == 400


def test_rescore_conflicts_with_running_job(tmp_path: Path) -> None:
    """已有任务运行时，重新评分应返回 409。"""
    cfg, db, root = _setup(tmp_path)
    with TestClient(create_app(cfg)) as client:
        r = client.post("/api/rescore", json={"source_dir": str(root)})
        assert r.status_code == 200
        # 立刻再发一次（第一个任务多半还在跑）
        r2 = client.post("/api/rescore", json={"source_dir": str(root)})
        assert r2.status_code == 409
        _wait_idle(client)


def test_resume_clears_stop_flag(tmp_path: Path) -> None:
    """中止标志必须能被复位，否则中止一次之后再点扫描会立刻退出。"""
    cfg, db, root = _setup(tmp_path)
    with TestClient(create_app(cfg)) as client:
        assert client.post("/api/stop").json()["ok"] is True
        assert client.post("/api/resume").json()["ok"] is True


def test_stop_flag_is_reset_on_new_job(tmp_path: Path) -> None:
    """新任务启动时应自动复位中止标志。"""
    cfg, db, root = _setup(tmp_path)
    with TestClient(create_app(cfg)) as client:
        client.post("/api/stop")
        r = client.post("/api/scan", json={"source_dir": str(root)})
        assert r.status_code == 200
        job = _wait_idle(client)
        assert job["stage"] == "done"
        # 评分应真的跑完了，而不是被中止标志立刻掐掉
        assert db.scalar("SELECT COUNT(*) FROM assessments") == 4
