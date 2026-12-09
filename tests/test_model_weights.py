"""评分模式与本地模型权重配置回归测试。"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from photocurator.config import AppConfig, apply_settings, sanitize_model_weights
from photocurator.pipeline.orchestrator import Pipeline
from photocurator.scoring.deterministic import ALGO_VERSION
from photocurator.scoring.fusion import weighted_metric_mean
from photocurator.server.api import create_app
from photocurator.storage.db import Database

BASE: dict[str, float] = {
    "sharpness": 0.65, "exposure": 0.70, "noise": 0.80,
    "white_balance": 0.75, "level": 0.90,
    "perceptual": 0.60, "composition": 0.55, "aesthetic": 0.50,
}


def test_equal_weights_by_default() -> None:
    """未配置权重时等价于取平均（旧行为）。"""
    items = [("musiq", 0.9), ("clipiqa+", 0.2)]
    assert weighted_metric_mean(items) == pytest.approx(0.55)
    assert weighted_metric_mean(items, {}) == pytest.approx(0.55)


def test_custom_weights_take_effect() -> None:
    items = [("musiq", 0.9), ("clipiqa+", 0.2)]
    got = weighted_metric_mean(items, {"musiq": 4.0, "clipiqa+": 1.0})
    assert got == pytest.approx((0.9 * 4 + 0.2) / 5)


def test_invalid_weights_fall_back_to_equal() -> None:
    items = [("musiq", 0.9), ("clipiqa+", 0.2)]
    assert weighted_metric_mean(items, {"musiq": 0, "clipiqa+": 0}) == pytest.approx(0.55)
    assert weighted_metric_mean(items, {"musiq": -3, "clipiqa+": 1}) == pytest.approx(0.2)
    assert weighted_metric_mean([]) == 0.5


def test_sanitize_model_weights_filters_invalid() -> None:
    raw = {
        "musiq": 2, "clipiqa+": "1.5", "bad": -1,
        "": 3, "nan": float("nan"), "inf": float("inf"),
    }
    assert sanitize_model_weights(raw) == {"musiq": 2.0, "clipiqa+": 1.5}
    assert sanitize_model_weights(None) == {}
    assert sanitize_model_weights("oops") == {}


def test_config_api_roundtrip_and_persistence(tmp_path: Path) -> None:
    """评分模式、AI 权重、模型权重都能保存并在重启后恢复。"""
    cfg = AppConfig(home=tmp_path / "home", source_dir=tmp_path)
    cfg.ensure_dirs()
    app = create_app(cfg)
    with TestClient(app) as client:
        r = client.post("/api/config", json={
            "score_mode": "percentile",
            "model_weights": {"musiq": 3, "clipiqa+": 1},
            "llm_score_weight": 0.4,
            "remember_config": True,
        })
        assert r.status_code == 200
        data = client.get("/api/config").json()
        assert data["score_mode"] == "percentile"
        assert data["model_weights"] == {"musiq": 3.0, "clipiqa+": 1.0}
        assert data["llm_score_weight"] == 0.4

        # 非法模式被忽略，不破坏已有配置
        assert client.post("/api/config", json={"score_mode": "typo"}).status_code == 200
        assert client.get("/api/config").json()["score_mode"] == "percentile"

    loaded = apply_settings(
        AppConfig(home=tmp_path / "home", source_dir=tmp_path), home=tmp_path / "home"
    )
    assert loaded.score_mode == "percentile"
    assert loaded.model_weights == {"musiq": 3.0, "clipiqa+": 1.0}


def test_model_weights_change_final_score(tmp_path: Path) -> None:
    """调整模型权重后，最终分数应改变（证明权重真的参与融合）。"""
    cfg = AppConfig(home=tmp_path / "home", source_dir=tmp_path)
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    src = tmp_path / "a.jpg"
    src.write_bytes(b"x")
    pid = db.upsert_photo({
        "path": str(src), "rel_path": "a.jpg", "source_root": str(tmp_path),
        "size_bytes": 1, "mtime": 0, "sha256": "a", "phash": None,
        "width": 10, "height": 10, "format": "jpg", "taken_at": None,
        "thumb_path": None, "decode_error": None, "meta_version": 3,
    })
    for metric, value in BASE.items():
        db.set_score(pid, metric, value, 0.0, 1.0, False, ALGO_VERSION)
    # 两个模型分：MUSIQ 高、CLIP-IQA+ 低；score_range 均为 0~100
    db.set_score(pid, "musiq", 90.0, 0.0, 100.0, False, ALGO_VERSION)
    db.set_score(pid, "clipiqa+", 20.0, 0.0, 100.0, False, ALGO_VERSION)

    pipe = Pipeline(cfg, db)
    pipe.fuse_and_group(tmp_path)
    equal_total = float(db.get_assessments()[pid]["total"])

    cfg.model_weights = {"musiq": 4.0, "clipiqa+": 1.0}
    pipe.fuse_and_group(tmp_path)
    weighted_total = float(db.get_assessments()[pid]["total"])

    assert weighted_total != pytest.approx(equal_total), "模型权重未参与融合"
    assert weighted_total > equal_total, "提高高分模型权重应使总分上升"
