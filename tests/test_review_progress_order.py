"""点评进度与顺序回归：按缩略列表顺序处理、开始前上报、缓存命中不解码图片。"""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

import photocurator.pipeline.orchestrator as orch
from photocurator.config import AppConfig
from photocurator.llm.cache import ReviewOutcome, ReviewService
from photocurator.llm.prompts import PROMPT_VERSION
from photocurator.llm.provider import LLMResponse, LLMUsage
from photocurator.pipeline.orchestrator import Pipeline
from photocurator.server.api import create_app
from photocurator.storage.db import Database
from tests.test_pipeline import make_test_image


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


def _cfg_db(tmp_path: Path):
    root = tmp_path / "photos"
    root.mkdir()
    cfg = AppConfig(home=tmp_path / "home", source_dir=root)
    cfg.ensure_dirs()
    return cfg, Database(cfg.db_path), root


def test_run_llm_keeps_caller_order_and_reports_before_model_call(tmp_path: Path, monkeypatch) -> None:
    """乱序传入 photo_ids 时严格按传入顺序，且每张在调用模型前上报进度。"""
    cfg, db, root = _cfg_db(tmp_path)
    p_high = _seed(db, root, "high.jpg", 90.0)
    p_mid = _seed(db, root, "mid.jpg", 60.0)
    p_low = _seed(db, root, "low.jpg", 30.0)

    seen: list[tuple[int, str]] = []

    class FakeService:
        def __init__(self, provider, database):
            pass

        def review_many(self, items, detail="low", progress=None, should_stop=None):
            for i, (pid, _sha, loader) in enumerate(items):
                loader()  # 惰性图片准备会顺带上报 photo_id=N
                seen.append((pid, "prepared"))
                if progress:
                    progress(i + 1, len(items), ReviewOutcome(photo_id=pid, ok=True))
            return []

    monkeypatch.setattr(orch, "ReviewService", FakeService)
    progress_calls: list[tuple[int, int, str]] = []
    pipeline = Pipeline(cfg, db)
    pipeline.run_llm(
        root, object(), photo_ids=[p_low, p_high, p_mid],  # type: ignore[arg-type]
        progress=lambda stage, done, total, detail: progress_calls.append((done, total, detail)),
    )

    assert [pid for pid, _ in seen] == [p_low, p_high, p_mid]
    # 第一张的「开始」上报 done=0，早于模型的完成上报 done=1
    assert progress_calls[0] == (0, 3, f"photo_id={p_low}")
    assert progress_calls[-1][2] == f"photo_id={p_mid}"


def test_review_api_sorts_ids_by_display_order(tmp_path: Path, monkeypatch) -> None:
    """前端传 sort_ids 后，即使勾选顺序混乱也按列表顺序点评。"""
    cfg, db, root = _cfg_db(tmp_path)
    p1 = _seed(db, root, "a.jpg", 90.0)
    p2 = _seed(db, root, "b.jpg", 60.0)
    p3 = _seed(db, root, "c.jpg", 30.0)
    cfg.llm_api_key = "test-key"

    captured: dict[str, list[int]] = {}

    def fake_run_llm(self, source, provider, **kwargs):
        captured["ids"] = kwargs.get("photo_ids") or []
        return []

    monkeypatch.setattr(Pipeline, "run_llm", fake_run_llm)

    with TestClient(create_app(cfg)) as client:
        r = client.post("/api/review", json={
            "photo_ids": [p3, p1, p2],          # 用户勾选顺序
            "sort_ids": [p2, p3, p1],           # 缩略列表显示顺序
        })
        assert r.status_code == 200
        for _ in range(50):
            if captured.get("ids"):
                break
            time.sleep(0.02)
        assert captured["ids"] == [p2, p3, p1]


def test_lazy_loader_skipped_on_cache_hit(tmp_path: Path) -> None:
    """缓存命中时完全不执行图片加载器（避免批量任务开头卡住解码）。"""
    cfg, db, root = _cfg_db(tmp_path)
    pid = _seed(db, root, "cached.jpg", 60.0)
    payload = {
        "category": "portrait",
        "dimensions": {"technical": 80, "perceptual": 70, "composition": 60, "aesthetic": 90},
        "comment": "ok", "issues": [], "post_process": [], "keep": True,
    }
    db.set_llm_review(pid, "m", PROMPT_VERSION, payload, "{}", 1, 1)

    class FakeProvider:
        model = "m"

        def chat_with_image(self, *args, **kwargs):
            raise AssertionError("缓存命中不应调用模型")

    calls: list[str] = []

    def loader() -> str:
        calls.append("loaded")
        return "b64"

    service = ReviewService(FakeProvider(), db)  # type: ignore[arg-type]
    out = service.review_photo(pid, "sha", loader)
    assert out.cached
    assert calls == []


def test_lazy_loader_executed_on_cache_miss(tmp_path: Path) -> None:
    """缓存未命中时加载器恰好执行一次，并把 base64 送给模型。"""
    cfg, db, root = _cfg_db(tmp_path)
    pid = _seed(db, root, "fresh.jpg", 60.0)
    seen: list[str] = []

    class FakeProvider:
        model = "m"

        def chat_with_image(self, prompt, b64, detail="low", **kwargs):
            seen.append(b64)
            return LLMResponse(
                content='{"category":"portrait","dimensions":{"technical":80,'
                        '"perceptual":70,"composition":60,"aesthetic":90},'
                        '"comment":"ok","issues":[],"post_process":[],"keep":true}',
                raw="", usage=LLMUsage(prompt_tokens=1, completion_tokens=1),
            )

    calls: list[str] = []

    def loader() -> str:
        calls.append("loaded")
        return "REAL-B64"

    service = ReviewService(FakeProvider(), db)  # type: ignore[arg-type]
    out = service.review_photo(pid, "sha", loader)
    assert out.ok
    assert calls == ["loaded"]
    assert seen == ["REAL-B64"]
