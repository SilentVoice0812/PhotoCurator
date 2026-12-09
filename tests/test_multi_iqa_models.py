"""本地画质模型「多选 + 取平均」的回归测试。

覆盖用户反馈的两个问题：
1. 本地画质模型能不能两个都选、然后取平均分？→ 现在支持多选，评分取平均；
2. 勾选/取消勾选时的提示语不准（取消一个就说「已停用本地画质模型」）→
   提示语要指明是「哪一个」模型，且说明其余模型是否仍启用。
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from photocurator.config import AppConfig, _sync_pyiqa_metrics, apply_settings
from photocurator.scoring.iqa import assess_quality_multi
from photocurator.server.api import create_app
from photocurator.storage.db import Database


# ---------------------------------------------------------------------------
# 配置层：多指标列表
# ---------------------------------------------------------------------------
def test_legacy_single_metric_migrates_to_list() -> None:
    """旧配置只有 pyiqa_metric 时，应迁移成单元素列表并保持启用。"""
    cfg = AppConfig(home=Path("/tmp/nonexistent-pc-home"))
    cfg.use_pyiqa = True
    cfg.pyiqa_metric = "musiq"
    cfg.pyiqa_metrics = []
    _sync_pyiqa_metrics(cfg)
    assert cfg.pyiqa_metrics == ["musiq"]
    assert cfg.use_pyiqa is True


def test_empty_list_turns_off_use_pyiqa() -> None:
    """一个模型都没选时，use_pyiqa 应为 False（没有模型可跑，别假装开着）。"""
    cfg = AppConfig(home=Path("/tmp/nonexistent-pc-home"))
    cfg.use_pyiqa = True
    cfg.pyiqa_metric = "musiq"
    cfg.pyiqa_metrics = []
    # settings.json 显式写了空列表，说明用户主动取消勾选，不做旧配置兜底
    _sync_pyiqa_metrics(cfg, legacy_fallback=False)
    assert cfg.use_pyiqa is False
    assert cfg.pyiqa_metrics == []


def test_multiple_metrics_keep_first_as_primary() -> None:
    """多指标时，pyiqa_metric 同步为列表首项（兼容旧代码路径）。"""
    cfg = AppConfig(home=Path("/tmp/nonexistent-pc-home"))
    cfg.pyiqa_metrics = ["musiq", "clipiqa+"]
    _sync_pyiqa_metrics(cfg)
    assert cfg.pyiqa_metric == "musiq"
    assert cfg.use_pyiqa is True


# ---------------------------------------------------------------------------
# 评分层：取平均
# ---------------------------------------------------------------------------
def test_assess_quality_multi_averages(monkeypatch) -> None:
    """多个指标时返回平均分。"""
    import photocurator.scoring.iqa as iqa

    calls: list[str] = []

    def fake_single(image, metric_name="musiq", image_path=None, models_dir=None):
        calls.append(metric_name)
        return {"musiq": 0.8, "clipiqa+": 0.4}.get(metric_name)

    monkeypatch.setattr(iqa, "assess_quality", fake_single)
    out = iqa.assess_quality_multi(None, ["musiq", "clipiqa+"])
    assert out is not None
    assert abs(out - 0.6) < 1e-6, f"应为平均分 0.6，实际 {out}"
    assert set(calls) == {"musiq", "clipiqa+"}


def test_assess_quality_multi_tolerates_one_failure(monkeypatch) -> None:
    """一个模型失败时，其余模型照常参与平均（不能整张丢模型层分）。"""
    import photocurator.scoring.iqa as iqa

    def fake_single(image, metric_name="musiq", image_path=None, models_dir=None):
        if metric_name == "clipiqa+":
            return None
        return 0.75

    monkeypatch.setattr(iqa, "assess_quality", fake_single)
    out = iqa.assess_quality_multi(None, ["musiq", "clipiqa+"])
    assert out is not None
    assert abs(out - 0.75) < 1e-6


def test_assess_quality_multi_all_failed_returns_none(monkeypatch) -> None:
    """全部失败才返回 None（上层降级为纯本地分）。"""
    import photocurator.scoring.iqa as iqa

    monkeypatch.setattr(iqa, "assess_quality", lambda *a, **k: None)
    assert iqa.assess_quality_multi(None, ["musiq", "clipiqa+"]) is None


def test_assess_quality_multi_empty_returns_none() -> None:
    """空列表直接返回 None。"""
    assert assess_quality_multi(None, []) is None


def test_assess_quality_multi_single_delegates(monkeypatch) -> None:
    """只有一个指标时走单模型路径。"""
    import photocurator.scoring.iqa as iqa

    monkeypatch.setattr(iqa, "assess_quality", lambda *a, **k: 0.42)
    assert abs(iqa.assess_quality_multi(None, "musiq") - 0.42) < 1e-6


# ---------------------------------------------------------------------------
# API 层：勾选/取消只影响单个模型
# ---------------------------------------------------------------------------
def _app(tmp_path: Path):
    cfg = AppConfig(home=tmp_path / "home")
    cfg.ensure_dirs()
    return cfg, create_app(cfg)


def test_activating_second_model_keeps_first(tmp_path: Path, monkeypatch) -> None:
    """勾选第二个模型时，第一个必须保持启用（不能互斥覆盖）。"""
    import photocurator.localmodels as lm

    # 模拟「两个模型都已验证安装」，跳过真实权重检查（测试不下载模型）
    monkeypatch.setattr(
        lm, "model_status",
        lambda d: [
            {"id": mid, "metric": lm.MODELS[mid].metric, "installed": True}
            for mid in ("musiq", "clipiqa+")
        ],
    )

    cfg, app = _app(tmp_path)
    with TestClient(app) as client:
        state = app.state.pc
        state.cfg.pyiqa_metrics = ["musiq"]
        state.cfg.use_pyiqa = True
        state.cfg.pyiqa_metric = "musiq"

        r = client.post("/api/local-models/activate", json={
            "model_id": "musiq", "enabled": True,
        })
        assert r.status_code == 200
        assert "musiq" in r.json()["active_metrics"]

        # 再启用 clipiqa+，musiq 必须保留
        r = client.post("/api/local-models/activate", json={
            "model_id": "clipiqa+", "enabled": True,
        })
        assert r.status_code == 200
        assert set(r.json()["active_metrics"]) == {"musiq", "clipiqa+"}


def test_deactivating_one_model_keeps_others(tmp_path: Path) -> None:
    """取消勾选其中一个模型时，其余模型保持启用。"""
    cfg, app = _app(tmp_path)
    with TestClient(app) as client:
        state = app.state.pc
        state.cfg.pyiqa_metrics = ["musiq", "clipiqa+"]
        state.cfg.use_pyiqa = True
        state.cfg.pyiqa_metric = "musiq"

        r = client.post("/api/local-models/activate", json={
            "model_id": "musiq", "enabled": False,
        })
        assert r.status_code == 200
        data = r.json()
        assert data["active_metrics"] == ["clipiqa+"], "取消 musiq 不应影响 clipiqa+"
        assert state.cfg.use_pyiqa is True


def test_deactivating_last_model_disables_pyiqa(tmp_path: Path) -> None:
    """取消最后一个模型时才整体关闭。"""
    cfg, app = _app(tmp_path)
    with TestClient(app) as client:
        state = app.state.pc
        state.cfg.pyiqa_metrics = ["musiq"]
        state.cfg.use_pyiqa = True
        state.cfg.pyiqa_metric = "musiq"

        r = client.post("/api/local-models/activate", json={
            "model_id": "musiq", "enabled": False,
        })
        assert r.status_code == 200
        assert r.json()["active_metrics"] == []
        assert state.cfg.use_pyiqa is False


def test_installer_autoconfig_keeps_existing_models(tmp_path: Path) -> None:
    """下载并安装第二个模型后，已启用的第一个不能丢失。"""
    cfg, app = _app(tmp_path)
    with TestClient(app) as client:
        state = app.state.pc
        state.cfg.pyiqa_metrics = ["musiq"]
        state.cfg.pyiqa_metric = "musiq"
        state.cfg.use_pyiqa = True

        # 模拟安装器在完成下载后触发的回调
        installer = state.get_installer()
        assert installer.on_success is not None
        installer.on_success("clipiqa+")

        assert set(state.cfg.pyiqa_metrics) == {"musiq", "clipiqa+"}
        assert state.cfg.use_pyiqa is True

        r = client.get("/api/local-models")
        assert set(r.json()["active_metrics"]) == {"musiq", "clipiqa+"}


def test_local_models_response_reports_all_active(tmp_path: Path) -> None:
    """/api/local-models 要返回全部已启用指标，供前端显示「N 个模型」。"""
    cfg, app = _app(tmp_path)
    with TestClient(app) as client:
        app.state.pc.cfg.pyiqa_metrics = ["musiq", "clipiqa+"]
        app.state.pc.cfg.use_pyiqa = True
        app.state.pc.cfg.pyiqa_metric = "musiq"

        r = client.get("/api/local-models")
        assert r.status_code == 200
        data = r.json()
        assert set(data["active_metrics"]) == {"musiq", "clipiqa+"}
        # 已安装的模型应标记为 active
        active = [m["id"] for m in data["models"] if m["active"]]
        assert set(active) <= {"musiq", "clipiqa+"}


def test_analyze_with_multi_iqa_keeps_l1_metrics_object(tmp_path: Path, monkeypatch) -> None:
    """开启画质模型后评分不能崩：iqa 指标列表不得覆盖 L1 的 metrics 对象。

    回归用户截图的 ``'list' object has no attribute 'sharpness'``：
    旧代码在 ``if cfg.use_pyiqa:`` 里用 ``metrics`` 存指标名列表，
    把外层 ``analyze_image()`` 返回的 ``DeterministicMetrics`` 覆盖了。
    """
    import photocurator.pipeline.orchestrator as orch
    from PIL import Image

    cfg = AppConfig(home=tmp_path / "home", source_dir=tmp_path)
    cfg.ensure_dirs()
    cfg.use_models = False
    cfg.use_subject_detection = False
    cfg.use_rembg = False
    cfg.use_pyiqa = True
    cfg.pyiqa_metrics = ["musiq", "clipiqa+"]
    cfg.pyiqa_metric = "musiq"

    monkeypatch.setattr(orch, "classify_image", lambda img: None)
    seen: list[str] = []

    def fake_iqa(image, metrics, image_path=None, models_dir=None):
        seen.extend(metrics)
        return 0.7

    monkeypatch.setattr(orch, "assess_quality_multi", fake_iqa)

    src = tmp_path / "a.jpg"
    Image.new("RGB", (64, 64), (120, 130, 140)).save(src)
    db = Database(cfg.db_path)
    pid = db.upsert_photo({
        "path": str(src), "rel_path": "a.jpg", "source_root": str(tmp_path),
        "size_bytes": src.stat().st_size, "mtime": 0, "sha256": "iqa-1",
        "phash": None, "width": 64, "height": 64, "format": "jpg",
        "taken_at": None, "thumb_path": None, "decode_error": None,
        "meta_version": 3,
    })

    scored, _ = orch.Pipeline(cfg, db).analyze(tmp_path, use_models=False)
    assert scored == 1
    assert set(seen) == {"musiq", "clipiqa+"}
    # technical_subscores 拿到的是 DeterministicMetrics，五个 L1 指标必须落库
    scores = db.get_scores(pid)
    for name in ("sharpness", "exposure", "noise", "white_balance", "level"):
        assert name in scores, f"L1 指标 {name} 未落库"


def test_status_reports_local_enhance_from_selected_models(tmp_path: Path, monkeypatch) -> None:
    """左侧「本地增强」应反映用户勾选的画质模型，而不是内置模型层的可用性。"""
    import photocurator.server.api as api_module

    cfg, app = _app(tmp_path)
    monkeypatch.setattr(
        api_module, "local_model_status",
        lambda models_dir: [
            {"metric": "musiq", "installed": True},
            {"metric": "clipiqa+", "installed": True},
        ],
    )
    with TestClient(app) as client:
        state = app.state.pc
        state.cfg.pyiqa_metrics = ["musiq", "clipiqa+"]
        state.cfg.pyiqa_metric = "musiq"
        state.cfg.use_pyiqa = True

        le = client.get("/api/status").json()["local_enhance"]
        assert le["enabled"] is True
        assert set(le["ready_metrics"]) == {"musiq", "clipiqa+"}
        assert le["pending_metrics"] == []

        # 已勾选但未安装的模型不能显示为已启用
        state.cfg.pyiqa_metrics = ["nima"]
        le = client.get("/api/status").json()["local_enhance"]
        assert le["enabled"] is False
        assert le["pending_metrics"] == ["nima"]
