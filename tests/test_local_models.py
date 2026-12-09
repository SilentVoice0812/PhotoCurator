"""本地可选模型：状态、进度解析、安装流程、API 端点。"""

from __future__ import annotations

import io
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from photocurator.config import AppConfig
from photocurator import localmodels as lm
from photocurator.localmodels import (
    MODELS,
    InstallManager,
    _parse_download_pct,
    detect_runtime,
    model_status,
)
from photocurator.server.api import create_app


def test_catalog_has_two_models() -> None:
    assert set(MODELS) == {"musiq", "clipiqa+"}
    assert MODELS["musiq"].size_mb == 104
    assert MODELS["clipiqa+"].size_mb == 244


def test_parse_download_percent() -> None:
    assert _parse_download_pct("  0%|          | 0.00/104M") == 0
    assert _parse_download_pct(" 45%|████▌     | 47.4M/104M") == 45
    assert _parse_download_pct("100%|██████████| 104M/104M") == 100
    assert _parse_download_pct("Downloading musiq...") is None


def test_model_status_shape(tmp_path: Path) -> None:
    st = model_status(tmp_path / "models")
    assert len(st) == 2
    for item in st:
        assert {"id", "name", "size_mb", "installed", "runtime_ready", "weight_ready"} <= set(item)
        assert isinstance(item["installed"], bool)
    rt = detect_runtime(tmp_path / "models")
    assert rt["backend"] in ("host", "external", None)


def test_install_manager_rejects_unknown(tmp_path: Path) -> None:
    mgr = InstallManager(tmp_path / "models")
    try:
        mgr.start("no-such-model")
    except ValueError:
        pass
    else:
        raise AssertionError("未知模型应抛 ValueError")


def test_install_manager_success_auto_config(tmp_path: Path, monkeypatch: Any) -> None:
    """模拟完整安装：进度递增、成功后回调、自动启用配置。"""
    import photocurator.localmodels as lm

    class FakeProc:
        def __init__(self, cmd, *a, **kw):
            self.cmd = cmd
            self.stdout = io.StringIO("Collecting torch\nDownloading ...\n")
            self.returncode = 0
            self._waited = False

        def wait(self):
            self._waited = True

    monkeypatch.setattr(lm.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(lm, "detect_runtime", lambda _d: {"host_available": True})

    def fake_verify(self, py, spec):
        return True

    monkeypatch.setattr(InstallManager, "_verify", fake_verify)

    configured: list[str] = []
    mgr = InstallManager(tmp_path / "models", on_success=configured.append)
    assert mgr.start("musiq") is True

    # 等待后台线程完成
    import time
    deadline = time.time() + 5
    while time.time() < deadline:
        snap = mgr.snapshot()
        if not snap["running"]:
            break
        time.sleep(0.05)

    snap = mgr.snapshot()
    assert snap["pct"] == 100, snap
    assert snap["done"] is True, snap
    assert snap["error"] is None, snap
    assert configured == ["musiq"]


def test_install_manager_failure_reports_error(tmp_path: Path, monkeypatch: Any) -> None:
    import photocurator.localmodels as lm

    class FakeProc:
        def __init__(self, cmd, *a, **kw):
            self.stdout = io.StringIO("ERROR: broken\n")
            self.returncode = 1

        def wait(self):
            pass

    monkeypatch.setattr(lm.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(lm, "detect_runtime", lambda _d: {"host_available": True})

    mgr = InstallManager(tmp_path / "models")
    mgr.start("musiq")
    import time
    deadline = time.time() + 5
    while time.time() < deadline:
        if not mgr.snapshot()["running"]:
            break
        time.sleep(0.05)
    snap = mgr.snapshot()
    assert snap["error"] is not None
    assert snap["pct"] < 100


def test_api_local_models_endpoints(tmp_path: Path) -> None:
    cfg = AppConfig(home=tmp_path / "home", source_dir=tmp_path)
    cfg.ensure_dirs()
    client = TestClient(create_app(cfg))

    r = client.get("/api/local-models")
    assert r.status_code == 200
    data = r.json()
    assert len(data["models"]) == 2
    assert "job" in data and "runtime" in data

    r = client.get("/api/local-models/progress")
    assert r.status_code == 200
    assert "pct" in r.json()

    r = client.post("/api/local-models/install", json={"model_id": "bogus"})
    assert r.status_code == 400

    r = client.post("/api/local-models/cancel")
    assert r.status_code == 200
    assert "ok" in r.json()

    assert "active_metric" in data
    assert all("active" in m for m in data["models"])

    r = client.post("/api/local-models/clear-error")
    assert r.status_code == 200 and r.json()["ok"]


def test_activate_model_persists_and_guards(tmp_path: Path) -> None:
    """启用/停用模型必须持久化，且未安装的模型不能启用。"""
    from photocurator.config import apply_settings

    cfg = AppConfig(home=tmp_path / "home", source_dir=tmp_path)
    cfg.ensure_dirs()
    apply_settings(cfg, cfg.home)
    client = TestClient(create_app(cfg))

    # 未安装的模型不能启用
    r = client.post("/api/local-models/activate", json={"model_id": "musiq", "enabled": True})
    assert r.status_code == 409

    # 模拟已验证安装
    from photocurator.localmodels import mark_verified
    mark_verified(cfg.models_dir, "musiq")

    r = client.post("/api/local-models/activate", json={"model_id": "musiq", "enabled": True})
    assert r.status_code == 200
    assert r.json()["active_metric"] == "musiq"

    data = client.get("/api/local-models").json()
    assert data["active_metric"] == "musiq"
    assert next(m for m in data["models"] if m["id"] == "musiq")["active"] is True

    # 停用持久化
    r = client.post("/api/local-models/activate", json={"model_id": "musiq", "enabled": False})
    assert r.status_code == 200
    assert r.json()["active_metric"] is None
    assert client.get("/api/local-models").json()["active_metric"] is None


def test_assess_quality_external_worker_when_host_missing(tmp_path: Path, monkeypatch: Any) -> None:
    """打包版场景：主进程无 torch，改用外部 worker 子进程推理。"""
    from PIL import Image
    import photocurator.scoring.iqa as iqa_mod

    src = tmp_path / "p.jpg"
    Image.new("RGB", (32, 32), (120, 120, 120)).save(src)

    # 强制判定主进程无 pyiqa
    monkeypatch.setattr(iqa_mod, "available", lambda: (False, "no torch in frozen app"))

    calls: list[tuple[str, object]] = []

    class FakeWorker:
        def score(self, metric, path):
            calls.append((metric, path))
            return 0.73

    monkeypatch.setattr("photocurator.localmodels.get_worker", lambda py: FakeWorker())
    monkeypatch.setattr("photocurator.localmodels.detect_runtime",
                        lambda d: {"external_available": True})
    monkeypatch.setattr("photocurator.localmodels.runtime_python",
                        lambda d: tmp_path / "runtime" / "python.exe")

    out = iqa_mod.assess_quality(
        Image.open(src), "musiq", image_path=src, models_dir=tmp_path / "models"
    )
    assert out == 0.73
    assert calls == [("musiq", src)]


def test_assess_quality_degrades_without_runtime(tmp_path: Path, monkeypatch: Any) -> None:
    """主进程无 torch 且未下载外部模型：返回 None，不影响主流程。"""
    from PIL import Image
    import photocurator.scoring.iqa as iqa_mod

    monkeypatch.setattr(iqa_mod, "available", lambda: (False, "no torch"))
    out = iqa_mod.assess_quality(
        Image.new("RGB", (8, 8)), "musiq",
        image_path=tmp_path / "x.jpg", models_dir=tmp_path / "models",
    )
    assert out is None



def test_install_cancel_terminates_subprocess(tmp_path: Path, monkeypatch: Any) -> None:
    """取消下载应立即终止子进程，不卡在 pip 输出空档。"""
    import threading
    import time

    import photocurator.localmodels as lm

    terminated: list[bool] = []
    gate = threading.Event()

    class FakeProc:
        def __init__(self, cmd, *a, **kw):
            self.stdout = io.StringIO("")

        def poll(self):
            return None

        def terminate(self):
            terminated.append(True)
            gate.set()

        def wait(self):
            gate.wait(5)

    monkeypatch.setattr(lm.subprocess, "Popen", FakeProc)
    monkeypatch.setattr(lm, "detect_runtime", lambda d: {"host_available": False})

    mgr = InstallManager(tmp_path / "models")
    mgr.start("musiq")
    deadline = time.time() + 3
    while time.time() < deadline and mgr._proc is None:
        time.sleep(0.02)
    assert mgr.cancel() is True
    assert terminated, "取消应 terminate 当前子进程"


def test_system_python_in_frozen_app_never_returns_exe(tmp_path: Path, monkeypatch: Any) -> None:
    """打包版 sys.executable 是 PhotoCurator.exe，不能被当成 Python 解释器。"""
    import sys

    import photocurator.localmodels as lm

    fake_python = tmp_path / "Python313" / "python.exe"
    fake_python.parent.mkdir(parents=True)
    fake_python.touch()

    class FakeCompleted:
        returncode = 0
        stdout = f"{fake_python}\n"

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kw: Any) -> FakeCompleted:
        calls.append(cmd)
        return FakeCompleted()

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(lm.subprocess, "run", fake_run)
    monkeypatch.delenv("PHOTOCURATOR_PYTHON", raising=False)

    got = lm.system_python()
    assert got == fake_python
    assert calls and calls[0][:2] == ["py", "-3"], calls


def test_install_venv_uses_system_python_not_app_exe(tmp_path: Path, monkeypatch: Any) -> None:
    """创建 venv 必须用真实 Python，否则会启动第二个 PhotoCurator 实例。"""
    import time

    import photocurator.localmodels as lm

    real_py = tmp_path / "realpython.exe"
    cmds: list[list[str]] = []

    def fake_run_cmd(self: Any, cmd: list[str], job: Any, weight: int, base: int = 0) -> None:
        cmds.append(cmd)

    monkeypatch.setattr(lm, "system_python", lambda: real_py)
    monkeypatch.setattr(lm, "detect_runtime", lambda d: {"host_available": False})
    monkeypatch.setattr(InstallManager, "_run_cmd", fake_run_cmd)
    monkeypatch.setattr(InstallManager, "_download_weight", lambda self, py, spec, job: None)
    monkeypatch.setattr(InstallManager, "_verify", lambda self, py, spec: True)

    mgr = InstallManager(tmp_path / "models")
    assert mgr.start("musiq") is True
    deadline = time.time() + 5
    while time.time() < deadline and mgr.snapshot()["running"]:
        time.sleep(0.02)

    assert cmds
    assert cmds[0][0] == str(real_py)
    assert cmds[0][1:3] == ["-m", "venv"]


def test_child_env_injects_sitecustomize(tmp_path: Path, monkeypatch: Any) -> None:
    """venv 孙进程靠 PYTHONPATH 里的 sitecustomize 关闭控制台窗口。"""
    import photocurator.localmodels as lm

    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "existing"))
    env = lm._child_env(tmp_path / "models")

    boot = tmp_path / "models" / "bootstrap"
    assert (boot / "sitecustomize.py").is_file()
    sc = (boot / "sitecustomize.py").read_text(encoding="utf-8")
    assert "FreeConsole" in sc and "ctypes" in sc
    assert env["PYTHONPATH"].startswith(str(boot))
    assert str(tmp_path / "existing") in env["PYTHONPATH"]


def test_install_subprocesses_hide_console_windows(tmp_path: Path, monkeypatch: Any) -> None:
    """创建 venv / pip 安装时子进程必须带 CREATE_NO_WINDOW 且注入 bootstrap。"""
    import os

    import photocurator.localmodels as lm

    seen: list[dict[str, Any]] = []

    class FakeProc:
        def __init__(self, cmd, *a, **kw):
            seen.append(kw)
            self.stdout = io.StringIO("")
            self.returncode = 0

        def wait(self):
            pass

    monkeypatch.setattr(lm.subprocess, "Popen", FakeProc)
    mgr = InstallManager(tmp_path / "models")
    mgr._run_cmd(["python", "-m", "pip", "install", "x"], mgr.job, weight=1)
    mgr._download_weight(
        tmp_path / "py.exe", lm.MODELS["musiq"], mgr.job
    )

    assert len(seen) == 2
    for kw in seen:
        assert kw.get("creationflags") is not None
        if os.name == "nt":
            assert kw["creationflags"] & getattr(lm.subprocess, "CREATE_NO_WINDOW")
        assert "bootstrap" in kw["env"]["PYTHONPATH"]


# ---------------------------------------------------------------------------
# worker 超时保护：worker 卡死不能拖住整个评分流程
# ---------------------------------------------------------------------------
def test_worker_call_has_timeout(tmp_path) -> None:
    """worker 推理必须有超时，否则 worker 卡死会把主进程永久阻塞。

    真实事故：打包版跑「重新评分」时，外部 IQA worker 启动后不返回输出，
    ``proc.stdout.readline()`` 无限期阻塞 → 主进程无响应（界面点不动）。
    """
    worker = lm.IqaWorker(tmp_path / "py.exe", models_dir=tmp_path)
    assert lm.IqaWorker.CALL_TIMEOUT > 0, "必须设置非零超时"


def test_worker_timeout_does_not_block(tmp_path, monkeypatch) -> None:
    """模拟 worker 不返回数据：应在超时后降级返回 None，而不是卡住。"""
    worker = lm.IqaWorker(tmp_path / "py.exe", models_dir=tmp_path)
    # 把超时调小，测试跑得快
    worker.CALL_TIMEOUT = 0.3

    class StuckProc:
        stdin = None
        stdout = None

        def poll(self):
            return None

        def terminate(self):
            pass

        def kill(self):
            pass

    proc = StuckProc()
    proc.stdin = type("S", (), {"write": lambda self, s: None, "flush": lambda self: None})()
    monkeypatch.setattr(worker, "_ensure", lambda: proc)
    monkeypatch.setattr(worker, "close", lambda: None)

    t0 = time.time()
    out = worker.score("musiq", "x.jpg")
    elapsed = time.time() - t0
    assert out is None, "超时后应降级返回 None"
    assert elapsed < 5, f"应在超时后尽快返回，实际耗时 {elapsed:.1f}s"


def test_worker_disables_after_repeated_failures(tmp_path, monkeypatch) -> None:
    """连续失败 3 次后停用 worker，避免每张图都白等几十秒加载 torch。"""
    worker = lm.IqaWorker(tmp_path / "py.exe", models_dir=tmp_path)

    class DeadProc:
        stdin = None
        stdout = None

        def poll(self):
            return None

        def terminate(self):
            pass

    proc = DeadProc()
    proc.stdin = type("S", (), {"write": lambda self, s: None, "flush": lambda self: None})()
    monkeypatch.setattr(worker, "_ensure", lambda: proc)
    monkeypatch.setattr(worker, "close", lambda: None)

    for _ in range(3):
        assert worker.score("musiq", "x.jpg") is None
    assert worker._disabled is True, "连续失败后应停用 worker"
    # 停用后不再启动进程
    assert worker.score("musiq", "x.jpg") is None


def test_worker_code_redirects_stdout() -> None:
    """worker 必须把 stdout 重定向到 stderr，保持协议流干净。

    真实事故：pyiqa 加载权重时往 stdout 打 "Loading pretrained model MUSIQ
    from ..."，混进 JSON 协议流，主进程 json.loads 直接失败
    （"Expecting value: line 1 column 1"），外部 IQA 完全不可用。
    """
    code = lm._WORKER_CODE
    assert "_protocol_out = sys.stdout" in code, "必须保留原始 stdout 引用"
    assert "sys.stdout = sys.stderr" in code, "必须把 stdout 重定向到 stderr"
    assert "_protocol_out.write" in code, "响应必须写到原始 stdout"


def test_read_line_skips_noise_lines(tmp_path, monkeypatch) -> None:
    """协议流里混入库打印的日志时，应跳过噪声读到真正的 JSON 响应。"""
    worker = lm.IqaWorker(tmp_path / "py.exe", models_dir=tmp_path)

    class FakeStdout:
        def __init__(self):
            self.lines = [
                "Loading pretrained model MUSIQ from C:/x.pth\n",
                "\n",
                '{"ok": true, "score": 0.75}\n',
            ]

        def readline(self):
            return self.lines.pop(0) if self.lines else ""

    class FakeProc:
        stdout = FakeStdout()
        stdin = None

        def poll(self):
            return None

    out = worker._read_line(FakeProc())
    assert "score" in out, f"应跳过噪声读到 JSON，实际 {out!r}"
    import json as _json

    assert _json.loads(out)["score"] == 0.75
