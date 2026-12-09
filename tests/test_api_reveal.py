"""右键「打开文件所在位置」接口测试。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from photocurator.config import AppConfig
from photocurator.server.api import create_app
from photocurator.storage.db import Database


def _setup(tmp_path: Path, make_file: bool = True):
    cfg = AppConfig(home=tmp_path / "home", source_dir=tmp_path)
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    src = tmp_path / "photo.jpg"
    if make_file:
        src.write_bytes(b"fake-jpeg")
    pid = db.upsert_photo(
        {
            "path": str(src), "rel_path": src.name, "source_root": str(tmp_path),
            "size_bytes": 9 if make_file else 0, "mtime": 0,
            "sha256": "reveal123", "phash": None, "width": 10, "height": 10,
            "format": "jpg", "thumb_path": None, "decode_error": None,
            "meta_version": 3,
        }
    )
    return TestClient(create_app(cfg)), db, pid, src


def test_reveal_opens_explorer_and_selects_file(tmp_path: Path, monkeypatch: Any) -> None:
    client, db, pid, src = _setup(tmp_path)
    calls = []

    class FakePopen:
        def __init__(self, args, *a, **kw):
            calls.append(args)

    import photocurator.server.api as api_mod
    monkeypatch.setattr(api_mod.subprocess, "Popen", FakePopen)
    # 让平台分支固定走 Windows（测试环境与目标平台一致）
    monkeypatch.setattr(api_mod.sys, "platform", "win32")

    with client:
        r = client.get(f"/api/reveal/{pid}")
    assert r.status_code == 200
    assert r.json()["ok"] is True
    assert len(calls) == 1
    assert calls[0][0] == "explorer"
    assert calls[0][1] == f"/select,{src}"


def test_reveal_missing_file_returns_404(tmp_path: Path) -> None:
    client, db, pid, src = _setup(tmp_path, make_file=False)
    with client:
        r = client.get(f"/api/reveal/{pid}")
    assert r.status_code == 404


def test_reveal_unknown_id_returns_404(tmp_path: Path) -> None:
    client, db, pid, src = _setup(tmp_path)
    with client:
        r = client.get("/api/reveal/99999")
    assert r.status_code == 404
