"""全屏预览接口回归测试：原生格式直返、RAW/HEIC 转 JPEG。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image

from photocurator.config import AppConfig
from photocurator.server.api import create_app
from photocurator.storage.db import Database
from tests.test_pipeline import make_test_image


def _add_photo(db: Database, src: Path, tmp_path: Path, fmt: str, digest: str) -> int:
    size = src.stat().st_size if src.exists() else 0
    mtime = src.stat().st_mtime if src.exists() else 0
    return db.upsert_photo(
        {
            "path": str(src), "rel_path": src.name, "source_root": str(tmp_path),
            "size_bytes": size, "mtime": mtime,
            "sha256": digest, "phash": None, "width": 320, "height": 240,
            "format": fmt, "thumb_path": None, "decode_error": None,
            "meta_version": 3,
        }
    )


def _client_and_db(tmp_path: Path):
    cfg = AppConfig(home=tmp_path / "home", source_dir=tmp_path)
    cfg.ensure_dirs()
    db = Database(cfg.db_path)
    return TestClient(create_app(cfg)), db, cfg


def test_preview_native_jpeg_returns_original(tmp_path: Path) -> None:
    """JPEG 直接返回原文件（字节一致），不重编码。"""
    src = tmp_path / "photo.jpg"
    make_test_image(src, 3)
    client, db, _ = _client_and_db(tmp_path)
    pid = _add_photo(db, src, tmp_path, "jpg", "native123")
    with client:
        r = client.get(f"/api/preview/{pid}")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("image/jpeg")
    assert r.content == src.read_bytes()
    # 不应生成 preview 缓存（新旧命名都不应有）
    assert not (tmp_path / "home" / "thumbs" / "preview" / "native123.jpg").exists()
    assert not (tmp_path / "home" / "thumbs" / "preview" / "native123_hq.jpg").exists()


def test_preview_raw_converted_to_jpeg_and_cached(tmp_path: Path, monkeypatch: Any) -> None:
    """NEF 经 open_image 解码转成 JPEG 返回，并落缓存供下次复用。"""
    src = tmp_path / "DSC_0001.NEF"
    src.write_bytes(b"fake-nef-bytes")
    client, db, cfg = _client_and_db(tmp_path)
    pid = _add_photo(db, src, tmp_path, "nef", "rawhash456")

    # 用一张真实 JPEG 顶替 RAW 解码结果，验证接口确实用 open_image 转码
    surrogate = tmp_path / "surrogate.jpg"
    make_test_image(surrogate, 5)
    calls = []

    def fake_open_image(path: Path):
        calls.append(path)
        return Image.open(surrogate)

    import photocurator.server.api as api_mod
    monkeypatch.setattr(api_mod, "open_image", fake_open_image)

    with client:
        r1 = client.get(f"/api/preview/{pid}")
    assert r1.status_code == 200
    assert r1.headers["content-type"].startswith("image/jpeg")
    # 返回的是 JPEG 字节（不是原始 fake-nef-bytes）
    assert r1.content[:2] == b"\xff\xd8"
    assert len(calls) == 1

    cached = cfg.thumb_dir / "preview" / "rawhash456_hq.jpg"
    assert cached.exists()
    # v2 缓存与旧 1600 长边缓存隔离，避免命中糊图
    assert not (cfg.thumb_dir / "preview" / "rawhash456.jpg").exists()

    with client:
        r2 = client.get(f"/api/preview/{pid}")
    assert r2.status_code == 200
    assert r2.content == r1.content
    # 第二次命中缓存，不应再次解码
    assert len(calls) == 1


def test_full_preview_keeps_original_resolution(tmp_path: Path) -> None:
    """全屏预览必须保持原始分辨率，放大才不糊（v2 关键行为）。"""
    big = Image.new("RGB", (2400, 1600), (100, 110, 120))
    out = tmp_path / "preview"
    from photocurator.pipeline.scanner import make_full_preview
    p = make_full_preview(big, out, "bigdigest")
    with Image.open(p) as result:
        assert result.size == (2400, 1600)


def test_preview_missing_file_returns_404(tmp_path: Path) -> None:
    src = tmp_path / "gone.jpg"
    client, db, _ = _client_and_db(tmp_path)
    pid = _add_photo(db, src, tmp_path, "jpg", "gone123")
    with client:
        r = client.get(f"/api/preview/{pid}")
    assert r.status_code == 404
