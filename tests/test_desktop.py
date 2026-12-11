"""桌面壳的 pywebview 版本兼容回归测试。"""

from __future__ import annotations

from photocurator.desktop import DesktopApp, start_webview


class _FakeWindow:
    pass


class _FakeWebview:
    def __init__(self) -> None:
        self.create_kwargs: dict = {}
        self.start_kwargs: dict = {}

    def create_window(self, title, url, **kwargs):
        self.create_kwargs = kwargs
        return _FakeWindow()


class _ModernWebview(_FakeWebview):
    def start(self, debug: bool = False):
        # 新版签名没有 js_api，传错会像 pywebview 6.2.1 那样 TypeError
        self.start_kwargs = {"debug": debug}


class _LegacyWebview(_FakeWebview):
    def start(self, js_api=None, debug: bool = False):
        self.start_kwargs = {"js_api": js_api, "debug": debug}


def test_modern_pywebview_uses_create_window_js_api() -> None:
    fake = _ModernWebview()
    api = DesktopApp()
    start_webview(fake, "http://127.0.0.1:8760/", api)
    assert fake.create_kwargs["js_api"] is api
    assert fake.start_kwargs == {"debug": False}
    assert api._window is not None


def test_legacy_pywebview_uses_start_js_api() -> None:
    fake = _LegacyWebview()
    api = DesktopApp()
    start_webview(fake, "http://127.0.0.1:8760/", api)
    assert "js_api" not in fake.create_kwargs
    assert fake.start_kwargs == {"js_api": api, "debug": False}


class _FakeDialogEnum:
    FOLDER = 20


class _FakeDialogWebview:
    FileDialog = _FakeDialogEnum
    FOLDER_DIALOG = 20


class _FakeDialogWindow:
    def __init__(self) -> None:
        self.kwargs: dict = {}

    def create_file_dialog(self, **kwargs):
        self.kwargs = kwargs
        return [r"D:\NIKON\test"]


def test_select_folder_uses_pywebview_native_dialog() -> None:
    api = DesktopApp()
    window = _FakeDialogWindow()
    api.set_window(window, _FakeDialogWebview)
    assert api.select_folder() == r"D:\NIKON\test"
    assert window.kwargs["dialog_type"] == 20
    assert window.kwargs["allow_multiple"] is False


def test_launcher_headless_flag(monkeypatch) -> None:
    """PHOTOCURATOR_NO_WINDOW=1 时不开窗口（冒烟测试 / CI 验证安装包用）。"""
    import importlib
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    launcher = importlib.import_module("launcher")

    calls: dict = {}
    monkeypatch.setattr(launcher, "_acquire_single_instance", lambda: True)
    monkeypatch.setattr(launcher, "run", lambda **kw: calls.update(kw) or 0)

    monkeypatch.setenv("PHOTOCURATOR_NO_WINDOW", "1")
    assert launcher.main() == 0
    assert calls["window"] is False

    monkeypatch.delenv("PHOTOCURATOR_NO_WINDOW", raising=False)
    calls.clear()
    assert launcher.main() == 0
    assert calls["window"] is True
