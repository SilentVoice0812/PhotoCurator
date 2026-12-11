"""桌面壳：pywebview（Windows WebView2 / macOS WKWebView）+ 本地 FastAPI 服务。

**为什么选 pywebview 而不是 Electron**：
- Windows 10/21H2+ 自带 WebView2 运行时，无需用户额外安装（Electron 要打包 ~150 MB）；
- 前端复用已构建的 React 产物，后端仍是本地 FastAPI，栈一致；
- 安装包可用 PyInstaller onedir 压到 ~120 MB（不含模型）。

启动流程：
1. 在**随机空闲端口**上启动 uvicorn（后台线程）；
2. 创建 pywebview 窗口加载该地址；
3. 窗口关闭时停止服务。

用法::

    photocurator-desktop
"""

from __future__ import annotations

import inspect
import socket
import threading
import time
from pathlib import Path

import uvicorn


def find_free_port(preferred: int = 8760) -> int:
    """优先用指定端口，被占用则自动找一个空闲端口。"""
    for port in [preferred, *range(8761, 8800)]:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class DesktopApp:
    """暴露给前端的 JS API（通过 window.pywebview.api 访问）。"""

    def __init__(self) -> None:
        self._window = None
        self._webview = None

    def set_window(self, window, webview_module=None) -> None:
        self._window = window
        self._webview = webview_module

    def select_folder(self) -> str | None:
        """打开系统文件夹选择对话框，返回所选路径。

        打包版不包含 tkinter，必须用 pywebview 自带的原生文件夹对话框。
        """
        if self._window is not None and self._webview is not None:
            try:
                dialog_enum = getattr(self._webview, "FileDialog", None)
                dialog_type = (
                    dialog_enum.FOLDER if dialog_enum is not None
                    else self._webview.FOLDER_DIALOG
                )
                chosen = self._window.create_file_dialog(
                    dialog_type=dialog_type, allow_multiple=False
                )
                if chosen:
                    return str(chosen[0])
            except Exception:
                pass
        # 浏览器模式/开发环境：tkinter 可用时降级
        try:
            import tkinter as tk
            from tkinter import filedialog
        except Exception:
            return None
        try:
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            path = filedialog.askdirectory(title="选择照片目录")
            root.destroy()
            return path or None
        except Exception:
            return None


def start_webview(webview_module, url: str, api: "DesktopApp", debug: bool = False) -> None:
    """按 pywebview 版本放置 js_api，兼容 4.x/5.x/6.x。

    pywebview >= 5 把 ``js_api`` 从 ``start()`` 移到了 ``create_window()``；
    冻结后的 exe 里如果传错位置会直接 TypeError 秒退。
    """
    legacy_js_api = "js_api" in inspect.signature(webview_module.start).parameters
    window_kwargs = dict(
        width=1440, height=920, min_size=(1080, 680),
        background_color="#F7F5F0",
    )
    if legacy_js_api:
        window = webview_module.create_window(
            "PhotoCurator · 影像筛选工作台", url, **window_kwargs
        )
    else:
        window = webview_module.create_window(
            "PhotoCurator · 影像筛选工作台", url, js_api=api, **window_kwargs
        )
    api.set_window(window, webview_module)
    if legacy_js_api:
        webview_module.start(js_api=api, debug=debug)
    else:
        webview_module.start(debug=debug)


def run(port: int = 8760, debug: bool = False, window: bool = True) -> int:
    """启动桌面应用。

    ``window=False`` 时只起本地服务、不开窗口（冒烟测试 / CI 用）：打包版无法用
    ``photocurator serve``，没有这个开关就没法在无人值守环境里验证安装包。
    """
    if window:
        try:
            import webview  # type: ignore
        except Exception:
            print("未安装 pywebview。请执行：pip install pywebview", flush=True)
            print("或使用浏览器模式：photocurator serve", flush=True)
            return 2

    from .server.api import create_app

    actual_port = find_free_port(port)
    app = create_app()
    config = uvicorn.Config(app, host="127.0.0.1", port=actual_port, log_level="warning")
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # 等服务真正起来
    for _ in range(80):
        if server.started:
            break
        time.sleep(0.05)

    url = f"http://127.0.0.1:{actual_port}/"
    print(f"PhotoCurator 桌面端启动：{url}", flush=True)

    if not window:
        print("无窗口模式（PHOTOCURATOR_NO_WINDOW=1），Ctrl+C 退出", flush=True)
        try:
            while thread.is_alive():
                thread.join(timeout=0.5)
        except KeyboardInterrupt:
            pass
        server.should_exit = True
        thread.join(timeout=5)
        return 0

    api = DesktopApp()
    start_webview(webview, url, api, debug=debug)

    server.should_exit = True
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
