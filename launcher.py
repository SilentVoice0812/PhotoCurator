"""桌面版启动入口（PyInstaller 专用，Windows / macOS 通用）。

PyInstaller 会把入口脚本作为顶层模块 ``__main__`` 执行，因此在包内部使用
相对导入会报 "attempted relative import with no known parent package"。
这里放在项目根目录，改用绝对导入，保证冻结后也能正确解析包内模块。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from photocurator.desktop import run

#: 持有锁文件，进程退出时由操作系统自动释放
_lock_handle = None


def _acquire_single_instance() -> bool:
    """同一数据目录只允许一个桌面实例，避免 SQLite 多进程写锁冲突。"""
    global _lock_handle
    raw = os.environ.get("PHOTOCURATOR_HOME")
    home = Path(raw).expanduser() if raw else Path.home() / ".photocurator"
    try:
        home.mkdir(parents=True, exist_ok=True)
        f = open(home / "app.lock", "a+b")
        f.write(b"\0")
        f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        _lock_handle = f
        return True
    except Exception:
        try:
            f.close()
        except Exception:
            pass
        _show_already_running()
        return False


def _show_already_running() -> None:
    """尽力提示用户已有实例在运行；无 GUI 的平台上只写 stderr。"""
    message = "PhotoCurator 已在运行，或数据目录被另一个实例占用。请关闭已有窗口后再打开。"
    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(0, message, "PhotoCurator", 0x10)
            return
        except Exception:
            pass
    print(message, file=sys.stderr, flush=True)


def main() -> int:
    if not _acquire_single_instance():
        return 2
    # PHOTOCURATOR_NO_WINDOW=1：只起本地服务不开窗口（冒烟测试 / CI 验证安装包用）
    window = os.environ.get("PHOTOCURATOR_NO_WINDOW", "").strip() != "1"
    return run(port=8760, debug=False, window=window)


if __name__ == "__main__":
    sys.exit(main())
