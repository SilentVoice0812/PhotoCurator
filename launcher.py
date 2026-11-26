"""Windows 桌面版启动入口（PyInstaller 专用）。

PyInstaller 会把入口脚本作为顶层模块 ``__main__`` 执行，因此在包内部使用
相对导入会报 "attempted relative import with no known parent package"。
这里放在项目根目录，改用绝对导入，保证冻结后也能正确解析包内模块。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from photocurator.desktop import run

#: 持有锁文件，进程退出时才由 Windows 自动释放
_lock_handle = None


def _acquire_single_instance() -> bool:
    """同一数据目录只允许一个桌面实例，避免 SQLite 多进程写锁冲突。"""
    global _lock_handle
    try:
        import msvcrt

        raw = os.environ.get("PHOTOCURATOR_HOME")
        home = Path(raw).expanduser() if raw else Path.home() / ".photocurator"
        home.mkdir(parents=True, exist_ok=True)
        f = open(home / "app.lock", "a+b")
        f.write(b"\0")
        f.flush()
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        _lock_handle = f
        return True
    except Exception:
        try:
            import ctypes

            ctypes.windll.user32.MessageBoxW(
                0,
                "PhotoCurator 已在运行，或数据目录被另一个实例占用。\n"
                "请关闭已有窗口后再打开。",
                "PhotoCurator",
                0x10,
            )
        except Exception:
            pass
        return False


def main() -> int:
    if not _acquire_single_instance():
        return 2
    return run(port=8760, debug=False)


if __name__ == "__main__":
    sys.exit(main())
