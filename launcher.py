"""Windows 桌面版启动入口（PyInstaller 专用）。

PyInstaller 会把入口脚本作为顶层模块 ``__main__`` 执行，因此在包内部使用
相对导入会报 "attempted relative import with no known parent package"。
这里放在项目根目录，改用绝对导入，保证冻结后也能正确解析包内模块。
"""

from __future__ import annotations

import sys

from photocurator.desktop import run


def main() -> int:
    return run(port=8760, debug=False)


if __name__ == "__main__":
    sys.exit(main())
