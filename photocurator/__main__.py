"""打包入口：双击exe直接启动桌面窗口。

开发环境下 ``python -m photocurator`` 也走这里，等价于 ``photocurator desktop``。
"""

from __future__ import annotations

import sys

from photocurator.desktop import run


def main() -> int:
    return run(port=8760, debug=False)


if __name__ == "__main__":
    sys.exit(main())
