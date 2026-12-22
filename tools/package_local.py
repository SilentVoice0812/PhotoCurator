"""一键本地打包：构建前端 -> PyInstaller -> zip -> sha256。

用途（用户约定 2026-12-14）：每次改完代码都要出一个**最新的本地包**给用户测试，
发布到 GitHub Releases 需用户另行明确指示，本脚本只做本地产物，不推送。

用法（项目根目录）::

    .venv/Scripts/python.exe tools/package_local.py

行为：
1. 自动挑选下一个未被占用的 ``dist_vN`` / ``build_vN``（不会覆盖旧包）；
2. 先 ``cd web && npm run build``，确保最新前端（含 i18n）进入安装包；
3. 调用 ``pyinstaller photocurator.spec``，onedir 输出；
4. 压缩为 ``PhotoCurator-win64.zip`` 并生成 ``.sha256``；
5. 打印产物目录与校验值，直接发给用户即可。
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


def resolve_npm() -> str:
    """解析 npm 可执行文件：Windows 上是 npm.cmd，Python 子进程不能直接调 npm。"""
    for name in ("npm", "npm.cmd"):
        found = shutil.which(name)
        if found:
            return found
    # 找不到时退回名字，让操作系统按 PATHEXT 规则解析（正常开发环境都有 npm）
    return "npm"

ROOT = Path(__file__).resolve().parents[1]


def pick_python() -> str:
    """优先用项目虚拟环境，其次当前解释器。"""
    candidates = [
        ROOT / ".venv" / "Scripts" / "python.exe",  # Windows
        ROOT / ".venv" / "bin" / "python",          # macOS / Linux
    ]
    for p in candidates:
        if p.exists():
            return str(p)
    return sys.executable


def next_version() -> tuple[int, Path, Path]:
    """返回下一个版本号 = 现有 dist_vN / build_vN 的最大 N + 1。

    不能从 1 开始找空位：历史包里可能缺号（如没有 dist_v1），
    那样会打出「v1」这种看起来像旧版的包，与用户看到的最新版号对不上。
    """
    max_n = 0
    for entry in ROOT.iterdir():
        if not entry.is_dir():
            continue
        for prefix in ("dist_v", "build_v"):
            if entry.name.startswith(prefix) and entry.name[len(prefix):].isdigit():
                max_n = max(max_n, int(entry.name[len(prefix):]))
    n = max_n + 1
    return n, ROOT / f"dist_v{n}", ROOT / f"build_v{n}"


def run(cmd: list[str], *, cwd: Path) -> None:
    print(f"\n[package_local] $ {' '.join(cmd)}   (cwd={cwd})", flush=True)
    subprocess.run(cmd, cwd=str(cwd), check=True)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description="一键本地打包 PhotoCurator 桌面版")
    ap.add_argument("--skip-frontend", action="store_true",
                    help="跳过前端构建（调试用，默认会重新 npm run build）")
    ap.add_argument("--version", type=int, default=None,
                    help="指定版本号 N，产物为 dist_vN（默认自动递增）")
    args = ap.parse_args()

    python = pick_python()

    if not args.skip_frontend:
        run([resolve_npm(), "run", "build"], cwd=ROOT / "web")

    if args.version is not None:
        n = args.version
        dist = ROOT / f"dist_v{n}"
        build = ROOT / f"build_v{n}"
        if dist.exists() or build.exists():
            print(f"[package_local] 版本 v{n} 已存在，请换一个版本号", file=sys.stderr)
            return 2
    else:
        n, dist, build = next_version()

    run([
        python, "-m", "PyInstaller", "photocurator.spec",
        "--noconfirm", "--clean",
        "--distpath", str(dist),
        "--workpath", str(build),
    ], cwd=ROOT)

    exe_dir = dist / "PhotoCurator"
    if not (exe_dir / "PhotoCurator.exe").exists():
        print(f"[package_local] 未找到 {exe_dir / 'PhotoCurator.exe'}，打包失败", file=sys.stderr)
        return 3

    zip_path = dist / "PhotoCurator-win64.zip"
    print(f"\n[package_local] 压缩 {exe_dir} -> {zip_path}", flush=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for f in sorted(exe_dir.rglob("*")):
            if f.is_file():
                zf.write(f, f.relative_to(dist))

    digest = sha256_of(zip_path)
    sha_path = dist / "PhotoCurator-win64.zip.sha256"
    sha_path.write_text(f"{digest}  PhotoCurator-win64.zip\n", encoding="utf-8")

    size_mb = zip_path.stat().st_size / 1024 / 1024
    print("\n" + "=" * 64, flush=True)
    print(f"[package_local] 完成：本地包 v{n}", flush=True)
    print(f"目录: {dist}", flush=True)
    print(f"EXE : {exe_dir / 'PhotoCurator.exe'}", flush=True)
    print(f"ZIP : {zip_path}  ({size_mb:.1f} MB)", flush=True)
    print(f"SHA256: {digest}", flush=True)
    print("=" * 64, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
