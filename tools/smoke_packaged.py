"""打包版冒烟测试：确认安装包真的用上了 CLIP ONNX，而不是悄悄退回启发式。

用法（项目根目录，打包完成后）::

    .venv/Scripts/python.exe tools/smoke_packaged.py --exe dist_v23/PhotoCurator/PhotoCurator.exe

做的事：

1. 建临时 ``PHOTOCURATOR_HOME`` 与临时源目录（从本机图库**复制**几张原图，绝不改动原图）；
2. 以 ``PHOTOCURATOR_NO_WINDOW=1`` 启动安装包（不开窗口，不碰用户正在运行的实例）；
3. 查 ``/api/config``：断言 ``classifier_status.clip_backend == "clip-onnx"`` 且可用；
4. 触发一次扫描，等管线跑完，读 ``/api/photos`` 看分类结果；
5. 结束后关掉这个测试实例。

为什么需要它：模型缺失、onnxruntime 没被打进去、文本库与模板不一致时，
打包版会**静默**退回纯启发式（cos 召回 86.4% vs 92.4%），界面上看不出区别。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from pathlib import Path

DB = Path.home() / ".photocurator" / "photocurator.db"
IMG_SUFFIX = (".jpg", ".jpeg", ".png")


def pick_photos(per_group: int) -> list[Path]:
    """从本机图库挑两组：漫展目录（应为 cos）与日常目录。"""
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True, timeout=10)
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute("SELECT id, path, source_root FROM photos")]
    con.close()
    rows = [r for r in rows if r["path"] and Path(r["path"]).exists()
            and Path(r["path"]).suffix.lower() in IMG_SUFFIX]
    rows.sort(key=lambda r: r["id"])

    def is_cos(root: str | None) -> bool:
        r = (root or "").upper()
        return ("COMIC" in r or r.endswith("\\P2") or r.endswith("\\P5")
                or r.endswith("\\P6") or "P2-2" in r or "20261205" in r)

    cos = [r for r in rows if is_cos(r["source_root"])]
    other = [r for r in rows if not is_cos(r["source_root"])]
    out: list[Path] = []
    for group in (cos, other):
        if not group:
            continue
        step = len(group) / per_group
        out += [Path(group[int(i * step)]["path"]) for i in range(per_group)]
    return out


def get_json(url: str, timeout: float = 10.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def post_json(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--per-group", type=int, default=4)
    ap.add_argument("--port", type=int, default=8761)
    ap.add_argument("--timeout", type=int, default=600)
    args = ap.parse_args()

    exe = Path(args.exe).resolve()
    if not exe.exists():
        raise SystemExit(f"找不到可执行文件：{exe}")

    photos = pick_photos(args.per_group)
    if not photos:
        raise SystemExit("本机图库里没有可用照片")
    tmp = Path(tempfile.mkdtemp(prefix="photocurator_smoke_"))
    src = tmp / "src"
    home = tmp / "home"
    src.mkdir()
    home.mkdir()
    for p in photos:
        shutil.copy2(p, src / p.name)
    print(f"临时源目录 {src}（{len(photos)} 张），临时数据目录 {home}", flush=True)

    env = dict(os.environ)
    env["PHOTOCURATOR_HOME"] = str(home)
    env["PHOTOCURATOR_NO_WINDOW"] = "1"
    log_path = tmp / "app.log"
    proc = subprocess.Popen([str(exe)], env=env, stdout=log_path.open("w", encoding="utf-8"),
                            stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{args.port}"
    ok = True
    try:
        # 1) 等服务起来（端口可能自动顺延，从日志里读实际端口）
        deadline = time.time() + 90
        actual = None
        while time.time() < deadline:
            if proc.poll() is not None:
                raise SystemExit(f"安装包提前退出（exit={proc.returncode}），日志：\n"
                                 f"{log_path.read_text(encoding='utf-8', errors='replace')[-2000:]}")
            text = log_path.read_text(encoding="utf-8", errors="replace")
            for line in text.splitlines():
                if "http://127.0.0.1:" in line:
                    actual = line.split("http://127.0.0.1:")[1].split("/")[0].strip()
            if actual:
                base = f"http://127.0.0.1:{actual}"
                try:
                    get_json(f"{base}/api/config")
                    break
                except Exception:
                    pass
            time.sleep(0.5)
        else:
            raise SystemExit("安装包 90 秒内没有起服务")

        cfg = get_json(f"{base}/api/config")
        status = cfg.get("classifier_status", {})
        print(f"classifier_status = {json.dumps(status, ensure_ascii=False)}", flush=True)
        if status.get("clip_backend") != "clip-onnx" or not status.get("clip_available"):
            print("FAIL：打包版没有用上 CLIP ONNX（会退回纯启发式）", flush=True)
            ok = False
        else:
            print("OK：打包版 CLIP ONNX 后端可用", flush=True)

        # 2) 扫描 + 分类
        print("触发扫描…", flush=True)
        post_json(f"{base}/api/scan", {"source_dir": str(src)})
        deadline = time.time() + args.timeout
        last = ""
        while time.time() < deadline:
            prog = get_json(f"{base}/api/progress")
            line = f"{prog.get('stage')} {prog.get('done')}/{prog.get('total')}"
            if line != last:
                print(f"  {line}", flush=True)
                last = line
            if not prog.get("running"):
                break
            time.sleep(2)
        else:
            print("FAIL：扫描超时", flush=True)
            ok = False

        detail = get_json(f"{base}/api/progress").get("detail") or ""
        if "error" in detail[:40].lower():
            print(f"FAIL：管线报错 {detail[:300]}", flush=True)
            ok = False

        photos_api = get_json(f"{base}/api/photos?limit=200")
        items = photos_api.get("items", photos_api) if isinstance(photos_api, dict) else photos_api
        cats = Counter(str(it.get("category")) for it in items)
        print(f"分类结果：{dict(cats)}（共 {len(items)} 张）", flush=True)
        if not items:
            print("FAIL：没有照片入库", flush=True)
            ok = False

        print("\n==== 结论 ====", flush=True)
        print("PASS" if ok else "FAIL", flush=True)
        return 0 if ok else 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        print(f"（测试实例已关闭；临时目录 {tmp} 可手动删除）", flush=True)


if __name__ == "__main__":
    sys.exit(main())
