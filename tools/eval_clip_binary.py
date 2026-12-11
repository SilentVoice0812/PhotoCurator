"""采集 CLIP 分阶段二分概率，用于离线标定混合判定阈值。

用法（在项目根目录）::

    .venv/Scripts/python.exe tools/eval_clip_binary.py --out eval_results/clip_v12.jsonl

为什么要单独采集
----------------
:class:`~photocurator.scoring.classifier.ClipClassifier` 除了 9 分类 softmax，
还额外跑两组**独立二分**（有人/无人、cos/普通人像）。这两组概率与 9 分类
互不干扰，是「cos 被判成人像」这类混淆最有效的补救信号——但阈值必须用
真实图库标定，不能凭感觉写。

本脚本把每张照片的 ``clip_person`` / ``clip_cos`` / 9 分类 top1 存成 JSONL，
之后改阈值只需重跑 :func:`tools.eval_weak_labels` 风格的离线对比，不必重跑模型。

注意：CLIP 推理串行执行并已限制 torch 线程数（见 ``_limit_torch_threads``），
**不要**并发跑多个实例——此前并发加载多个 CLIP 曾把用户机器拖到卡死。
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageOps  # noqa: E402

from photocurator.scoring.classifier import get_clip, person_crop  # noqa: E402

DB = Path.home() / ".photocurator" / "photocurator.db"
IMG_SUFFIX = (".jpg", ".jpeg", ".png")


def weak_label(source_root: str | None) -> str:
    r = (source_root or "").upper()
    if ("COMIC" in r or r.endswith("\\P2") or r.endswith("\\P5") or r.endswith("\\P6")
            or "P2-2" in r or "20261205" in r):
        return "cos"
    return "other"


def load_rows() -> list[dict]:
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True, timeout=10)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT p.id, p.path, p.source_root, a.category AS db_category "
        "FROM photos p LEFT JOIN assessments a ON a.photo_id=p.id"
    ).fetchall()
    con.close()
    out = [
        dict(r) for r in rows
        if r["path"] and Path(r["path"]).exists()
        and Path(r["path"]).suffix.lower() in IMG_SUFFIX
    ]
    out.sort(key=lambda r: r["id"])
    return out


def collect(out_path: str, limit: int = 0, backend: str = "torch",
            model_name: str | None = None) -> None:
    if backend == "onnx":
        from photocurator.scoring.classifier import ClipOnnxClassifier

        clip = ClipOnnxClassifier(model_name=model_name)
    else:
        clip = get_clip()
    if not clip.available:
        raise SystemExit(f"CLIP 不可用：{clip.error}")
    rows = load_rows()
    if limit:
        rows = rows[:limit]
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ok = 0
    with path.open("w", encoding="utf-8") as fh:
        for i, r in enumerate(rows, 1):
            try:
                img = ImageOps.exif_transpose(Image.open(r["path"])).convert("RGB")
                img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                crop = person_crop(img)
                res = clip.classify(img, crop)
            except Exception as exc:  # 单张损坏不应中断采集
                fh.write(json.dumps({"id": r["id"], "path": r["path"],
                                     "error": str(exc)[:160]}, ensure_ascii=False) + "\n")
                continue
            row = {
                "id": r["id"],
                "file": Path(r["path"]).name,
                "weak": weak_label(r["source_root"]),
                "db_category": r["db_category"],
                "has_crop": crop is not None,
                "clip_person": round(res.clip_person, 4),
                "clip_cos": round(res.clip_cos, 4),
                "clip_top": res.categories[0][0] if res.categories else "",
                "clip_conf": round(res.categories[0][1], 4) if res.categories else 0.0,
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            ok += 1
            if i % 100 == 0:
                print(f"  {i}/{len(rows)}  {time.time()-t0:.0f}s", flush=True)
    print(f"saved {path} ({ok} rows, {time.time()-t0:.0f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--backend", choices=("torch", "onnx"), default="torch",
                    help="onnx = 桌面安装包用的后端，用于验证打包版精度")
    ap.add_argument("--model", default=None,
                    help="ONNX 视觉编码器文件名（默认按 int8 → fp32 优先级）")
    args = ap.parse_args()
    collect(args.out, args.limit, args.backend, args.model)


if __name__ == "__main__":
    main()
