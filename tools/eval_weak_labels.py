"""弱标签分类评测：缓存特征 → 离线反复调判据。

用法（在项目根目录）::

    # 1) 采集特征（慢，每张要跑 YuNet + 人体分割），结果存 JSONL
    .venv/Scripts/python.exe tools/eval_weak_labels.py collect --out eval_results/weak_v12.jsonl

    # 2) 用当前代码的判据在缓存上重算（快，只改判据时不必重跑模型）
    .venv/Scripts/python.exe tools/eval_weak_labels.py report eval_results/weak_v12.jsonl

    # 3) 对比两次判据
    .venv/Scripts/python.exe tools/eval_weak_labels.py compare a.jsonl b.jsonl

弱标签约定
----------
用户图库按活动分目录，目录名本身就是可靠的弱标签：

- ``COMIC-*`` / ``p2`` / ``p5`` / ``p6`` / ``P2-2`` / ``20261205`` → 漫展，主体应为 **cos**
- ``20261031`` / ``LIKE`` / ``test`` / ``test2`` / ``p1`` → 日常摄影，**不应**判成 cos

弱标签不等于标准答案：漫展里确实有普通观众和展位工作人员（判 portrait 不算错），
日常摄影里也可能有少量 cos。所以本工具只用于**同一批样本上的回归对比**
（判据改动前后的指标变化），不用于宣称绝对准确率。
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageOps  # noqa: E402

from photocurator.scoring.classifier import (  # noqa: E402
    CLASSIFIER_VERSION,
    VisualFeatures,
    extract_features,
    heuristic_classify,
)

DB = Path.home() / ".photocurator" / "photocurator.db"
IMG_SUFFIX = (".jpg", ".jpeg", ".png")

#: 记录进 JSONL 的特征字段（判据要用到的全部）
FEATURE_FIELDS = tuple(VisualFeatures.__slots__)


def weak_label(source_root: str | None) -> str:
    r = (source_root or "").upper()
    if ("COMIC" in r or r.endswith("\\P2") or r.endswith("\\P5") or r.endswith("\\P6")
            or "P2-2" in r or "20261205" in r):
        return "cos"
    return "other"


def load_rows(limit: int = 0, seed: int = 11) -> list[dict]:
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
    if limit and limit < len(out):
        random.Random(seed).shuffle(out)
        out = out[:limit]
        out.sort(key=lambda r: r["id"])
    return out


def collect(out_path: str, limit: int = 0) -> None:
    rows = load_rows(limit)
    print(f"classifier={CLASSIFIER_VERSION} samples={len(rows)}", flush=True)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ok = 0
    with path.open("w", encoding="utf-8") as fh:
        for i, r in enumerate(rows, 1):
            try:
                img = ImageOps.exif_transpose(Image.open(r["path"])).convert("RGB")
                feats = extract_features(img)
            except Exception as exc:  # 单张损坏不应中断评测
                fh.write(json.dumps({"id": r["id"], "path": r["path"],
                                     "error": str(exc)[:160]}, ensure_ascii=False) + "\n")
                continue
            row = {
                "id": r["id"],
                "path": r["path"],
                "file": Path(r["path"]).name,
                "weak": weak_label(r["source_root"]),
                "db_category": r["db_category"],
            }
            for name in FEATURE_FIELDS:
                value = getattr(feats, name, None)
                if isinstance(value, bool):
                    row[name] = value
                elif isinstance(value, (int, float)):
                    row[name] = round(float(value), 4)
                else:
                    row[name] = value
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            ok += 1
            if i % 100 == 0:
                print(f"  {i}/{len(rows)}  {time.time()-t0:.0f}s", flush=True)
    print(f"saved {path} ({ok} rows, {time.time()-t0:.0f}s)", flush=True)


def load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def to_features(row: dict) -> VisualFeatures:
    kwargs = {}
    for name in FEATURE_FIELDS:
        if name not in row:
            continue
        value = row[name]
        if name == "mean_rgb" and isinstance(value, list):
            value = tuple(value)
        kwargs[name] = value
    return VisualFeatures(**kwargs)


def evaluate(rows: list[dict]) -> tuple[dict[int, str], dict]:
    preds: dict[int, str] = {}
    for r in rows:
        if r.get("error"):
            continue
        try:
            res = heuristic_classify(features=to_features(r))
            preds[r["id"]] = res.primary
        except Exception as exc:
            preds[r["id"]] = f"ERROR:{type(exc).__name__}"
    return preds, summarize(rows, preds)


def summarize(rows: list[dict], preds: dict[int, str]) -> dict:
    stats: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        if r.get("error"):
            continue
        stats[r["weak"]][preds.get(r["id"], "MISSING")] += 1

    cos_n = sum(stats["cos"].values())
    other_n = sum(stats["other"].values())
    cos_hit = stats["cos"]["cos"]
    cos_person = stats["cos"]["cos"] + stats["cos"]["portrait"]
    return {
        "cos_n": cos_n,
        "other_n": other_n,
        "cos_recall": cos_hit / cos_n if cos_n else 0.0,
        "cos_person_recall": cos_person / cos_n if cos_n else 0.0,
        "cos_as_scene": (cos_n - cos_person) / cos_n if cos_n else 0.0,
        "other_fp_cos": stats["other"]["cos"] / other_n if other_n else 0.0,
        "distribution": {k: dict(v) for k, v in stats.items()},
    }


def print_report(title: str, rows: list[dict], preds: dict[int, str], m: dict) -> None:
    print(f"\n===== {title} =====")
    for wl in ("cos", "other"):
        dist = m["distribution"].get(wl, {})
        n = sum(dist.values())
        if not n:
            continue
        print(f"[弱标签 {wl}] 共 {n} 张")
        for cat, cnt in Counter(dist).most_common():
            print(f"    {cat:14s} {cnt:5d}  {100*cnt/n:5.1f}%")
    print("指标：")
    print(f"  漫展 cos 召回（判 cos）        : {100*m['cos_recall']:.1f}%")
    print(f"  漫展 识别为人物（cos+人像）    : {100*m['cos_person_recall']:.1f}%")
    print(f"  漫展 误判为场景（风景/夜景等）  : {100*m['cos_as_scene']:.1f}%")
    print(f"  日常摄影 误判为 cos            : {100*m['other_fp_cos']:.1f}%")


def report(paths: list[str], save: str = "") -> None:
    for path in paths:
        rows = load(path)
        preds, m = evaluate(rows)
        print_report(f"{path}（当前判据）", rows, preds, m)
        if save:
            out = Path(save)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(preds, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"预测已写入 {out}")


def compare(features_path: str, base_preds: str, new_preds: str) -> None:
    """对比两份预测（同一批特征、不同判据）。"""
    rows = [r for r in load(features_path) if not r.get("error")]
    pa = {int(k): v for k, v in json.loads(Path(base_preds).read_text(encoding="utf-8")).items()}
    pb = {int(k): v for k, v in json.loads(Path(new_preds).read_text(encoding="utf-8")).items()}
    by_id = {r["id"]: r for r in rows}

    ma = summarize(rows, pa)
    mb = summarize(rows, pb)
    print_report(f"基线 {base_preds}", rows, pa, ma)
    print_report(f"新判据 {new_preds}", rows, pb, mb)

    common = [i for i in by_id if i in pa and i in pb]
    changed = [(i, pa[i], pb[i]) for i in common if pa[i] != pb[i]]
    gain = [c for c in changed if c[2] == "cos" and by_id[c[0]]["weak"] == "cos"]
    loss = [c for c in changed if c[1] == "cos" and c[2] != "cos" and by_id[c[0]]["weak"] == "cos"]
    scene_fixed = [c for c in changed
                   if c[1] not in ("cos", "portrait") and c[2] in ("cos", "portrait")
                   and by_id[c[0]]["weak"] == "cos"]
    fp_new = [c for c in changed if c[2] == "cos" and by_id[c[0]]["weak"] == "other"]
    print(f"\n改动 {len(changed)} 张：漫展新增判 cos {len(gain)}，漫展丢失 cos {len(loss)}，"
          f"场景误判救回 {len(scene_fixed)}，日常新增误判 cos {len(fp_new)}")
    for label, items in (("新增判 cos", gain), ("丢失 cos", loss),
                         ("场景误判救回", scene_fixed), ("日常新增误判", fp_new)):
        print(f"  {label}（最多 25 条）:")
        for i, old, new in items[:25]:
            print(f"    {by_id[i]['file']:<18} {old:>12} -> {new:<12} weak={by_id[i]['weak']}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("collect")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.set_defaults(func=lambda a: collect(a.out, a.limit))
    p = sub.add_parser("report")
    p.add_argument("paths", nargs="+")
    p.add_argument("--save", default="", help="把预测写成 id->类别 的 JSON")
    p.set_defaults(func=lambda a: report(a.paths, a.save))
    p = sub.add_parser("compare")
    p.add_argument("features")
    p.add_argument("base_preds")
    p.add_argument("new_preds")
    p.set_defaults(func=lambda a: compare(a.features, a.base_preds, a.new_preds))
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
