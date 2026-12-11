"""离线标定 v12「CLIP 独立二分扶回 cos」的阈值。

用法（在项目根目录）::

    # 前提：两个缓存文件已采集好（各跑一次，很慢）
    #   .venv/Scripts/python.exe tools/eval_weak_labels.py collect --out eval_results/weak_v12.jsonl
    #   .venv/Scripts/python.exe tools/eval_clip_binary.py --out eval_results/clip_v12.jsonl
    .venv/Scripts/python.exe tools/calibrate_cos_threshold.py \
        --features eval_results/weak_v12.jsonl --clip eval_results/clip_v12.jsonl

    # 只看某个阈值 / 打印被扶回的文件名
    .venv/Scripts/python.exe tools/calibrate_cos_threshold.py ... --threshold 0.80 --show-rescued

为什么需要它
------------
``CLIP_COS_BINARY_THRESHOLD`` 过去是「跑一次评测、抄一个数」定下来的，注释里的
召回/误判数字和代码容易脱节。本脚本直接调用
:func:`~photocurator.scoring.classifier.fuse_results`——也就是线上真正用的那段
混合判定——在缓存特征 + 缓存 CLIP 概率上重放，因此：

- 改判据（门控、顺序）后重跑本脚本即可看到真实影响，不必重跑模型；
- 扫阈值得到的是**端到端**指标（含前置的花草门控、人脸硬门控等），不是孤立规则。

局限：缓存里只有 CLIP 的 top1（``clip_top`` / ``clip_conf``），没有 top2，
所以「CLIP 不确定落 general」这类次选项与线上略有差异；cos 扶回规则本身不依赖 top2。
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from photocurator.scoring.classifier import (  # noqa: E402
    CLIP_COS_BINARY_THRESHOLD,
    ClassificationResult,
    VisualFeatures,
    fuse_results,
    heuristic_classify,
)

FEATURE_FIELDS = tuple(VisualFeatures.__slots__)
SCENE_CATS = {"landscape", "architecture", "night", "street", "macro", "flower",
              "vehicle", "general"}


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


def to_clip_result(row: dict) -> ClassificationResult:
    """用缓存的 CLIP 输出重建 ClassificationResult（只保留 top1）。"""
    return ClassificationResult(
        categories=[(row["clip_top"], float(row["clip_conf"]))],
        backend="clip",
        clip_person=float(row.get("clip_person", 0.0)),
        clip_cos=float(row.get("clip_cos", 0.0)),
    )


def build_cases(features_path: str, clip_path: str) -> list[dict]:
    clip_rows = {r["id"]: r for r in load(clip_path) if "error" not in r}
    cases = []
    for row in load(features_path):
        if row.get("error") or row["id"] not in clip_rows:
            continue
        heur = heuristic_classify(features=to_features(row))
        cases.append({
            "id": row["id"],
            "file": row.get("file", ""),
            "weak": row["weak"],
            "heur": heur,
            "clip": to_clip_result(clip_rows[row["id"]]),
        })
    return cases


def evaluate(cases: list[dict], threshold: float) -> tuple[dict, list[dict]]:
    stats: dict[str, Counter] = defaultdict(Counter)
    rescued: list[dict] = []
    for c in cases:
        heur_cat = c["heur"].primary
        final = fuse_results(c["heur"], c["clip"], cos_threshold=threshold).primary
        stats[c["weak"]][final] += 1
        if final == "cos" and heur_cat != "cos":
            rescued.append({**c, "final": final})
    cos_n = sum(stats["cos"].values())
    other_n = sum(stats["other"].values())
    cos_hit = stats["cos"]["cos"]
    cos_person = cos_hit + stats["cos"]["portrait"]
    metrics = {
        "cos_n": cos_n,
        "other_n": other_n,
        "cos_recall": cos_hit / cos_n if cos_n else 0.0,
        "cos_person_recall": cos_person / cos_n if cos_n else 0.0,
        "cos_as_scene": sum(v for k, v in stats["cos"].items() if k in SCENE_CATS) / cos_n
        if cos_n else 0.0,
        "other_fp_cos": stats["other"]["cos"] / other_n if other_n else 0.0,
        "rescued_cos": sum(1 for r in rescued if r["weak"] == "cos"),
        "rescued_other": sum(1 for r in rescued if r["weak"] == "other"),
    }
    return metrics, rescued


def auc(pos: list[float], neg: list[float]) -> float:
    """秩法 AUC（并列取平均秩），用于衡量 clip_cos 单独区分 cos/日常的能力。"""
    if not pos or not neg:
        return 0.0
    vals = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg], key=lambda x: x[0])
    n = len(vals)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[j + 1][0] == vals[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    s = sum(ranks[k] for k in range(n) if vals[k][1] == 1)
    np_, nn = len(pos), len(neg)
    return (s - np_ * (np_ + 1) / 2) / (np_ * nn)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="eval_results/weak_v12.jsonl")
    ap.add_argument("--clip", default="eval_results/clip_v12.jsonl")
    ap.add_argument("--threshold", type=float, default=0.0,
                    help="只看这一个阈值（默认扫描 0.50~0.95）")
    ap.add_argument("--show-rescued", action="store_true",
                    help="打印被扶回 cos 的文件名")
    args = ap.parse_args()

    cases = build_cases(args.features, args.clip)
    cos_n = sum(1 for c in cases if c["weak"] == "cos")
    print(f"样本 {len(cases)} 张（弱标签 cos={cos_n} / other={len(cases)-cos_n}）")
    print(f"当前代码阈值 CLIP_COS_BINARY_THRESHOLD={CLIP_COS_BINARY_THRESHOLD}")
    print(f"clip_cos 单特征 AUC={auc([c['clip'].clip_cos for c in cases if c['weak']=='cos'], [c['clip'].clip_cos for c in cases if c['weak']=='other']):.4f}"
          f"  clip_person AUC={auc([c['clip'].clip_person for c in cases if c['weak']=='cos'], [c['clip'].clip_person for c in cases if c['weak']=='other']):.4f}\n")

    thresholds = [args.threshold] if args.threshold else \
        [round(0.50 + 0.05 * i, 2) for i in range(10)]
    print(f"{'阈值':>6} {'cos召回':>8} {'cos+人像':>9} {'误判场景':>9} "
          f"{'日常误判cos':>11} {'扶回cos':>7} {'误扶日常':>8}")
    for t in thresholds:
        m, rescued = evaluate(cases, t)
        print(f"{t:6.2f} {100*m['cos_recall']:7.1f}% {100*m['cos_person_recall']:8.1f}% "
              f"{100*m['cos_as_scene']:8.1f}% {100*m['other_fp_cos']:10.1f}% "
              f"{m['rescued_cos']:7d} {m['rescued_other']:8d}")
        if args.show_rescued:
            for r in rescued:
                tag = "cos " if r["weak"] == "cos" else "日常"
                print(f"        [{tag}] id={r['id']:5d} {r['file']}  "
                      f"clip_cos={r['clip'].clip_cos:.3f} 启发式={r['heur'].primary}")
    print("\n注：弱标签≠标准答案（漫展里有普通观众/工作人员），指标只用于同一批样本的回归对比。")


if __name__ == "__main__":
    main()
