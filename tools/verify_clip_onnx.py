"""验证 CLIP ONNX 后端与 PyTorch 后端的一致性（导出后必跑）。

用法（在项目根目录）::

    .venv/Scripts/python.exe tools/verify_clip_onnx.py --limit 60

检查三件事：

1. **预处理对齐**：``_clip_preprocess``（PIL + numpy）与 open_clip 的
   torchvision 预处理逐像素差；不对齐会导致向量系统性偏差。
2. **向量对齐**：ONNX 图像向量与 PyTorch 的余弦相似度（fp32 / int8 各一份）。
3. **端到端一致**：两个后端的 top1 类别、``clip_cos``、``clip_person``，
   以及混合判定后的最终类别是否一致。

任一项明显不对就不要打包 —— 桌面版会静默地用这套结果做分类。
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from photocurator.scoring.classifier import (  # noqa: E402
    ClipClassifier,
    ClipOnnxClassifier,
    _clip_preprocess,
    fuse_results,
    heuristic_classify,
    person_crop,
)

DB = Path.home() / ".photocurator" / "photocurator.db"
IMG_SUFFIX = (".jpg", ".jpeg", ".png")


def load_rows(limit: int) -> list[dict]:
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True, timeout=10)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT p.id, p.path, p.source_root FROM photos p"
    ).fetchall()
    con.close()
    out = [dict(r) for r in rows if r["path"] and Path(r["path"]).exists()
           and Path(r["path"]).suffix.lower() in IMG_SUFFIX]
    out.sort(key=lambda r: r["id"])
    if limit and limit < len(out):
        step = len(out) / limit
        out = [out[int(i * step)] for i in range(limit)]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=60)
    args = ap.parse_args()

    rows = load_rows(args.limit)
    print(f"样本 {len(rows)} 张", flush=True)

    torch_backend = ClipClassifier()
    if not torch_backend.available:
        raise SystemExit(f"PyTorch CLIP 不可用：{torch_backend.error}")
    onnx_backends = {}
    for name in ("clip_vitb32_visual.onnx", "clip_vitb32_visual_int8.onnx"):
        b = ClipOnnxClassifier(model_name=name)
        if b.available:
            onnx_backends[name] = b
        else:
            print(f"跳过 {name}：{b.error}", flush=True)
    if not onnx_backends:
        raise SystemExit("ONNX 后端不可用，请先跑 tools/export_clip_onnx.py")
    print("ONNX 后端：" + ", ".join(f"{k} ({v.model_path.name})" for k, v in onnx_backends.items()),
          flush=True)

    prep_diff = 0.0
    cos_sim: dict[str, list[float]] = {k: [] for k in onnx_backends}
    top1_agree: dict[str, Counter] = {k: Counter() for k in onnx_backends}
    final_agree: dict[str, Counter] = {k: Counter() for k in onnx_backends}
    clip_cos_diff: dict[str, list[float]] = {k: [] for k in onnx_backends}
    clip_person_diff: dict[str, list[float]] = {k: [] for k in onnx_backends}

    t0 = time.time()
    for i, r in enumerate(rows, 1):
        img = ImageOps.exif_transpose(Image.open(r["path"])).convert("RGB")
        img.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        crop = person_crop(img)

        # 1) 预处理对齐
        import torch
        with torch.no_grad():
            ref = torch_backend._preprocess(img).numpy()
        prep_diff = max(prep_diff, float(np.abs(ref - _clip_preprocess(img)).max()))

        # 2) 向量对齐
        with torch.no_grad():
            t_feat = torch_backend._encode_image_torch(
                torch_backend._preprocess(img).unsqueeze(0))

        t_res = torch_backend.classify(img, crop)
        t_heur = heuristic_classify(img)
        t_final = fuse_results(t_heur, t_res).primary

        for name, b in onnx_backends.items():
            o_feat = b._encode(img)
            cos_sim[name].append(float(np.dot(t_feat, o_feat)))
            o_res = b.classify(img, crop)
            o_final = fuse_results(t_heur, o_res).primary
            top1_agree[name][t_res.primary == o_res.primary] += 1
            final_agree[name][t_final == o_final] += 1
            clip_cos_diff[name].append(abs(t_res.clip_cos - o_res.clip_cos))
            clip_person_diff[name].append(abs(t_res.clip_person - o_res.clip_person))

        if i % 20 == 0:
            print(f"  {i}/{len(rows)}  {time.time()-t0:.0f}s", flush=True)

    print(f"\n预处理逐像素最大差：{prep_diff:.6f}（应 < 1e-5）")
    for name in onnx_backends:
        n = len(rows)
        print(f"\n=== {name} ===")
        print(f"  图像向量余弦相似度：min={min(cos_sim[name]):.5f} "
              f"mean={np.mean(cos_sim[name]):.5f}")
        print(f"  CLIP top1 一致：{top1_agree[name][True]}/{n}")
        print(f"  混合判定最终类别一致：{final_agree[name][True]}/{n}")
        print(f"  clip_cos    平均绝对差：{np.mean(clip_cos_diff[name]):.4f} "
              f"最大：{max(clip_cos_diff[name]):.4f}")
        print(f"  clip_person 平均绝对差：{np.mean(clip_person_diff[name]):.4f} "
              f"最大：{max(clip_person_diff[name]):.4f}")


if __name__ == "__main__":
    main()
