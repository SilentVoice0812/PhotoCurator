"""把 PyTorch CLIP 导出成桌面版可用的 ONNX 视觉编码器 + 预计算文本库。

用法（在项目根目录，需要 torch / open_clip / onnx / onnxruntime）::

    .venv/Scripts/python.exe tools/export_clip_onnx.py --out-dir photocurator/assets

产出
----
``clip_vitb32_visual.onnx``      fp32 视觉编码器（约 350 MB，精度基准）
``clip_vitb32_visual_int8.onnx`` 动态量化版（约 90 MB，随包分发用）
``clip_text_bank.npz``           预计算的提示向量（几 KB）

为什么要这么做
--------------
桌面安装包**不含 torch**（带上就 2GB+），所以打包版只能用纯启发式分类：
真实图库实测 cos 召回 86.4%、日常误判 cos 15.9%；而源码环境有 CLIP 时是
92.6% / 11.0%。差距全在 CLIP 上。

CLIP 的文本侧提示是**固定**的，只有图像侧需要跑模型。所以：

1. 文本向量在导出时一次性算好（prompt ensembling 与线上一致），存成几 KB 的 npz；
2. 运行时只需要视觉编码器，用 onnxruntime 跑（CPU 即可），不需要 torch、不需要联网、
   不需要分词器。

改提示模板（``photocurator/scoring/templates.py``）后必须重跑本脚本：
npz 里存了提示内容的 sha1，运行时对不上会**自动禁用** ONNX 后端并回退启发式，
避免拿旧文本库算出一套似是而非的分类结果。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from photocurator.scoring.classifier import (  # noqa: E402
    clip_prompt_groups,
    clip_prompt_hash,
)

MODEL_NAME = "ViT-B-32"


def encode_prompts(model, tokenize, groups) -> np.ndarray:
    """组内每条提示 L2 归一化 → 平均 → 再 L2 归一化（与线上实现一致）。"""
    import torch

    flat: list[str] = []
    spans: list[tuple[int, int]] = []
    for group in groups:
        start = len(flat)
        flat.extend(group)
        spans.append((start, len(flat)))
    with torch.no_grad():
        feats = model.encode_text(tokenize(flat))
        feats = feats / feats.norm(dim=-1, keepdim=True)
    out = []
    for start, end in spans:
        vec = feats[start:end].mean(dim=0)
        out.append((vec / vec.norm()).cpu().numpy())
    return np.stack(out, axis=0).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="photocurator/assets")
    ap.add_argument("--skip-int8", action="store_true", help="只导出 fp32，不做动态量化")
    args = ap.parse_args()

    import open_clip
    import torch
    from open_clip import tokenize

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*QuickGELU.*")
        model, _, preprocess = open_clip.create_model_and_transforms(
            MODEL_NAME, pretrained="openai", quick_gelu=True,
        )
    model.eval()
    print(f"loaded {MODEL_NAME} in {time.time()-t0:.1f}s", flush=True)
    print(f"preprocess: {preprocess}", flush=True)

    # ---- 1) 文本库 ----
    keys, scene, person, cos = clip_prompt_groups()
    bank = {
        "class_features": encode_prompts(model, tokenize, scene),
        "person_features": encode_prompts(model, tokenize, person),
        "cos_features": encode_prompts(model, tokenize, cos),
        "class_keys": np.asarray(keys),
        "prompt_hash": np.asarray(clip_prompt_hash()),
        "model_name": np.asarray(MODEL_NAME),
    }
    npz_path = out_dir / "clip_text_bank.npz"
    np.savez(npz_path, **bank)
    print(f"saved {npz_path} ({npz_path.stat().st_size/1024:.1f} KB, "
          f"class_features={bank['class_features'].shape})", flush=True)

    # ---- 2) 视觉编码器 ----
    class Visual(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return self.m.encode_image(x)

    visual = Visual(model).eval()
    dummy = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
    fp32_path = out_dir / "clip_vitb32_visual.onnx"
    with torch.no_grad():
        torch.onnx.export(
            visual, dummy, str(fp32_path),
            input_names=["pixel_values"], output_names=["image_features"],
            dynamic_axes={"pixel_values": {0: "batch"}, "image_features": {0: "batch"}},
            opset_version=17, dynamo=False,
        )
    print(f"saved {fp32_path} ({fp32_path.stat().st_size/1048576:.1f} MB)", flush=True)

    # ---- 3) 动态量化（int8）----
    if not args.skip_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8_path = out_dir / "clip_vitb32_visual_int8.onnx"
        quantize_dynamic(
            model_input=str(fp32_path), model_output=str(int8_path),
            weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul", "Gemm"],
        )
        print(f"saved {int8_path} ({int8_path.stat().st_size/1048576:.1f} MB)", flush=True)

    print(f"done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
