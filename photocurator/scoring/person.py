"""人体分割：判断「画面里有没有人」的硬证据。

为什么需要它
------------
分类器此前只有 YuNet **人脸**检测这一条人物证据，遇到下面三类照片会整条链路失灵：

1. **背身/侧背影**：漫展 cos 常见的背影展示（长裙 + 假发），根本看不到脸；
2. **蒙面/头盔**：假面、口罩、头盔道具把脸遮住；
3. **全身远景**：人脸在 640px 缩略图里只剩十几个像素，YuNet 检不出。

这三种情况下 ``face_count == 0``，分类器会认为「画面里没有人」，于是
风景/花草/建筑的加成全部生效——实测漫展目录里有 15 张背身 cos 被判成风景。

这里引入 OpenCV Zoo 的 **PP-HumanSeg**（Apache-2.0，6 MB ONNX）做人体分割：

- 只依赖 ``cv2.dnn``，**不需要 torch / onnxruntime**，打包版可直接用；
- 单张约 10 ms（192×192 输入），比 YOLOX-S（35 MB、约 120 ms）轻一个数量级；
- 输出的是**像素级人物掩码**，除了「有没有人」，还能把服装区域从背景里
  分离出来，用于提取服装配色/纹理——这是纯检测框做不到的。

模型来源：https://github.com/opencv/opencv_zoo/tree/main/models/human_segmentation_pphumanseg
"""

from __future__ import annotations

import logging
import sys
import threading
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

#: OpenCV Zoo PP-HumanSeg 人体分割模型（Apache-2.0，约 6 MB，随包分发）。
SEG_MODEL = "human_segmentation_pphumanseg_2023mar.onnx"

#: 模型固定输入尺寸（PP-HumanSeg 训练时即 192×192）。
SEG_SIZE = 192

#: 掩码边长：分割结果本身是 192×192，特征提取统一在这个尺度上做，
#: 避免把掩码插值回原图带来的额外开销。
MASK_SIZE = SEG_SIZE

_SEG_LOCAL = threading.local()


def _seg_path() -> Path | None:
    """开发目录与 PyInstaller 冻结目录都能找到模型。"""
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "photocurator" / "assets" / SEG_MODEL)
    candidates.append(Path(__file__).resolve().parents[1] / "assets" / SEG_MODEL)
    for p in candidates:
        if p.exists():
            return p
    return None


def _segmenter():
    """每线程一个网络（cv2.dnn 对象非线程安全），缺模型时返回 None。"""
    net = getattr(_SEG_LOCAL, "net", None)
    if net is not None:
        return net
    if getattr(_SEG_LOCAL, "failed", False):
        return None
    path = _seg_path()
    if path is None:
        _SEG_LOCAL.failed = True
        return None
    try:
        import cv2

        net = cv2.dnn.readNetFromONNX(str(path))
    except Exception as exc:  # pragma: no cover - 取决于运行环境
        log.warning("PP-HumanSeg 人体分割不可用：%s", exc)
        _SEG_LOCAL.failed = True
        return None
    _SEG_LOCAL.net = net
    return net


def available() -> bool:
    """模型是否就绪（供状态接口与测试使用）。"""
    return _segmenter() is not None


def person_mask(bgr: "np.ndarray") -> "np.ndarray | None":
    """返回 192×192 的 uint8 人物掩码（1=人物，0=背景）；不可用时返回 None。

    ``bgr`` 需为**已按 EXIF 转正**的 BGR 图，坐标系与分类器其它特征一致。
    """
    net = _segmenter()
    if net is None:
        return None
    try:
        import cv2

        blob = cv2.dnn.blobFromImage(
            bgr, 1.0 / 127.5, (SEG_SIZE, SEG_SIZE), (127.5, 127.5, 127.5), swapRB=True
        )
        net.setInput(blob)
        out = net.forward()[0]  # (2, 192, 192)：背景 / 人物 两路 logits
        return (out[1] > out[0]).astype(np.uint8)
    except Exception as exc:  # pragma: no cover - 取决于运行环境
        log.warning("人体分割推理失败：%s", exc)
        return None


def person_ratio(mask: "np.ndarray | None") -> float:
    """人物像素占整图比例。"""
    if mask is None or mask.size == 0:
        return 0.0
    return float(np.count_nonzero(mask) / mask.size)


def person_bbox(mask: "np.ndarray | None") -> tuple[float, float, float, float] | None:
    """人物区域的归一化外接框 ``(x, y, w, h)``；无人物时返回 None。

    用「最大连通块」而不是整张掩码的包围盒：多人合影时整张掩码的包围盒会
    横跨整个画面，而单个人的外接框才能反映「主体人物占多大」。
    """
    if mask is None:
        return None
    try:
        import cv2

        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if n <= 1:
            return None
        areas = stats[1:, cv2.CC_STAT_AREA]
        idx = int(np.argmax(areas)) + 1
        if areas[idx - 1] < 0.004 * mask.size:
            return None
        hh, ww = mask.shape[:2]
        return (
            float(stats[idx, cv2.CC_STAT_LEFT]) / ww,
            float(stats[idx, cv2.CC_STAT_TOP]) / hh,
            float(stats[idx, cv2.CC_STAT_WIDTH]) / ww,
            float(stats[idx, cv2.CC_STAT_HEIGHT]) / hh,
        )
    except Exception:
        return None
