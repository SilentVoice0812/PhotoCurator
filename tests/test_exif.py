"""EXIF 解析回归测试：Pillow 会把光圈/快门/焦距解析为 IFDRational。"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from PIL.TiffImagePlugin import IFDRational

from photocurator.pipeline.scanner import extract_exif


def test_exif_reads_rational_values(tmp_path: Path) -> None:
    """IFDRational 类型的 FNumber/ExposureTime/FocalLength 必须被正确读出。"""
    path = tmp_path / "exif.jpg"
    img = Image.new("RGB", (64, 64), (120, 130, 140))

    exif = Image.Exif()
    exif[0x010F] = "TEST"                       # Make
    exif[0x0110] = "CAM-1"                      # Model
    exif[0x9003] = "2026:11:26 12:34:56"        # DateTimeOriginal
    exif[0x8827] = 200                          # ISO
    exif[0x829D] = IFDRational(56, 10)          # FNumber -> 5.6
    exif[0x829A] = IFDRational(1, 125)          # ExposureTime -> 1/125
    exif[0x920A] = IFDRational(500, 10)         # FocalLength -> 50.0
    img.save(path, "JPEG", exif=exif)

    info = extract_exif(path)
    assert info.get("camera") == "TEST CAM-1"
    assert info.get("taken_at") == "2026:11:26 12:34:56"
    assert info.get("iso") == 200
    assert info.get("aperture") == 5.6
    assert info.get("shutter") == "1/125"
    assert info.get("focal_length") == 50.0
