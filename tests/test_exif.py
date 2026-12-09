"""EXIF 解析回归测试：Pillow 会把光圈/快门/焦距解析为 IFDRational。"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from PIL.TiffImagePlugin import IFDRational

from photocurator.pipeline.scanner import _decode_shutter_count, extract_exif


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
    # 相机字段只显示型号，不再拼接厂商（未知品牌时即 Model 原值）
    assert info.get("camera") == "CAM-1"
    assert info.get("taken_at") == "2026:11:26 12:34:56"
    assert info.get("iso") == 200
    assert info.get("aperture") == 5.6
    assert info.get("shutter") == "1/125"
    assert info.get("focal_length") == 50.0


def test_exif_reads_detailed_fields(tmp_path: Path) -> None:
    """详细信息面板所需的镜头/等效焦距/曝光补偿等字段必须能被提取。"""
    path = tmp_path / "detail.jpg"
    img = Image.new("RGB", (64, 64), (120, 130, 140))
    exif = Image.Exif()
    exif[0x8822] = 1                              # ExposureProgram -> 手动 M
    exif[0x9207] = 5                              # MeteringMode -> 评价测光
    exif[0xA403] = 0                              # WhiteBalance -> 自动
    exif[0xA001] = 1                              # ColorSpace -> sRGB
    exif[0x9204] = IFDRational(3, 10)             # ExposureBias -> +0.3 EV
    exif[0xA405] = 84                             # FocalLengthIn35mmFilm
    exif[0xA434] = b"TEST LENS\x00\x00"            # LensModel（尾部 \x00 必须清理）
    exif[0xA431] = b"SN12345\x00"                  # BodySerialNumber
    img.save(path, "JPEG", exif=exif)

    info = extract_exif(path)
    assert info["focal_length_35mm"] == 84
    assert info["lens"] == "TEST LENS"
    assert info["exposure_bias"] == 0.3
    assert info["exposure_program"] == "手动 M"
    assert info["metering_mode"] == "评价测光"
    assert info["white_balance"] == "自动"
    assert info["color_space"] == "sRGB"
    assert info["body_serial"] == "SN12345"


def test_shutter_count_plaintext_fallback() -> None:
    """部分机型在 MakerNote 尾部写明文 ShutterCount，应被解析。"""
    assert _decode_shutter_count(b"abcShutterCount=12345xyz") == 12345
    assert _decode_shutter_count(b"no data here") is None


def test_shutter_count_ignores_lens_spec() -> None:
    """Z50_2 的 0x0084 是 RATIONAL 镜头规格，绝不能被当成快门次数。"""
    # 构造一个 Nikon MakerNote，0x0084 为 RATIONAL(5) cnt=4（镜头规格）
    import struct

    entries = struct.pack("<HHI", 0x0084, 5, 4) + struct.pack("<I", 8)
    payload = struct.pack("<16s", b"0\x02\x00\x00\x0a\x00\x00\x00" * 2)
    makernote = b"Nikon\x00\x02\x10\x00\x00II*\x00" + struct.pack("<I", 8)
    makernote += struct.pack("<H", 1) + entries + payload
    assert _decode_shutter_count(makernote) is None
