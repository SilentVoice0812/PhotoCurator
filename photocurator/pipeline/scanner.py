"""L0 文件层：递归扫描、格式解码、EXIF 提取、哈希、pHash、缩略图生成。

关键点：
- **二次扫描零重复计算**：以 ``(path, size, mtime)`` 判定文件是否变化；未变化则直接
  复用数据库里已有的 sha256 / phash / 缩略图，不重新读文件内容。
- **宽容解码**：RAW / HEIC 依赖可选包，缺失时降级（记录 decode_error），不中断扫描。
- **所有外部输入都当作不可信**：路径越界、大小异常、损坏文件都要被安全吞掉。
"""

from __future__ import annotations

import hashlib
import io
import os
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image, ImageOps

# 允许的图片扩展名
IMAGE_EXTENSIONS: frozenset[str] = frozenset({
    ".jpg", ".jpeg", ".jpe", ".png", ".webp", ".tif", ".tiff", ".bmp",
    ".heic", ".heif", ".avif", ".jfif",
})
# RAW 扩展名（需要 rawpy）。覆盖主流相机厂商：
# 尼康 NEF/NRW、佳能 CR3/CR2/CRW、索尼 ARW/SR2/SRF、富士 RAF、
# 松下 RW2/RAW、徕卡 RWL/DNG、奥林巴斯 ORF、宾得 PEF/PTX、
# 适马 X3F、三星 SRW、哈苏 3FR、飞思 IIQ、柯达 DCR/KDC、美能达 MRW 等。
RAW_EXTENSIONS: frozenset[str] = frozenset({
    ".cr2", ".cr3", ".crw", ".nef", ".nrw", ".arw", ".srf", ".sr2", ".orf",
    ".raf", ".rw2", ".rwl", ".pef", ".ptx", ".dng", ".raw", ".3fr", ".iiq",
    ".srw", ".x3f", ".dcr", ".kdc", ".mrw", ".erf", ".mef", ".mos", ".rwz",
})

#: 已冲洗的照片格式：同目录同主文件名存在这些格式时，RAW 底片不再单独展示
PHOTO_EXTENSIONS: frozenset[str] = frozenset({
    ".jpg", ".jpeg", ".jpe", ".png", ".webp", ".tif", ".tiff", ".bmp",
    ".heic", ".heif", ".avif", ".jfif",
})


def expand_formats(formats: str | None) -> list[str]:
    """把逗号分隔的格式串展开为去点的扩展名列表。

    ``raw`` 是聚合值，展开为所有 RAW 扩展名（对应前端「全部 RAW」选项）；
    其余值原样保留（如 ``nef`` / ``jpg``）。大小写不敏感。
    """
    if not formats:
        return []
    out: list[str] = []
    for raw in formats.split(","):
        f = raw.strip().lower().lstrip(".")
        if not f:
            continue
        if f == "raw":
            out.extend(ext.lstrip(".") for ext in sorted(RAW_EXTENSIONS))
        else:
            out.append(f)
    # 去重但保持顺序
    return list(dict.fromkeys(out))


def raw_has_sidecar_photo(path: Path, photo_keys: set[tuple[Path, str]]) -> bool:
    """同目录是否存在与 RAW 主文件名相同的照片（扩展名不同）。

    ``photo_keys`` 由 :func:`scan` 预先一次性构建，避免 O(n²) 逐文件比较。
    """
    return (path.parent, path.stem.casefold()) in photo_keys

#: 元数据解析版本：EXIF 提取逻辑变更时递增，旧缓存自动失效
META_VERSION = 3  # v3: 无 scipy 的 pHash + 缩略图优先生成

#: 缩略图长边像素
THUMB_EDGE = 640
#: 送入模型的中间图长边（比缩略图大，供模型层使用）
PREVIEW_EDGE = 1600
#: 全屏预览 JPEG 质量：保持原始分辨率（不缩放），放大看细节才清晰
PREVIEW_JPEG_QUALITY = 92
#: 全屏预览缓存文件名后缀：v2 = 原始分辨率 + 高质量，与旧 1600 长边缓存隔离
PREVIEW_CACHE_SUFFIX = "_hq"

# 可选依赖探测
try:  # pragma: no cover - 取决于运行环境
    import rawpy  # type: ignore

    _HAS_RAWPY = True
except Exception:  # pragma: no cover
    rawpy = None  # type: ignore
    _HAS_RAWPY = False

try:  # pragma: no cover
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
    _HAS_HEIF = True
except Exception:  # pragma: no cover
    pillow_heif = None  # type: ignore
    _HAS_HEIF = False


@dataclass(slots=True)
class ScanStats:
    """扫描统计，供进度条与验收断言使用。"""

    total: int = 0
    processed: int = 0
    reused: int = 0          # 命中缓存，未重算
    failed: int = 0
    skipped: int = 0
    started_at: float = field(default_factory=time.time)

    @property
    def elapsed(self) -> float:
        return max(1e-6, time.time() - self.started_at)

    def as_dict(self) -> dict[str, float | int]:
        return {
            "total": self.total,
            "processed": self.processed,
            "reused": self.reused,
            "failed": self.failed,
            "skipped": self.skipped,
            "elapsed": round(self.elapsed, 2),
            "rate": round(self.processed / self.elapsed, 2),
        }


@dataclass(slots=True)
class ScanResult:
    """单张照片的扫描结果。"""

    path: Path
    rel_path: str
    source_root: Path
    size_bytes: int
    mtime: float
    sha256: str
    phash: str | None = None
    width: int | None = None
    height: int | None = None
    format: str | None = None
    taken_at: str | None = None
    camera: str | None = None
    iso: int | None = None
    aperture: float | None = None
    shutter: str | None = None
    focal_length: float | None = None
    orientation: int = 1
    thumb_path: str | None = None
    decode_error: str | None = None
    meta_version: int = META_VERSION

    def to_row(self) -> dict[str, object]:
        return {
            "path": str(self.path),
            "rel_path": self.rel_path,
            "source_root": str(self.source_root),
            "size_bytes": self.size_bytes,
            "mtime": self.mtime,
            "sha256": self.sha256,
            "phash": self.phash,
            "width": self.width,
            "height": self.height,
            "format": self.format,
            "taken_at": self.taken_at,
            "camera": self.camera,
            "iso": self.iso,
            "aperture": self.aperture,
            "shutter": self.shutter,
            "focal_length": self.focal_length,
            "orientation": self.orientation,
            "thumb_path": self.thumb_path,
            "decode_error": self.decode_error,
            "meta_version": self.meta_version,
            "scanned_at": time.time(),
        }


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def is_image_file(path: Path) -> bool:
    """是否为受支持的图片文件。"""
    return path.suffix.lower() in IMAGE_EXTENSIONS or path.suffix.lower() in RAW_EXTENSIONS


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """分块计算文件 SHA256（大文件不爆内存）。"""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block = f.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def open_image(path: Path) -> Image.Image:
    """打开图片为 RGB，兼容 RAW / HEIC / EXIF 旋转。

    失败时抛 ``OSError``，由调用方记录 decode_error。
    """
    ext = path.suffix.lower()
    if ext in RAW_EXTENSIONS:
        if not _HAS_RAWPY:
            raise OSError(f"缺少 rawpy，无法解码 RAW：{path.name}")
        with rawpy.imread(str(path)) as raw:
            rgb = raw.postprocess(
                use_camera_wb=True,
                half_size=False,
                no_auto_bright=False,
                output_bps=8,
            )
            img = Image.fromarray(rgb)
    else:
        img = Image.open(path)
        img.load()
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        elif img.mode == "L":
            img = img.convert("RGB")
    # 依据 EXIF Orientation 旋转，保证评分与缩略图方向一致
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:  # pragma: no cover - 少数畸形 EXIF
        pass
    return img


def _decode_shutter_count(makernote: object) -> int | None:
    """从 Nikon MakerNote 中解析机身快门次数。

    Nikon Z 系列等机型把快门计数写在 MakerNote IFD0 的 tag ``0x0084``，
    类型是 SHORT/LONG 单值；另一些机型（如本项目的 Z50_2）该 tag 是镜头规格，
    此时返回 ``None``，界面显示「未记录」，绝不把镜头数据当成快门次数。
    同时兼容部分机型在 MakerNote 尾部写入明文 ``ShutterCount`` 的情况。
    """
    if not isinstance(makernote, (bytes, bytearray)):
        return None
    raw = bytes(makernote)
    # 明文标记：ShutterCount=12345 或 "ShutterCount" 后跟数字
    import re
    m = re.search(rb"ShutterCount\D{0,8}(\d{2,9})", raw)
    if m:
        try:
            return int(m.group(1))
        except ValueError:
            pass
    # Nikon Type 2/3：'Nikon\0' + version(4) + TIFF header
    if not raw.startswith(b"Nikon\x00") or len(raw) < 18:
        return None
    try:
        import struct

        endian = "<" if raw[10:14] == b"II*\x00" else ">"
        ifd_off = struct.unpack(endian + "I", raw[14:18])[0]
        base = 10
        pos = base + ifd_off
        if pos + 2 > len(raw):
            return None
        count = struct.unpack(endian + "H", raw[pos:pos + 2])[0]
        type_size = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8}
        for i in range(min(count, 500)):
            e = pos + 2 + i * 12
            if e + 12 > len(raw):
                break
            tag, typ, n = struct.unpack(endian + "HHI", raw[e:e + 8])
            if tag != 0x0084 or n != 1 or typ not in (3, 4):
                continue  # 只认单值 SHORT/LONG；RATIONAL 多值是镜头规格
            vo = e + 8
            size = type_size.get(typ, 4) * n
            vraw = raw[vo:vo + size] if size <= 4 else raw[
                base + struct.unpack(endian + "I", raw[vo:vo + 4])[0]:
            ][:size]
            if typ == 3:
                return int(struct.unpack(endian + "H", vraw[:2])[0])
            return int(struct.unpack(endian + "I", vraw[:4])[0])
    except Exception:
        pass
    return None


#: EXIF Make 的常见写法 → 展示用品牌名。只显示型号，不显示冗长的厂商全称。
_CAMERA_BRANDS: tuple[tuple[str, str], ...] = (
    ("NIKON CORPORATION", "Nikon"),
    ("OLYMPUS IMAGING CORP.", "Olympus"),
    ("FUJIFILM", "Fujifilm"),
    ("Canon", "Canon"),
    ("NIKON", "Nikon"),
    ("SONY", "Sony"),
    ("OLYMPUS", "Olympus"),
    ("Panasonic", "Panasonic"),
    ("LEICA", "Leica"),
    ("Apple", "Apple"),
    ("DJI", "DJI"),
)


def clean_camera_model(value: object, make: object = None) -> str | None:
    """把相机字段收敛为简洁型号，如 ``Nikon Z50_2``。

    EXIF 常把 Make 写成 ``NIKON CORPORATION``、Model 写成 ``NIKON Z50_2``，
    直接拼接会出现「NIKON CORPORATION NIKON Z50_2」这种冗余展示。这里只保留
    一次品牌名（转为常见大小写），后面跟型号后缀；无法识别品牌时原样返回。
    """
    text = " ".join(str(value or "").split())
    if not text:
        # 没有 Model 时才退回 Make，同样去掉冗长全称
        text = " ".join(str(make or "").split())
        if not text:
            return None
    lower = text.casefold()
    for prefix, brand in sorted(_CAMERA_BRANDS, key=lambda kv: len(kv[0]), reverse=True):
        if not lower.startswith(prefix.casefold()):
            continue
        rest = text[len(prefix):].strip()
        # ``NIKON CORPORATION NIKON Z50_2``：去掉全称后仍重复品牌，继续去掉
        first = prefix.split()[0]
        if rest.casefold().startswith(first.casefold()):
            rest = rest[len(first):].strip()
        return f"{brand} {rest}".strip() if rest else brand
    return text


def extract_exif(path: Path, img: Image.Image | None = None) -> dict[str, object]:
    """提取 EXIF 关键字段（拍摄时间、相机、ISO、光圈、快门、焦距及详细参数）。"""
    info: dict[str, object] = {}
    exif = None
    try:
        if img is not None:
            exif = img.getexif()
        else:
            with Image.open(path) as im:
                exif = im.getexif()
    except Exception:
        return info
    if not exif:
        return info

    def _get(tag: int) -> object:
        try:
            return exif.get(tag)
        except Exception:
            return None

    def _num(value: object) -> float | None:
        """把 EXIF 数值转成 float。

        Pillow 把 FNumber / ExposureTime / FocalLength 解析为
        ``PIL.TiffImagePlugin.IFDRational``，它不是 ``int`` / ``float`` 的子类；
        直接做 ``isinstance(v, (int, float))`` 会把这些字段全部丢掉。
        """
        if value is None:
            return None
        if isinstance(value, (int, float)):
            return float(value)
        if isinstance(value, (tuple, list)) and len(value) == 2:
            try:
                numerator, denominator = value
                if float(denominator) != 0:
                    return float(numerator) / float(denominator)
            except (TypeError, ValueError, ZeroDivisionError):
                pass
        try:
            return float(value)
        except (TypeError, ValueError, OverflowError):
            return None

    # 0x0112 Orientation
    orient = _get(0x0112)
    if isinstance(orient, int) and 1 <= orient <= 8:
        info["orientation"] = orient

    # Exif IFD (0x8769) 内的字段
    try:
        ifd = exif.get_ifd(0x8769) or {}
    except Exception:
        ifd = {}

    dt = _get(0x9003) or ifd.get(0x9003) or _get(0x0132)  # DateTimeOriginal / DateTime
    if isinstance(dt, bytes):
        try:
            dt = dt.decode("ascii", errors="ignore").rstrip("\x00")
        except Exception:
            dt = None
    if isinstance(dt, str):
        info["taken_at"] = dt

    make = _get(0x010F)
    model = _get(0x0110)
    camera = clean_camera_model(model, make)
    if camera:
        info["camera"] = camera

    iso = _num(ifd.get(0x8827) or _get(0x8827))
    if iso is not None:
        info["iso"] = int(iso)

    fnum = _num(ifd.get(0x829D) or _get(0x829D))
    if fnum is not None:
        info["aperture"] = fnum

    expo = _num(ifd.get(0x829A) or _get(0x829A))
    if expo is not None and expo > 0:
        # 存成 "1/125" 或 "2s"
        if expo < 1:
            info["shutter"] = f"1/{int(round(1 / expo))}"
        else:
            info["shutter"] = f"{expo:g}s"

    focal = _num(ifd.get(0x920A) or _get(0x920A))
    if focal is not None:
        info["focal_length"] = focal

    # ---- 详细拍摄参数（用于「图片详细信息」面板）----
    # 同时兼容 Exif IFD（真实相机）与顶层写入（部分软件生成的合成图）。
    def _detail(tag: int) -> object:
        v = ifd.get(tag)
        return v if v is not None else _get(tag)

    focal35 = _num(_detail(0xA405))
    if focal35 is not None:
        info["focal_length_35mm"] = int(focal35)

    lens = _detail(0xA434)
    if isinstance(lens, bytes):
        lens = lens.decode("ascii", errors="ignore").rstrip("\x00")
    if isinstance(lens, str):
        lens = lens.replace("\x00", "").strip()
    if lens and isinstance(lens, str):
        info["lens"] = lens

    bias = _num(_detail(0x9204))
    if bias is not None:
        info["exposure_bias"] = round(bias, 2)

    program = {0: "未定义", 1: "手动 M", 2: "光圈优先 A", 3: "快门优先 S",
               4: "程序自动 P", 5: "创意", 6: "运动", 7: "人像", 8: "风景"}.get(
                   int(_detail(0x8822) or 0))
    if program:
        info["exposure_program"] = program

    metering = {0: "未知", 1: "平均测光", 2: "中央重点", 3: "点测光",
                4: "多点测光", 5: "评价测光", 6: "局部测光"}.get(
                    int(_detail(0x9207) or 0))
    if metering:
        info["metering_mode"] = metering

    wb = {0: "自动", 1: "手动", 2: "白炽灯", 3: "荧光灯", 4: "闪光灯",
          5: "阴天", 6: "阴影", 7: "日光", 9: "自动(白)"}.get(int(_detail(0xA403) or 0))
    if wb:
        info["white_balance"] = wb

    flash = int(_detail(0x9209) or 0)
    info["flash"] = "未闪光" if flash in (0, 16) or flash & 0x1 == 0 else "已闪光"

    color_space = {1: "sRGB", 2: "Adobe RGB"}.get(int(_detail(0xA001) or 0))
    if color_space:
        info["color_space"] = color_space

    serial = _detail(0xA431)
    if isinstance(serial, bytes):
        serial = serial.decode("ascii", errors="ignore").rstrip("\x00")
    if isinstance(serial, str) and serial.strip():
        info["body_serial"] = serial.strip()

    shutter_count = _decode_shutter_count(_detail(0x927C))
    if shutter_count is not None:
        info["shutter_count"] = shutter_count

    return info


def make_thumb(img: Image.Image, thumb_dir: Path, digest: str, edge: int = THUMB_EDGE) -> str:
    """生成缩略图（保持比例，长边=edge），返回文件路径。"""
    thumb_dir.mkdir(parents=True, exist_ok=True)
    dest = thumb_dir / f"{digest}.jpg"
    if dest.exists():
        return str(dest)
    work = img.copy()
    work.thumbnail((edge, edge), Image.Resampling.LANCZOS)
    tmp = dest.with_suffix(".tmp")
    work.convert("RGB").save(tmp, "JPEG", quality=82, optimize=True)
    os.replace(tmp, dest)
    return str(dest)


def full_preview_path(preview_dir: Path, digest: str) -> Path:
    """全屏预览缓存路径（与 make_full_preview 共用，避免命名不一致）。"""
    return preview_dir / f"{digest}{PREVIEW_CACHE_SUFFIX}.jpg"


def make_full_preview(img: Image.Image, preview_dir: Path, digest: str) -> str:
    """生成全屏预览 JPEG：**保持原始分辨率**、高质量，放大后细节清晰。

    供浏览器无法直接显示的格式（RAW / TIFF / HEIC）走 ``/api/preview`` 时使用；
    JPEG 等原生格式不经过这里，直接返回原图，避免有损重编码。

    历史：v1 曾缩放到长边 1600 + quality 88，放大后明显发糊；v2 改为原始
    分辨率 + quality 92，并用 ``_hq`` 文件名后缀与旧缓存隔离，确保老用户
    不会继续命中低清缓存。
    """
    preview_dir.mkdir(parents=True, exist_ok=True)
    dest = full_preview_path(preview_dir, digest)
    if dest.exists():
        return str(dest)
    tmp = dest.with_suffix(".tmp")
    img.convert("RGB").save(tmp, "JPEG", quality=PREVIEW_JPEG_QUALITY, optimize=True)
    os.replace(tmp, dest)
    return str(dest)


def compute_phash(img: Image.Image, hash_size: int = 8, highfreq_factor: int = 4) -> str:
    """感知哈希（用于连拍/相似分组）。

    用 numpy 直接算 DCT-II，不依赖 ``imagehash.phash`` 背后的 scipy ——
    打包版为了体积排除了 scipy，原来这里会抛 ModuleNotFoundError，
    连带后面的缩略图生成一起被跳过。
    """
    size = hash_size * highfreq_factor
    pixels = np.asarray(
        img.convert("L").resize((size, size), Image.Resampling.LANCZOS),
        dtype=np.float64,
    )
    x = np.arange(size)
    basis = np.cos(np.pi * x[:, None] * (2 * x[None, :] + 1) / (2 * size))
    dct = basis @ pixels @ basis.T
    low = dct[:hash_size, :hash_size]
    # 与 imagehash.phash 一致：排除直流分量，以剩余系数中位数为阈值
    bits = (low > np.median(low[1:, :])).flatten()
    value = int("".join("1" if b else "0" for b in bits), 2)
    return f"{value:0{(len(bits) + 3) // 4}x}"


def compute_dhash(img: Image.Image) -> str:
    """差值哈希，作为 pHash 的补充信号。"""
    return str(imagehash.dhash(img.convert("RGB")))


# ---------------------------------------------------------------------------
# 扫描器
# ---------------------------------------------------------------------------
class Scanner:
    """递归扫描目录并把元数据写入数据库。

    使用示例::

        scanner = Scanner(db, thumb_dir)
        for result in scanner.scan(Path("D:/photos")):
            ...
    """

    def __init__(self, db, thumb_dir: Path) -> None:
        self.db = db
        self.thumb_dir = Path(thumb_dir)
        self._cached: dict[str, dict[str, object]] = {}
        #: 最近一次 scan 的统计（scanner.scan 是生成器，无法直接返回值）
        self.last_stats = ScanStats()

    # -- 缓存查询 -------------------------------------------------------
    def _load_cache(self, source_root: Path) -> dict[str, dict[str, object]]:
        """载入该根目录下已有记录的 (size, mtime, sha256, phash...)。"""
        key = str(source_root)
        if key not in self._cached:
            rows = self.db.query(
                "SELECT path, size_bytes, mtime, sha256, phash, width, height, format, "
                "taken_at, camera, iso, aperture, shutter, focal_length, orientation, "
                "thumb_path, decode_error, meta_version FROM photos WHERE source_root=?",
                (key,),
            )
            self._cached[key] = {r["path"]: dict(r) for r in rows}
        return self._cached[key]

    def invalidate_cache(self) -> None:
        self._cached.clear()

    # -- 主流程 ---------------------------------------------------------
    def scan(
        self,
        source_root: Path,
        progress: Callable[[ScanStats], None] | None = None,
        should_stop: Callable[[], bool] | None = None,
    ) -> Iterator[ScanResult]:
        """递归扫描 ``source_root``，逐个产出 ``ScanResult``。

        ``should_stop`` 返回 True 时提前中止（支持断点续跑）。
        """
        source_root = Path(source_root).expanduser().resolve()
        if not source_root.is_dir():
            raise NotADirectoryError(f"源目录不存在或不是目录：{source_root}")

        cache = self._load_cache(source_root)
        # 默认导出目录是源目录下的 like/，不能把它当作待筛选照片再次扫描
        files = sorted(
            p for p in source_root.rglob("*")
            if p.is_file()
            and is_image_file(p)
            and not any(
                parent.name == "like" and parent.parent == source_root
                for parent in p.parents
            )
        )

        # 同目录「同名照片 + RAW 底片」只保留照片：如 DSC_0001.JPG 与
        # DSC_0001.NEF 同时存在时，跳过 NEF（不解码、不入库、不占缩略图）。
        # 底片仍可由「RAW 底片导出」从底片目录单独按文件名匹配导出。
        photo_keys: set[tuple[Path, str]] = {
            (p.parent, p.stem.casefold())
            for p in files if p.suffix.lower() in PHOTO_EXTENSIONS
        }
        files = [
            p for p in files
            if p.suffix.lower() not in RAW_EXTENSIONS
            or not raw_has_sidecar_photo(p, photo_keys)
        ]

        stats = ScanStats(total=len(files))
        self.last_stats = stats

        for path in files:
            if should_stop is not None and should_stop():
                break
            try:
                st = path.stat()
            except OSError:
                stats.skipped += 1
                continue

            key = str(path)
            cached = cache.get(key)
            if (
                cached
                and cached.get("size_bytes") == st.st_size
                and abs(float(cached.get("mtime") or 0) - st.st_mtime) < 1e-6
                and cached.get("decode_error") is None
                and int(cached.get("meta_version") or 0) == META_VERSION
            ):
                # 命中缓存：复用全部计算结果，不重读文件内容
                stats.reused += 1
                stats.processed += 1
                yield ScanResult(
                    path=path,
                    rel_path=str(path.relative_to(source_root)),
                    source_root=source_root,
                    size_bytes=st.st_size,
                    mtime=st.st_mtime,
                    sha256=str(cached["sha256"]),
                    phash=cached.get("phash"),
                    width=cached.get("width"),
                    height=cached.get("height"),
                    format=cached.get("format"),
                    taken_at=cached.get("taken_at"),
                    camera=cached.get("camera"),
                    iso=cached.get("iso"),
                    aperture=cached.get("aperture"),
                    shutter=cached.get("shutter"),
                    focal_length=cached.get("focal_length"),
                    orientation=int(cached.get("orientation") or 1),
                    thumb_path=cached.get("thumb_path"),
                    decode_error=cached.get("decode_error"),
                    meta_version=META_VERSION,
                )
                if progress:
                    progress(stats)
                continue

            result = self._process_file(path, source_root)
            if result is None:
                stats.failed += 1
                stats.processed += 1
                if progress:
                    progress(stats)
                continue

            self.db.upsert_photo(result.to_row())
            cache[key] = {
                "path": key,
                "size_bytes": result.size_bytes,
                "mtime": result.mtime,
                "sha256": result.sha256,
                "phash": result.phash,
                "width": result.width,
                "height": result.height,
                "format": result.format,
                "taken_at": result.taken_at,
                "camera": result.camera,
                "iso": result.iso,
                "aperture": result.aperture,
                "shutter": result.shutter,
                "focal_length": result.focal_length,
                "orientation": result.orientation,
                "thumb_path": result.thumb_path,
                "decode_error": result.decode_error,
                "meta_version": result.meta_version,
            }
            stats.processed += 1
            yield result
            if progress:
                progress(stats)

    def _process_file(self, path: Path, source_root: Path) -> ScanResult | None:
        """处理单个文件：哈希 → 解码 → EXIF → pHash → 缩略图。"""
        try:
            st = path.stat()
            digest = sha256_file(path)
        except OSError:
            return None

        img: Image.Image | None = None
        decode_error: str | None = None
        width = height = None
        fmt = path.suffix.lower().lstrip(".")
        phash: str | None = None
        thumb_path: str | None = None
        exif: dict[str, object] = {}
        img: Image.Image | None = None

        try:
            img = open_image(path)
            width, height = img.size
            exif = extract_exif(path, img)
            # 缩略图优先：任何哈希/EXIF 异常都不能让列表失去预览
            thumb_path = make_thumb(img, self.thumb_dir, digest)
        except Exception as exc:  # 损坏文件 / 缺依赖
            decode_error = f"{type(exc).__name__}: {exc}"[:500]
        if img is not None:
            try:
                phash = compute_phash(img)
            except Exception as exc:  # 哈希失败只影响去重，不影响扫描与缩略图
                decode_error = (decode_error + " | " if decode_error else "") + \
                    f"phash: {type(exc).__name__}: {exc}"[:300]
        if img is not None:
            try:
                img.close()
            except Exception:
                pass

        return ScanResult(
            path=path,
            rel_path=str(path.relative_to(source_root)),
            source_root=source_root,
            size_bytes=st.st_size,
            mtime=st.st_mtime,
            sha256=digest,
            phash=phash,
            width=width,
            height=height,
            format=fmt,
            taken_at=exif.get("taken_at"),  # type: ignore[arg-type]
            camera=exif.get("camera"),  # type: ignore[arg-type]
            iso=exif.get("iso"),  # type: ignore[arg-type]
            aperture=exif.get("aperture"),  # type: ignore[arg-type]
            shutter=exif.get("shutter"),  # type: ignore[arg-type]
            focal_length=exif.get("focal_length"),  # type: ignore[arg-type]
            orientation=int(exif.get("orientation") or 1),  # type: ignore[arg-type]
            thumb_path=thumb_path,
            decode_error=decode_error,
        )


def np_to_jpeg_bytes(img: Image.Image, quality: int = 85, max_edge: int | None = None) -> bytes:
    """把 PIL 图像编码为 JPEG 字节（可限制长边）。"""
    work = img
    if max_edge:
        work = img.copy()
        work.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    work.convert("RGB").save(buf, "JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def array_to_image(arr: np.ndarray) -> Image.Image:
    """numpy 灰度/彩色数组 → PIL 图像。"""
    if arr.ndim == 2:
        return Image.fromarray(arr.astype(np.uint8), mode="L")
    return Image.fromarray(arr.astype(np.uint8), mode="RGB")
