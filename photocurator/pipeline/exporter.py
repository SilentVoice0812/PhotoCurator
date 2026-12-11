"""导出器：复制 / 移动 / dry-run 预览 / 报告 / XMP sidecar。

**安全原则（不可协商）**：

1. 默认 **copy**，不删原图；``move`` 模式也只把原文件移入**回收站**（可还原），
   绝不 ``shutil.rmtree`` 或直接 ``os.remove``。
2. 全程 **dry-run 先行**，界面先出清单，用户确认后才执行。
3. 保留 **相对目录结构**，同名文件自动加后缀，**绝不覆盖**已有文件。
4. 写 ``report.csv`` / ``report.json`` 与 XMP sidecar（Lightroom / darktable / digiKam 可读）。
   照片与 RAW 底片**都**会写 sidecar，命名遵循 Adobe 约定（见 :func:`sidecar_path`）。
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

#: XMP 命名空间
XMP_NS = "http://ns.adobe.com/xap/1.0/"
EXIF_NS = "http://ns.adobe.com/exif/1.0/"
XMP_TAGS_NS = "http://ns.adobe.com/xmp/1.0/"
XMP_RATING_NS = "http://ns.adobe.com/xap/1.0/"
DC_NS = "http://purl.org/dc/elements/1.1/"


@dataclass(slots=True)
class ExportItem:
    """待导出的单张照片。"""

    photo_id: int
    src: Path
    dst: Path
    rel_path: str
    total: float
    category: str | None = None
    dims: dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    comment: str | None = None
    review: dict[str, Any] | None = None
    #: "photo"=照片本身；"raw"=按文件名匹配到的 RAW 底片（同样写 XMP）
    kind: str = "photo"
    #: 导出后的目标相对路径（平铺时就是文件名，保留层级时是相对路径）
    dst_rel: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "photo_id": self.photo_id,
            "src": str(self.src),
            "dst": str(self.dst),
            "rel_path": self.rel_path,
            "dst_rel": self.dst_rel or self.rel_path,
            "total": round(self.total, 2),
            "category": self.category,
            "dims": {k: round(v, 2) for k, v in self.dims.items()},
            "reasons": self.reasons,
            "comment": self.comment,
            "kind": self.kind,
            # 预览用：这条记录导出会写哪个 sidecar（RAW 与非 RAW 命名规则不同）
            "sidecar": str(sidecar_path(self.dst)),
        }


@dataclass(slots=True)
class ExportPlan:
    """导出计划（dry-run 结果）。"""

    items: list[ExportItem] = field(default_factory=list)
    target_dir: Path | None = None
    mode: str = "copy"
    conflicts: list[str] = field(default_factory=list)
    total_size: int = 0
    #: 按文件名匹配到的 RAW 底片（独立导出，与照片写同样的 XMP，不参与照片计数）
    raw_items: list[ExportItem] = field(default_factory=list)
    #: 底片单独的目标目录；None 时使用 target_dir/RAW 子目录
    raw_target_dir: Path | None = None
    #: 未找到匹配底片的照片文件名
    raw_missing: list[str] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.items)

    @property
    def raw_count(self) -> int:
        return len(self.raw_items)

    def as_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "target_dir": str(self.target_dir) if self.target_dir else None,
            "mode": self.mode,
            "conflicts": self.conflicts,
            "total_size": self.total_size,
            "total_size_mb": round(self.total_size / 1024 / 1024, 2),
            "items": [i.as_dict() for i in self.items],
            "raw_count": self.raw_count,
            "raw_target_dir": str(self.raw_target_dir) if self.raw_target_dir else None,
            "raw_missing": self.raw_missing[:50],
            "raw_items": [i.as_dict() for i in self.raw_items[:100]],
        }


class ExportError(RuntimeError):
    """导出错误。"""


def unique_dst(dst: Path) -> Path:
    """避免覆盖：若目标已存在，追加 ``_1`` / ``_2`` 后缀。"""
    if not dst.exists():
        return dst
    stem, suffix = dst.stem, dst.suffix
    for i in range(1, 10000):
        cand = dst.with_name(f"{stem}_{i}{suffix}")
        if not cand.exists():
            return cand
    raise ExportError(f"无法为 {dst} 找到可用的文件名")


def select_photo_rows(
    db,
    source: Path | None,
    selected_ids: list[int] | None = None,
    min_score: float | None = None,
    max_score: float | None = None,
    keep_only_best_in_group: bool = True,
    scope: str = "source",
    category: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    formats: str | None = None,
    search: str | None = None,
    score_status: str | None = None,
) -> list[Any]:
    """按筛选条件选取照片行（导出与物理删除共用，保证两者所见即所得）。

    条件语义与 ``/api/photos`` 列表接口一致：scope/category/分数区间/日期/格式/文件名搜索，
    外加人工覆写优先（decision=exclude 排除）与连拍组去重。
    """
    source = Path(source).resolve() if source is not None else None
    if scope == "history":
        where = ["a.total IS NOT NULL"]
    elif scope == "favorite":
        where = ["p.favorite = 1"]
    else:
        where = ["p.source_root = ?"]
    params: list[Any] = [] if scope in ("history", "favorite") else [str(source)]
    if selected_ids is not None:
        if not selected_ids:
            return []
        where.append(f"p.id IN ({','.join('?' * len(selected_ids))})")
        params.extend(int(i) for i in selected_ids)
    # 评分状态：未评分 / 已本地评分 / 已 AI 评分（与 /api/photos 列表一致）
    from ..storage.db import score_status_sql
    status_sql, status_params = score_status_sql(score_status)
    if status_sql:
        where.append(status_sql)
        params.extend(status_params)
    if category:
        where.append("a.category = ?")
        params.append(category)
    if date_from:
        where.append("REPLACE(SUBSTR(p.taken_at,1,10), ':', '-') >= ?")
        params.append(date_from[:10])
    if date_to:
        where.append("REPLACE(SUBSTR(p.taken_at,1,10), ':', '-') <= ?")
        params.append(date_to[:10])
    if formats:
        from .scanner import expand_formats
        flist = expand_formats(formats)
        if flist:
            where.append(f"LOWER(p.format) IN ({','.join('?' for _ in flist)})")
            params.extend(flist)
    if search and search.strip():
        # 按文件名/相对路径模糊查询，大小写不敏感；转义 LIKE 通配符避免误匹配
        pat = search.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        where.append("LOWER(p.rel_path) LIKE LOWER(?) ESCAPE '\\'")
        params.append(f"%{pat}%")

    rows = db.query(
        f"""
        SELECT p.id, p.path, p.rel_path, p.size_bytes, p.source_root,
               a.total, a.dims, a.category, a.reasons, a.is_group_best,
               o.decision
        FROM photos p
        LEFT JOIN assessments a ON a.photo_id = p.id
        LEFT JOIN overrides o ON o.photo_id = p.id
        WHERE {' AND '.join(where)}
        """,
        params,
    )

    picked: list[Any] = []
    for r in rows:
        decision = r["decision"]
        if decision == "exclude":
            continue
        # is_group_best=NULL 表示未分组，必须保留；只跳过明确为 0 的组内非最优
        if keep_only_best_in_group and r["is_group_best"] is not None and not r["is_group_best"]:
            if decision != "keep":
                continue
        if min_score is not None and (r["total"] is None or float(r["total"]) < min_score):
            continue
        if max_score is not None and (r["total"] is None or float(r["total"]) > max_score):
            continue
        picked.append(r)
    return picked


def build_plan(
    db,
    source: Path,
    target_dir: Path,
    selected_ids: list[int] | None = None,
    mode: str = "copy",
    min_score: float | None = None,
    max_score: float | None = None,
    keep_only_best_in_group: bool = True,
    scope: str = "source",
    category: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    formats: str | None = None,
    search: str | None = None,
    score_status: str | None = None,
    raw_source_dir: str | None = None,
    raw_target_dir: str | None = None,
    preserve_structure: bool = False,
) -> ExportPlan:
    """构建导出计划（不改动任何文件）。

    ``scope``：
    - ``source``  ：仅当前源目录（默认，导出的就是刚扫描的那批）；
    - ``history`` ：全库已评分照片（跨目录，与「历史评分」视图一致）；
    - ``favorite``：全库收藏照片。

    目标路径默认**平铺**：所有照片直接落在用户选择的目标目录里，源目录下的
    子目录（如 ``P0/``）不会在目标目录里再造一层；同名文件自动加 ``_1`` 后缀，
    **绝不覆盖**。需要保留源目录层级时传 ``preserve_structure=True``。

    跨目录导出（``scope`` 为 history/favorite，来源目录不止一个）默认同样平铺，
    不同来源的同名文件靠 ``_1`` 后缀区分；勾选「保留源目录层级」后则加上
    「上级目录名」前缀，保持来源可辨识。

    ``raw_target_dir`` 给底片单独的目标目录；未指定时使用照片目标目录下的
    ``RAW`` 子目录，保证照片与底片不会混在一起。
    """
    target_dir = Path(target_dir).resolve()
    raw_target = Path(raw_target_dir).expanduser().resolve() if raw_target_dir else None
    plan = ExportPlan(target_dir=target_dir, mode=mode, raw_target_dir=raw_target)

    rows = select_photo_rows(
        db, source, selected_ids=selected_ids, min_score=min_score, max_score=max_score,
        keep_only_best_in_group=keep_only_best_in_group, scope=scope, category=category,
        date_from=date_from, date_to=date_to, formats=formats, search=search,
        score_status=score_status,
    )

    cross_dir = scope in ("history", "favorite")

    for r in rows:
        src = Path(r["path"])
        if not src.exists():
            continue
        rel = str(r["rel_path"])
        if preserve_structure:
            # 保留源目录层级；跨目录时额外加「上级目录名」前缀区分不同来源
            if cross_dir:
                root = str(r["source_root"] or "")
                parent = Path(root).name or "unknown"
                rel = f"{parent}/{rel}"
            dst_rel = rel
        else:
            # 平铺：只取文件名，源目录的子目录层级不带到目标目录
            dst_rel = Path(rel).name
        dst = target_dir / dst_rel
        if dst.exists():
            dst = unique_dst(dst)
            plan.conflicts.append(f"{dst_rel} 已存在，将重命名为 {dst.name}")

        review = None
        llm_row = db.query_one(
            "SELECT payload FROM llm_reviews WHERE photo_id=? ORDER BY created_at DESC LIMIT 1",
            (r["id"],),
        )
        if llm_row is not None:
            try:
                review = json.loads(llm_row["payload"])
            except (ValueError, TypeError):
                review = None

        item = ExportItem(
            photo_id=int(r["id"]),
            src=src,
            dst=dst,
            rel_path=rel,
            dst_rel=dst_rel,
            total=float(r["total"] or 0.0),
            category=r["category"],
            dims=_loads_dict(r["dims"]),
            reasons=_loads_list(r["reasons"]),
            comment=(review or {}).get("comment"),
            review=review,
        )
        plan.items.append(item)
        plan.total_size += int(r["size_bytes"] or 0)

    # RAW 底片匹配：按主文件名（大小写不敏感）在底片目录递归查找，
    # 一次性建索引，避免对每张照片重复遍历（底片目录可能有上万文件）。
    if raw_source_dir:
        # 未显式指定底片目标时使用照片目标目录下的 RAW 子目录，
        # 保证同一批导出的照片和底片分开放置。
        if plan.raw_target_dir is None:
            plan.raw_target_dir = (plan.target_dir / "RAW").resolve()
        _attach_raw_negs(plan, Path(raw_source_dir).expanduser())

    return plan


def _attach_raw_negs(plan: ExportPlan, raw_root: Path) -> None:
    """为已入选照片按主文件名匹配 RAW 底片，写入 ``plan.raw_items``。

    底片目录不存在时静默跳过（只在 conficts 里提示一次）。匹配不上的照片
    记入 ``raw_missing``，不阻断导出。
    """
    if not raw_root.is_dir():
        plan.conflicts.append(f"RAW 底片目录不存在：{raw_root}")
        return

    from .scanner import RAW_EXTENSIONS  # 延迟导入避免循环

    # 一次遍历建索引：主文件名(小写) -> RAW 路径。
    # 同名多格式时按扩展名排序取第一个，保证结果稳定。
    index: dict[str, Path] = {}
    for p in sorted(raw_root.rglob("*")):
        if p.is_file() and p.suffix.lower() in RAW_EXTENSIONS:
            key = p.stem.casefold()
            if key not in index:
                index[key] = p

    for item in plan.items:
        stem = Path(item.rel_path).stem.casefold()
        raw = index.get(stem)
        if raw is None:
            plan.raw_missing.append(item.rel_path)
            continue
        # 底片独立落到 raw_target_dir，路径与照片保持一致（平铺或保留层级）；
        # 这样同一批导出里照片和底片都在，但分开放置，不会互相覆盖/混淆。
        raw_rel = Path(item.dst_rel or item.rel_path).with_suffix(raw.suffix)
        dst = (plan.raw_target_dir or plan.target_dir / "RAW") / raw_rel
        if dst.exists():
            dst = unique_dst(dst)
        raw_item = ExportItem(
            photo_id=item.photo_id,
            src=raw,
            dst=dst,
            rel_path=str(raw_rel),
            dst_rel=str(raw_rel),
            total=item.total,
            category=item.category,
            dims=item.dims,
            reasons=item.reasons,
            comment=item.comment,
            review=item.review,
            kind="raw",
        )
        plan.raw_items.append(raw_item)
        try:
            plan.total_size += raw.stat().st_size
        except OSError:
            pass


def _loads_dict(v: str | None) -> dict:
    if not v:
        return {}
    try:
        d = json.loads(v)
        return d if isinstance(d, dict) else {}
    except (ValueError, TypeError):
        return {}


def _loads_list(v: str | None) -> list:
    if not v:
        return []
    try:
        d = json.loads(v)
        return d if isinstance(d, list) else []
    except (ValueError, TypeError):
        return []


# ---------------------------------------------------------------------------
# 回收站（Windows / macOS）
# ---------------------------------------------------------------------------
def move_to_recycle_bin(path: Path) -> bool:
    """把文件移入系统回收站（可还原）。

    Windows 主路径直接调用 Shell API ``SHFileOperationW``（FO_DELETE +
    FOF_ALLOWUNDO），**不启动任何子进程**：既不会弹出 PowerShell 黑窗口，
    也比逐张启动 PowerShell 快一个数量级。macOS 直接移入 ``~/.Trash``。

    失败返回 False，调用方应保留原文件不动。
    """
    path = Path(path)
    if not path.exists():
        return True

    if os.name == "nt":
        if _shell_recycle(path):
            return True
        if _powershell_recycle(path):
            return True
    return _fallback_recycle(path)


def _shell_recycle(path: Path) -> bool:
    """用 shell32.SHFileOperationW 把文件送入回收站：无子进程、无窗口。"""
    try:
        import ctypes
        from ctypes import wintypes

        class SHFILEOPSTRUCTW(ctypes.Structure):
            _fields_ = [
                ("hwnd", wintypes.HWND),
                ("wFunc", wintypes.UINT),
                ("pFrom", wintypes.LPCWSTR),
                ("pTo", wintypes.LPCWSTR),
                ("fFlags", wintypes.WORD),
                ("fAnyOperationsAborted", wintypes.BOOL),
                ("hNameMappings", wintypes.LPVOID),
                ("lpszProgressTitle", wintypes.LPCWSTR),
            ]

        FO_DELETE = 3
        FOF_SILENT = 0x0004
        FOF_NOCONFIRMATION = 0x0010
        FOF_ALLOWUNDO = 0x0040
        FOF_NOERRORUI = 0x0400

        op = SHFILEOPSTRUCTW()
        op.hwnd = None
        op.wFunc = FO_DELETE
        # LPCWSTR 赋值时 ctypes 会自动补一个 \0，这里再加一个构成双 \0 结尾
        op.pFrom = str(path) + "\x00"
        op.pTo = None
        op.fFlags = FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI
        op.fAnyOperationsAborted = False

        ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
        # 以文件是否真的消失为准，比仅看返回码更可靠
        return not path.exists()
    except Exception:
        return False


def _powershell_recycle(path: Path) -> bool:
    """PowerShell 兜底：隐藏窗口，避免闪屏。"""
    ps = (
        "Add-Type -AssemblyName Microsoft.VisualBasic; "
        f"[Microsoft.VisualBasic.FileIO.FileSystem]::DeleteFile("
        f"'{path}', 'OnlyErrorDialogs', 'SendToRecycleBin')"
    )
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
            capture_output=True, timeout=60, creationflags=creationflags,
        )
        return proc.returncode == 0 and not path.exists()
    except (OSError, subprocess.SubprocessError):
        return False


def _fallback_recycle(path: Path) -> bool:
    """兜底：移动到用户回收站目录（仍可手动还原）。"""
    try:
        if sys.platform == "darwin":
            trash = Path.home() / ".Trash"
        elif os.name == "nt":
            drive = os.environ.get("SystemDrive", "C:")
            trash = Path(drive) / "$Recycle.Bin" / "SID" / "S-1-5-21-0-0-0-1001"
            if not trash.exists():
                trash = Path.home() / ".photocurator" / "trash"
        else:
            trash = Path.home() / ".local" / "share" / "Trash" / "files"
        trash.mkdir(parents=True, exist_ok=True)
        target = trash / path.name
        if target.exists():
            stem, suffix = path.stem, path.suffix
            i = 1
            while (trash / f"{stem}_{i}{suffix}").exists():
                i += 1
            target = trash / f"{stem}_{i}{suffix}"
        shutil.move(str(path), str(target))
        return True
    except (OSError, shutil.Error):
        return False


# ---------------------------------------------------------------------------
# XMP sidecar
# ---------------------------------------------------------------------------
def build_xmp(
    rating: int,
    category: str | None,
    labels: list[str],
    comment: str | None,
) -> str:
    """生成 XMP sidecar 内容（Lightroom / darktable / digiKam 可读）。"""
    from xml.sax.saxutils import escape

    rating = int(max(0, min(5, rating)))
    label_xml = "\n".join(
        f"    <rdf:li>{escape(l)}</rdf:li>" for l in labels[:50]
    )
    desc_xml = f"    <dc:description>\n      <rdf:Alt>\n        <rdf:li xml:lang=\"x-default\">{escape(comment or '')}</rdf:li>\n      </rdf:Alt>\n    </dc:description>" if comment else ""

    return f"""<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="PhotoCurator 0.1">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about=""
        xmlns:xmp="http://ns.adobe.com/xap/1.0/"
        xmlns:dc="http://purl.org/dc/elements/1.1/"
        xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/">
      <xmp:Rating>{rating}</xmp:Rating>
      <dc:subject>
        <rdf:Bag>
{label_xml}
        </rdf:Bag>
      </dc:subject>
      <photoshop:Instructions>{escape(comment or '')}</photoshop:Instructions>
{desc_xml}
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>
"""


def sidecar_path(dst: Path) -> Path:
    """sidecar 的路径，命名遵循 Adobe Camera Raw / Lightroom 的约定。

    - **RAW**（``.NEF`` / ``.CR3`` / ``.ARW`` …）：``DSC_0001.NEF`` → ``DSC_0001.xmp``
      （**替换**扩展名）。Lightroom / ACR 只按「主文件名 + .xmp」找 RAW 的 sidecar，
      写成 ``DSC_0001.NEF.xmp`` 会导致评分、关键词、点评在 LR 里全部读不到。
    - **非 RAW**（JPG / PNG / HEIC …）：``a.jpg`` → ``a.jpg.xmp``（**追加**扩展名），
      避免与同名 RAW 的 sidecar 撞名。

    darktable / digiKam 对两种命名都能识别，Lightroom 严格按上面这条。
    """
    from .scanner import RAW_EXTENSIONS  # 延迟导入避免循环

    if dst.suffix.lower() in RAW_EXTENSIONS:
        return dst.with_suffix(".xmp")
    return dst.with_suffix(dst.suffix + ".xmp")


def write_xmp_sidecar(dst: Path, rating: int, category: str | None,
                      labels: list[str], comment: str | None) -> Path:
    """在目标文件旁写 ``.xmp`` sidecar（命名规则见 :func:`sidecar_path`）。"""
    xmp_path = sidecar_path(dst)
    all_labels = list(labels)
    if category:
        all_labels.insert(0, category)
    xmp_path.write_text(build_xmp(rating, category, all_labels, comment), encoding="utf-8")
    return xmp_path


def _rating_and_labels(item: ExportItem) -> tuple[int, list[str]]:
    """sidecar 内容：0~5 星（总分 / 20 取整）+ 前三条扣分原因。照片与底片共用。"""
    rating = int(max(0, min(5, round(item.total / 20))))
    labels = [r.split("（")[0] for r in item.reasons[:3]]
    return rating, labels


# ---------------------------------------------------------------------------
# 执行导出
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class ExportResult:
    """导出结果。"""

    copied: int = 0
    moved: int = 0
    failed: int = 0
    sidecars: int = 0
    raw_copied: int = 0
    #: 为 RAW 底片写出的 XMP sidecar 数量（与 sidecars 分开计，便于核对）
    raw_sidecars: int = 0
    errors: list[str] = field(default_factory=list)
    report_csv: str | None = None
    report_json: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "copied": self.copied,
            "moved": self.moved,
            "failed": self.failed,
            "sidecars": self.sidecars,
            "raw_copied": self.raw_copied,
            "raw_sidecars": self.raw_sidecars,
            "errors": self.errors[:50],
            "report_csv": self.report_csv,
            "report_json": self.report_json,
        }


def execute_export(
    plan: ExportPlan,
    write_sidecar: bool = True,
    write_reports: bool = True,
    move_to_trash: bool = True,
    progress=None,
) -> ExportResult:
    """执行导出计划。

    ``mode='copy'``：复制原文件到目标目录，原文件不动。
    ``mode='move'``：复制到目标目录 → 校验一致 → 原文件移入回收站。

    ``write_sidecar=True`` 时照片**与 RAW 底片**都会写 XMP sidecar
    （底片计数在 ``result.raw_sidecars``）；RAW 始终只复制，不会被移入回收站。
    """
    result = ExportResult()
    target = plan.target_dir
    if target is None:
        raise ExportError("导出计划缺少目标目录")
    target.mkdir(parents=True, exist_ok=True)

    # 本次导出已写过的 sidecar 路径：照片与底片落在同一目录、且主文件名相同
    # （例如被导出的「照片」本身就是 RAW）时，两者的 sidecar 会指向同一个文件，
    # 后写的不能把先写的覆盖掉。
    written_sidecars: set[Path] = set()

    for i, item in enumerate(plan.items, 1):
        try:
            item.dst.parent.mkdir(parents=True, exist_ok=True)
            dst = unique_dst(item.dst)
            item.dst = dst

            shutil.copy2(item.src, dst)
            # 校验：字节数一致
            if dst.stat().st_size != item.src.stat().st_size:
                dst.unlink(missing_ok=True)
                raise ExportError(f"复制校验失败：{item.src.name}")

            if plan.mode == "move":
                ok = move_to_recycle_bin(item.src) if move_to_trash else False
                if ok:
                    result.moved += 1
                else:
                    result.errors.append(f"{item.src.name}：无法移入回收站，原文件已保留")
            else:
                result.copied += 1

            if write_sidecar:
                rating, labels = _rating_and_labels(item)
                written_sidecars.add(
                    write_xmp_sidecar(dst, rating, item.category, labels, item.comment)
                )
                result.sidecars += 1

        except Exception as exc:
            result.failed += 1
            result.errors.append(f"{item.src.name}：{type(exc).__name__}: {exc}"[:300])

        if progress:
            progress(i, len(plan.items), item.src.name)

    # RAW 底片：始终复制（即使 mode='move' 也只复制底片，不移动原底片），
    # 不计入照片复制数。sidecar 与照片同内容，但命名按 RAW 约定（见 sidecar_path），
    # 这样把底片目录直接拖进 Lightroom 就能看到星级 / 关键词 / 点评。
    for raw_item in plan.raw_items:
        try:
            raw_item.dst.parent.mkdir(parents=True, exist_ok=True)
            dst = unique_dst(raw_item.dst)
            raw_item.dst = dst
            shutil.copy2(raw_item.src, dst)
            if dst.stat().st_size != raw_item.src.stat().st_size:
                dst.unlink(missing_ok=True)
                raise ExportError(f"底片复制校验失败：{raw_item.src.name}")
            result.raw_copied += 1

            if write_sidecar and sidecar_path(dst) not in written_sidecars:
                rating, labels = _rating_and_labels(raw_item)
                written_sidecars.add(
                    write_xmp_sidecar(dst, rating, raw_item.category, labels, raw_item.comment)
                )
                result.raw_sidecars += 1
        except Exception as exc:
            result.failed += 1
            result.errors.append(f"底片 {raw_item.src.name}：{type(exc).__name__}: {exc}"[:300])

    if write_reports:
        result.report_csv = _write_csv(plan, target)
        result.report_json = _write_json(plan, target)

    return result


def _write_csv(plan: ExportPlan, target: Path) -> str:
    path = target / "report.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow([
            "文件名", "相对路径", "总分", "类别", "技术", "画质", "构图", "美学",
            "扣分原因", "点评", "目标路径",
        ])
        for it in plan.items:
            w.writerow([
                it.src.name,
                it.rel_path,
                f"{it.total:.1f}",
                it.category or "",
                f"{it.dims.get('technical', 0) * 100:.0f}",
                f"{it.dims.get('perceptual', 0) * 100:.0f}",
                f"{it.dims.get('composition', 0) * 100:.0f}",
                f"{it.dims.get('aesthetic', 0) * 100:.0f}",
                " | ".join(it.reasons),
                (it.comment or "").replace("\n", " "),
                str(it.dst),
            ])
    return str(path)


def _write_json(plan: ExportPlan, target: Path) -> str:
    path = target / "report.json"
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "target_dir": str(target),
        "mode": plan.mode,
        "count": plan.count,
        "items": [i.as_dict() for i in plan.items],
        "raw_count": plan.raw_count,
        "raw_target_dir": str(plan.raw_target_dir) if plan.raw_target_dir else None,
        "raw_items": [i.as_dict() for i in plan.raw_items],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)
