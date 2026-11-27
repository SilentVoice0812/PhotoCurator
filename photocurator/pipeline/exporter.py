"""导出器：复制 / 移动 / dry-run 预览 / 报告 / XMP sidecar。

**安全原则（不可协商）**：

1. 默认 **copy**，不删原图；``move`` 模式也只把原文件移入**回收站**（可还原），
   绝不 ``shutil.rmtree`` 或直接 ``os.remove``。
2. 全程 **dry-run 先行**，界面先出清单，用户确认后才执行。
3. 保留 **相对目录结构**，同名文件自动加后缀，**绝不覆盖**已有文件。
4. 写 ``report.csv`` / ``report.json`` 与 XMP sidecar（Lightroom / darktable / digiKam 可读）。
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
    #: "photo"=照片本身；"raw"=按文件名匹配到的 RAW 底片（不写 XMP）
    kind: str = "photo"

    def as_dict(self) -> dict[str, Any]:
        return {
            "photo_id": self.photo_id,
            "src": str(self.src),
            "dst": str(self.dst),
            "rel_path": self.rel_path,
            "total": round(self.total, 2),
            "category": self.category,
            "dims": {k: round(v, 2) for k, v in self.dims.items()},
            "reasons": self.reasons,
            "comment": self.comment,
            "kind": self.kind,
        }


@dataclass(slots=True)
class ExportPlan:
    """导出计划（dry-run 结果）。"""

    items: list[ExportItem] = field(default_factory=list)
    target_dir: Path | None = None
    mode: str = "copy"
    conflicts: list[str] = field(default_factory=list)
    total_size: int = 0
    #: 按文件名匹配到的 RAW 底片（独立导出，不写 XMP，不参与照片计数）
    raw_items: list[ExportItem] = field(default_factory=list)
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


def build_plan(
    db,
    source: Path,
    target_dir: Path,
    selected_ids: list[int] | None = None,
    mode: str = "copy",
    min_score: float | None = None,
    keep_only_best_in_group: bool = True,
    scope: str = "source",
    date_from: str | None = None,
    date_to: str | None = None,
    formats: str | None = None,
    raw_source_dir: str | None = None,
) -> ExportPlan:
    """构建导出计划（不改动任何文件）。

    ``scope``：
    - ``source``  ：仅当前源目录（默认，导出的就是刚扫描的那批）；
    - ``history`` ：全库已评分照片（跨目录，与「历史评分」视图一致）；
    - ``favorite``：全库收藏照片。

    跨目录时文件名可能重复，因此目标路径加上「上级目录名」前缀避免互相覆盖。
    """
    source = Path(source).resolve() if source is not None else None
    target_dir = Path(target_dir).resolve()
    plan = ExportPlan(target_dir=target_dir, mode=mode)

    if scope == "history":
        where = ["a.total IS NOT NULL"]
    elif scope == "favorite":
        where = ["p.favorite = 1"]
    else:
        where = ["p.source_root = ?"]
    params: list[Any] = [] if scope in ("history", "favorite") else [str(source)]
    if selected_ids is not None:
        if not selected_ids:
            return plan
        where.append(f"p.id IN ({','.join('?' * len(selected_ids))})")
        params.extend(int(i) for i in selected_ids)
    # 拍摄日期区间 + 图片格式筛选（与列表接口保持同一套语义）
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

    for r in rows:
        # 人工覆写优先
        decision = r["decision"]
        if decision == "exclude":
            continue
        # 连拍组过滤：**只过滤明确标记为「组内非最优」的照片**（is_group_best = 0）。
        # is_group_best = NULL 表示该照片不属于任何相似组，必须保留。
        if keep_only_best_in_group and r["is_group_best"] is not None and not r["is_group_best"]:
            # 组内非最优：若人工标记为 keep 则保留，否则跳过
            if decision != "keep":
                continue
        if min_score is not None and (r["total"] is None or float(r["total"]) < min_score):
            continue

        src = Path(r["path"])
        if not src.exists():
            continue
        rel = str(r["rel_path"])
        # 跨目录导出时同名文件会互相覆盖：用「上级目录名/文件名」区分。
        if scope in ("history", "favorite"):
            root = str(r["source_root"] or "")
            parent = Path(root).name or "unknown"
            rel = f"{parent}/{rel}"
        dst = target_dir / rel
        if dst.exists():
            dst = unique_dst(dst)
            plan.conflicts.append(f"{rel} 已存在，将重命名为 {dst.name}")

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
        # 底片与照片同名不同扩展名，落到同一相对目录；避免覆盖已有文件
        dst = item.dst.with_suffix(raw.suffix)
        if dst.exists():
            dst = unique_dst(dst)
        raw_item = ExportItem(
            photo_id=item.photo_id,
            src=raw,
            dst=dst,
            rel_path=str(Path(item.rel_path).with_suffix(raw.suffix)),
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
# 回收站（Windows）
# ---------------------------------------------------------------------------
def move_to_recycle_bin(path: Path) -> bool:
    """把文件移入 Windows 回收站（可还原）。

    优先用 PowerShell 的 Microsoft.VisualBasic.FileIO.FileSystem.DeleteFile，
    它在 sendToRecycleBin=True 时是**可还原**的软删除，而非永久删除。
    失败时返回 False，调用方应保留原文件不动。
    """
    path = Path(path)
    if not path.exists():
        return True
    ps = (
        "Add-Type -AssemblyName Microsoft.VisualBasic; "
        f"[Microsoft.VisualBasic.FileIO.FileSystem]::DeleteFile("
        f"'{path}', 'OnlyErrorDialogs', 'SendToRecycleBin')"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
            capture_output=True, timeout=60,
        )
        return proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        # 兜底：直接移动到回收站目录
        return _fallback_recycle(path)


def _fallback_recycle(path: Path) -> bool:
    """兜底：移动到用户回收站目录（仍可手动还原）。"""
    try:
        drive = os.environ.get("SystemDrive", "C:")
        trash = Path(drive) / "$Recycle.Bin" / "SID" / "S-1-5-21-0-0-0-1001"
        if not trash.exists():
            trash = Path.home() / ".photocurator" / "trash"
        trash.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), str(trash / path.name))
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


def write_xmp_sidecar(dst: Path, rating: int, category: str | None,
                      labels: list[str], comment: str | None) -> Path:
    """在目标文件旁写 ``.xmp`` sidecar。"""
    xmp_path = dst.with_suffix(dst.suffix + ".xmp")
    all_labels = list(labels)
    if category:
        all_labels.insert(0, category)
    xmp_path.write_text(build_xmp(rating, category, all_labels, comment), encoding="utf-8")
    return xmp_path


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
    """
    result = ExportResult()
    target = plan.target_dir
    if target is None:
        raise ExportError("导出计划缺少目标目录")
    target.mkdir(parents=True, exist_ok=True)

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
                rating = int(max(0, min(5, round(item.total / 20))))
                labels = [r.split("（")[0] for r in item.reasons[:3]]
                write_xmp_sidecar(dst, rating, item.category, labels, item.comment)
                result.sidecars += 1

        except Exception as exc:
            result.failed += 1
            result.errors.append(f"{item.src.name}：{type(exc).__name__}: {exc}"[:300])

        if progress:
            progress(i, len(plan.items), item.src.name)

    # RAW 底片：始终复制（即使 mode='move' 也只复制底片，不移动原底片），
    # 不写 XMP、不计入照片复制数。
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
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(path)
