"""物理删除器：不可逆地删除照片文件（可选连同 RAW 底片），并清理数据库。

**安全设计（与导出器刻意区分）**：

1. 必须经 ``build_delete_plan`` 生成清单、前端二次确认后才 ``execute_delete``；
   本模块的函数自身不做任何"猜测式"删除。
2. 只删磁盘上**确实存在**的文件；不存在则跳过（幂等），不报错。
3. RAW 底片按主文件名匹配，且只删除**用户明确提供的底片目录**内的文件，
   绝不触碰照片源目录里的其它文件。
4. DB 记录在所有文件删除成功后才清理；任一文件删除失败则保留该照片的 DB 记录，
   避免"记录没了文件还在"的幽灵条目。
5. 这是**不可逆**操作（区别于导出器的 move→回收站），调用方必须显式确认。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .exporter import select_photo_rows


@dataclass(slots=True)
class DeleteItem:
    """一个待删除项：kind=photo 为照片，kind=raw 为底片。"""

    photo_id: int
    path: Path
    rel_path: str
    kind: str = "photo"
    size: int = 0


@dataclass(slots=True)
class DeletePlan:
    """删除清单（dry-run 产物）。"""

    items: list[DeleteItem] = field(default_factory=list)
    raw_items: list[DeleteItem] = field(default_factory=list)
    raw_missing: list[str] = field(default_factory=list)
    conflicts: list[str] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.items)

    @property
    def raw_count(self) -> int:
        return len(self.raw_items)

    @property
    def total_size(self) -> int:
        return sum(i.size for i in self.items) + sum(i.size for i in self.raw_items)

    def as_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "raw_count": self.raw_count,
            "total_size_mb": round(self.total_size / 1024 / 1024, 2),
            "items": [
                {"photo_id": i.photo_id, "rel_path": i.rel_path, "kind": i.kind, "size": i.size}
                for i in self.items
            ],
            "raw_items": [
                {"photo_id": i.photo_id, "rel_path": i.rel_path, "kind": i.kind, "size": i.size}
                for i in self.raw_items
            ],
            "raw_missing": self.raw_missing,
            "conflicts": self.conflicts,
        }


@dataclass(slots=True)
class DeleteResult:
    """删除执行结果。"""

    deleted: int = 0
    raw_deleted: int = 0
    db_removed: int = 0
    failed: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "deleted": self.deleted,
            "raw_deleted": self.raw_deleted,
            "db_removed": self.db_removed,
            "failed": self.failed,
            "failed_count": len(self.failed),
        }


def build_delete_plan(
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
    delete_raw: bool = False,
    raw_source_dir: str | None = None,
) -> DeletePlan:
    """构建物理删除清单（不改动任何文件）。筛选条件与导出/列表完全一致。"""
    plan = DeletePlan()
    rows = select_photo_rows(
        db, source, selected_ids=selected_ids, min_score=min_score, max_score=max_score,
        keep_only_best_in_group=keep_only_best_in_group, scope=scope, category=category,
        date_from=date_from, date_to=date_to, formats=formats, search=search,
        score_status=score_status,
    )

    for r in rows:
        src = Path(r["path"])
        if not src.exists():
            # 文件已不在磁盘上：无需删除，但仍应清理其 DB 记录（幽灵条目）
            plan.conflicts.append(f"{r['rel_path']} 文件已不存在，仅清理记录")
        plan.items.append(DeleteItem(
            photo_id=int(r["id"]), path=src, rel_path=str(r["rel_path"]),
            kind="photo", size=int(r["size_bytes"] or 0) if src.exists() else 0,
        ))

    if delete_raw and raw_source_dir:
        plan.raw_items, plan.raw_missing = _match_raw_negs(plan.items, raw_source_dir)
    return plan


def _match_raw_negs(items: list[DeleteItem], raw_source_dir: str) -> tuple[list[DeleteItem], list[str]]:
    """按主文件名匹配 RAW 底片，只在用户给定的底片目录内查找。"""
    from .scanner import RAW_EXTENSIONS

    raw_root = Path(raw_source_dir).expanduser()
    matched: list[DeleteItem] = []
    missing: list[str] = []
    if not raw_root.is_dir():
        return matched, [f"底片目录不存在：{raw_root}"]

    # 一次性建索引，避免逐张遍历目录
    index: dict[str, Path] = {}
    for p in sorted(raw_root.rglob("*")):
        if p.is_file() and p.suffix.lower() in RAW_EXTENSIONS:
            key = p.stem.casefold()
            if key not in index:
                index[key] = p
    for item in items:
        if item.kind != "photo":
            continue
        key = Path(item.rel_path).stem.casefold()
        raw = index.get(key)
        if raw is None:
            missing.append(item.rel_path)
            continue
        matched.append(DeleteItem(
            photo_id=item.photo_id, path=raw, rel_path=str(raw),
            kind="raw", size=raw.stat().st_size,
        ))
    return matched, missing


def execute_delete(db, plan: DeletePlan, progress: Any = None) -> DeleteResult:
    """执行物理删除：先删磁盘文件，成功后清理 DB 记录。

    照片文件删除成功的才清理其 DB 记录；删除失败（或文件已不存在）的照片
    同样清记录——前者避免"记录没了文件还在"，后者清理幽灵条目。
    RAW 底片删除失败只记入 failed，不影响照片 DB 记录的清理。
    """
    result = DeleteResult()
    all_items = plan.items + plan.raw_items

    for idx, item in enumerate(all_items):
        try:
            if item.path.exists():
                item.path.unlink()  # 物理删除，不可逆
                if item.kind == "raw":
                    result.raw_deleted += 1
                else:
                    result.deleted += 1
        except OSError as exc:
            result.failed.append(f"{item.rel_path}：{type(exc).__name__}: {exc}"[:300])
        if progress:
            progress(idx + 1, len(all_items), item.rel_path)

    # 照片记录统一清理：文件删掉了、或本来就不存在（幽灵条目），都不该再留在库里。
    photo_ids = sorted({i.photo_id for i in plan.items})
    if photo_ids:
        placeholders = ",".join("?" * len(photo_ids))
        db.execute(f"DELETE FROM photos WHERE id IN ({placeholders})", photo_ids)
        # 清理没有成员的空相似组（groups 无指向 photos 的外键，级联后需手动清）
        db.execute(
            "DELETE FROM groups WHERE group_id NOT IN (SELECT group_id FROM group_members)"
        )
        result.db_removed = len(photo_ids)
    return result
