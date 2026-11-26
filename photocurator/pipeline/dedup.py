"""连拍 / 相似照片分组去重。

借鉴 best-photo-picker 与 Facet 的核心做法：**连拍组内只保留一张最优**。
否则「筛出 200 张里有 150 张是同一瞬间」，筛选就失去意义。

算法：
1. pHash 汉明距离 ≤ 阈值 → 视为同一瞬间（连拍组）；
2. 可选叠加拍摄时间窗口（默认 120 秒），避免把不同次拍摄的不同时刻误并；
3. 优先级高的（距离更小、时间更近）作为簇的代表，组内按总分选最优。
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import imagehash

#: pHash 汉明距离阈值（0~64），越小越严格
DEFAULT_PHASH_DISTANCE = 6
#: 连拍时间窗口（秒）
DEFAULT_TIME_WINDOW = 120.0


@dataclass(slots=True)
class PhotoRef:
    """参与分组的照片引用（避免在内存里塞完整图像）。"""

    photo_id: int
    path: str
    phash: str | None
    taken_at: str | None = None
    timestamp: float | None = None   # 拍摄时间（epoch 秒）
    total_score: float = 0.0
    clip_embedding: list[float] | None = None


@dataclass(slots=True)
class SimilarGroup:
    """一个相似组。"""

    group_id: str
    members: list[int] = field(default_factory=list)
    best_id: int | None = None
    kind: str = "burst"

    def as_dict(self) -> dict[str, object]:
        return {
            "group_id": self.group_id,
            "members": self.members,
            "best_id": self.best_id,
            "kind": self.kind,
            "size": len(self.members),
        }


def parse_exif_datetime(value: str | None) -> float | None:
    """解析 EXIF ``DateTimeOriginal``（形如 ``2026:11:26 12:30:40``）→ epoch 秒。"""
    if not value:
        return None
    for fmt in ("%Y:%m:%d %H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return time.mktime(time.strptime(value, fmt))
        except (ValueError, TypeError):
            continue
    return None


def _hash_from_str(phash: str) -> imagehash.ImageHash | None:
    if not phash:
        return None
    try:
        return imagehash.hex_to_hash(phash)
    except (ValueError, TypeError):
        return None


def group_similar(
    photos: Sequence[PhotoRef],
    phash_distance: int = DEFAULT_PHASH_DISTANCE,
    time_window: float = DEFAULT_TIME_WINDOW,
    clip_similarity: float = 0.97,
) -> list[SimilarGroup]:
    """把相似照片聚成组。

    使用**贪心单链聚类**：按时间排序后，与已有簇的最近成员比较，
    距离足够近就并入（Union-Find 风格），避免链式误并。
    """
    valid = [p for p in photos if p.phash]
    if not valid:
        return []

    # 有拍摄时间的排前面，时间相近的优先比较
    valid.sort(key=lambda p: (p.timestamp if p.timestamp is not None else float("inf"), p.photo_id))

    clusters: list[list[PhotoRef]] = []
    cluster_hashes: list[list[imagehash.ImageHash]] = []

    for photo in valid:
        h = _hash_from_str(photo.phash)
        if h is None:
            continue
        placed = False
        for ci, (members, hashes) in enumerate(zip(clusters, cluster_hashes, strict=False)):
            # 时间窗口检查
            if photo.timestamp is not None and members[0].timestamp is not None:
                if abs(photo.timestamp - members[0].timestamp) > time_window:
                    continue
            # pHash 距离检查（与簇内任一成员足够近即可）
            dist = min(int(h - mh) for mh in hashes)
            if dist > phash_distance:
                continue
            # CLIP 语义相似度检查（如果双方都有 embedding）
            if photo.clip_embedding is not None:
                ok = False
                for m in members:
                    if m.clip_embedding is None:
                        ok = True
                        break
                    if cosine(photo.clip_embedding, m.clip_embedding) >= clip_similarity:
                        ok = True
                        break
                if not ok:
                    continue
            members.append(photo)
            hashes.append(h)
            placed = True
            break
        if not placed:
            clusters.append([photo])
            cluster_hashes.append([h])

    groups: list[SimilarGroup] = []
    for idx, members in enumerate(clusters):
        if len(members) < 2:
            continue
        gid = f"G-{idx:03d}"
        best = max(members, key=lambda p: p.total_score)
        groups.append(SimilarGroup(
            group_id=gid,
            members=[p.photo_id for p in members],
            best_id=best.photo_id,
            kind="burst",
        ))
    return groups


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """余弦相似度。"""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return dot / (na * nb)


def persist_groups(db, groups: Iterable[SimilarGroup]) -> None:
    """把分组写入数据库（先清空旧分组）。"""
    with db._write_lock:  # noqa: SLF001 - 内部存储层
        db.conn.execute("DELETE FROM group_members")
        db.conn.execute("DELETE FROM groups")
        for g in groups:
            db.conn.execute(
                "INSERT INTO groups(group_id, size, kind, created_at) VALUES(?,?,?,strftime('%s','now'))",
                (g.group_id, len(g.members), g.kind),
            )
            db.conn.executemany(
                "INSERT INTO group_members(group_id, photo_id) VALUES(?,?)",
                [(g.group_id, mid) for mid in g.members],
            )
        db.conn.commit()
