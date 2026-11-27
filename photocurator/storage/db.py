"""SQLite 持久化层。

职责：
- 缓存扫描结果（sha256 + mtime + 尺寸 → 路径/EXIF/pHash/缩略图），实现**二次扫描零重复计算**；
- 缓存各维度评分与大模型点评，缓存 key 含模型版本号，便于升级模型后自动失效；
- 存储人工覆写（保留/排除/改分类/改星级），优先级高于算法结果。

线程安全：FastAPI 会在线程池里跑扫描，用 ``threading.local`` 为每个线程各持一个连接，
配合 WAL 模式支持多线程并发读写。
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 5

# photos 表列（迁移重建时复用，务必与 _SCHEMA 保持一致）
_PHOTO_COLS = (
    "id", "path", "rel_path", "source_root", "size_bytes", "mtime", "sha256",
    "phash", "width", "height", "format", "taken_at", "camera", "iso", "aperture",
    "shutter", "focal_length", "orientation", "thumb_path", "decode_error",
    "meta_version", "scanned_at",
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- L0：文件元数据缓存
CREATE TABLE IF NOT EXISTS photos (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    path          TEXT NOT NULL UNIQUE,
    rel_path      TEXT NOT NULL,
    source_root   TEXT NOT NULL,
    size_bytes    INTEGER NOT NULL,
    mtime         REAL NOT NULL,
    sha256        TEXT NOT NULL,
    phash         TEXT,
    width         INTEGER,
    height        INTEGER,
    format        TEXT,
    taken_at      TEXT,
    camera        TEXT,
    iso           INTEGER,
    aperture      REAL,
    shutter       TEXT,
    focal_length  REAL,
    orientation   INTEGER DEFAULT 1,
    thumb_path    TEXT,
    decode_error  TEXT,
    meta_version  INTEGER NOT NULL DEFAULT 0,
    scanned_at    REAL NOT NULL,
    favorite      INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_photos_sha ON photos(sha256);
CREATE INDEX IF NOT EXISTS idx_photos_root ON photos(source_root);
-- 去重查询仍走这个复合索引，但不再是硬约束：同一文件在不同目录各存一条是合法的。
-- 注意：favorite 相关索引不能写在这里——旧库执行本脚本时该列尚未 ALTER 添加，
-- 会在迁移前触发 "no such column"。改由 _init_schema 在迁移完成后创建。
CREATE INDEX IF NOT EXISTS idx_photos_dedup ON photos(sha256, size_bytes, mtime);

-- L1/L2：各维度原始分（未经融合）
CREATE TABLE IF NOT EXISTS scores (
    photo_id   INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    metric     TEXT NOT NULL,
    raw_value  REAL,
    score_min  REAL,
    score_max  REAL,
    lower_better INTEGER DEFAULT 0,
    version    TEXT NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (photo_id, metric, version)
);

-- L2：分类结果
CREATE TABLE IF NOT EXISTS classifications (
    photo_id   INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    category   TEXT NOT NULL,
    confidence REAL NOT NULL,
    rank       INTEGER NOT NULL,
    version    TEXT NOT NULL,
    created_at REAL NOT NULL,
    PRIMARY KEY (photo_id, version, category)
);

-- L4：大模型点评（缓存 key 含 prompt 版本）
CREATE TABLE IF NOT EXISTS llm_reviews (
    photo_id     INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    model        TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    payload      TEXT NOT NULL,
    raw_response TEXT,
    prompt_tokens   INTEGER DEFAULT 0,
    completion_tokens INTEGER DEFAULT 0,
    created_at   REAL NOT NULL,
    PRIMARY KEY (photo_id, model, prompt_version)
);

-- 人工覆写（优先级最高）
CREATE TABLE IF NOT EXISTS overrides (
    photo_id   INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    decision   TEXT NOT NULL,          -- keep | exclude | unset
    category   TEXT,
    total_score REAL,
    note       TEXT,
    updated_at REAL NOT NULL
);

-- L3：融合后的总分与去重分组
CREATE TABLE IF NOT EXISTS assessments (
    photo_id   INTEGER PRIMARY KEY REFERENCES photos(id) ON DELETE CASCADE,
    total      REAL NOT NULL,
    dims       TEXT NOT NULL,          -- JSON: {technical, perceptual, composition, aesthetic}
    category   TEXT,
    group_id   TEXT,
    is_group_best INTEGER DEFAULT 0,
    reasons    TEXT,                   -- JSON 数组：扣分原因
    template_version TEXT NOT NULL,
    updated_at REAL NOT NULL
);

-- 连拍/相似分组
CREATE TABLE IF NOT EXISTS groups (
    group_id   TEXT PRIMARY KEY,
    size       INTEGER NOT NULL,
    kind       TEXT NOT NULL,          -- burst | similar
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS group_members (
    group_id TEXT NOT NULL REFERENCES groups(group_id) ON DELETE CASCADE,
    photo_id INTEGER NOT NULL REFERENCES photos(id) ON DELETE CASCADE,
    distance REAL,
    PRIMARY KEY (group_id, photo_id)
);
"""


class Database:
    """线程安全的 SQLite 封装（每线程一个连接）。"""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._write_lock = threading.RLock()
        self._init_schema()

    # -- 连接管理 -------------------------------------------------------
    @property
    def conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=30.0)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
            c.execute("PRAGMA foreign_keys=ON")
            c.execute("PRAGMA busy_timeout=30000")
            self._local.conn = c
        return c

    def close(self) -> None:
        c = getattr(self._local, "conn", None)
        if c is not None:
            try:
                # WAL 模式下必须先 checkpoint 再关闭，否则 -wal / -shm 文件
                # 会继续持有文件句柄，导致 Windows 上无法删除数据库文件。
                c.commit()
                c.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            except sqlite3.Error:
                pass
            try:
                c.close()
            except sqlite3.Error:
                pass
            self._local.conn = None

    def __enter__(self) -> "Database":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - 解释器退出时兜底
        try:
            self.close()
        except Exception:
            pass

    def _init_schema(self) -> None:
        with self._write_lock:
            self.conn.executescript(_SCHEMA)
            # 轻量迁移：旧库没有 meta_version 列时补上（默认 0，会触发重扫）
            cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(photos)")}
            if "meta_version" not in cols:
                self.conn.execute(
                    "ALTER TABLE photos ADD COLUMN meta_version INTEGER NOT NULL DEFAULT 0"
                )
            if "favorite" not in cols:
                self.conn.execute(
                    "ALTER TABLE photos ADD COLUMN favorite INTEGER NOT NULL DEFAULT 0"
                )
            self._drop_photo_sha_unique()
            self._repair_stale_photo_fk()
            # 迁移重建表会丢掉旧索引，统一补齐（favorite 列此时必定存在）
            for sql in (
                "CREATE INDEX IF NOT EXISTS idx_photos_sha ON photos(sha256)",
                "CREATE INDEX IF NOT EXISTS idx_photos_root ON photos(source_root)",
                "CREATE INDEX IF NOT EXISTS idx_photos_dedup ON photos(sha256, size_bytes, mtime)",
                "CREATE INDEX IF NOT EXISTS idx_photos_favorite ON photos(favorite)",
            ):
                self.conn.execute(sql)
            self.conn.execute(
                "INSERT INTO meta(key, value) VALUES('schema_version', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (str(SCHEMA_VERSION),),
            )
            self.conn.commit()

    def _drop_photo_sha_unique(self) -> None:
        """移除旧库的 UNIQUE(sha256,size_bytes,mtime) 硬约束（v5 迁移）。

        该约束与「同一文件同时存在于多个源目录」的真实用法冲突：扫描第二个
        目录时 upsert 会抛 UNIQUE constraint failed，导致整个任务失败。

        SQLite 不能直接删约束，这里用「建新表 → 拷数据 → 换名」：
        1) 新表先建为 ``photos_new``（独立名字，避免与旧表残留索引名冲突）；
        2) 关闭外键再 DROP 旧表——否则 CASCADE 会连带清空 scores/assessments
           等子表的数据；
        3) 改名回 photos，子表外键仍指向 photos，无需重建。
        """
        row = self.conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='photos'"
        ).fetchone()
        if not row or "UNIQUE (sha256, size_bytes, mtime)" not in row["sql"]:
            return

        cols = ", ".join(_PHOTO_COLS)
        conn = self.conn
        conn.commit()
        conn.execute("PRAGMA foreign_keys=OFF")
        try:
            conn.execute(
                """
                CREATE TABLE photos_new (
                    id            INTEGER PRIMARY KEY AUTOINCREMENT,
                    path          TEXT NOT NULL UNIQUE,
                    rel_path      TEXT NOT NULL,
                    source_root   TEXT NOT NULL,
                    size_bytes    INTEGER NOT NULL,
                    mtime         REAL NOT NULL,
                    sha256        TEXT NOT NULL,
                    phash         TEXT,
                    width         INTEGER,
                    height        INTEGER,
                    format        TEXT,
                    taken_at      TEXT,
                    camera        TEXT,
                    iso           INTEGER,
                    aperture      REAL,
                    shutter       TEXT,
                    focal_length  REAL,
                    orientation   INTEGER DEFAULT 1,
                    thumb_path    TEXT,
                    decode_error  TEXT,
                    meta_version  INTEGER NOT NULL DEFAULT 0,
                    scanned_at    REAL NOT NULL,
                    favorite      INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                f"INSERT INTO photos_new ({cols}) SELECT {cols} FROM photos"
            )
            conn.execute("DROP TABLE photos")
            conn.execute("ALTER TABLE photos_new RENAME TO photos")
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.execute("PRAGMA foreign_keys=ON")

    def _repair_stale_photo_fk(self) -> None:
        """修复指向已删除表名的外键（v5 迁移遗留）。

        SQLite 的 ``ALTER TABLE photos RENAME TO photos_old_unique`` 会**自动把
        子表的外键引用改写成 photos_old_unique**。等 photos_old_unique 被删掉后，
        scores/assessments 等表的外键就指向了一个不存在的表，写入时报
        ``no such table: main.photos_old_unique``。

        这里把这些子表重建一遍，把外键指回 photos。数据量小，直接全量拷贝。
        """
        stale = [
            r["name"] for r in self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' "
                "AND sql LIKE '%photos_old_unique%'"
            )
        ]
        if not stale:
            return

        conn = self.conn
        conn.commit()
        conn.execute("PRAGMA foreign_keys=OFF")
        try:
            for name in stale:
                row = conn.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (name,)
                ).fetchone()
                if row is None:
                    continue
                create_sql = row["sql"].replace(
                    'REFERENCES "photos_old_unique"(id)', "REFERENCES photos(id)"
                ).replace(
                    "REFERENCES photos_old_unique(id)", "REFERENCES photos(id)"
                )
                backup = f"{name}_fkfix"
                conn.execute(f"ALTER TABLE {name} RENAME TO {backup}")
                conn.execute(create_sql)
                cols = [
                    r["name"] for r in conn.execute(f"PRAGMA table_info({backup})")
                ]
                col_list = ", ".join(cols)
                conn.execute(
                    f"INSERT INTO {name} ({col_list}) SELECT {col_list} FROM {backup}"
                )
                conn.execute(f"DROP TABLE {backup}")
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.execute("PRAGMA foreign_keys=ON")

    # -- 通用辅助 -------------------------------------------------------
    @staticmethod
    def _with_retry(action):
        """短时重试 SQLite 的 locked/busy，避免多进程瞬时争用导致整个任务失败。"""
        for attempt in range(8):
            try:
                return action()
            except sqlite3.OperationalError as exc:
                msg = str(exc).lower()
                if ("locked" not in msg and "busy" not in msg) or attempt == 7:
                    raise
                time.sleep(0.1 * (attempt + 1))

    def execute(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        def _action() -> sqlite3.Cursor:
            with self._write_lock:
                cur = self.conn.execute(sql, tuple(params))
                self.conn.commit()
                return cur
        return self._with_retry(_action)

    def executemany(self, sql: str, seq: Iterable[Iterable[Any]]) -> None:
        def _action() -> None:
            with self._write_lock:
                self.conn.executemany(sql, [tuple(r) for r in seq])
                self.conn.commit()
        self._with_retry(_action)

    def query(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        return self._with_retry(
            lambda: list(self.conn.execute(sql, tuple(params)).fetchall())
        )

    def query_one(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Row | None:
        return self.conn.execute(sql, tuple(params)).fetchone()

    def scalar(self, sql: str, params: Iterable[Any] = ()) -> Any:
        row = self.query_one(sql, params)
        return row[0] if row is not None else None

    def iter(self, sql: str, params: Iterable[Any] = ()) -> Iterator[sqlite3.Row]:
        cur = self.conn.execute(sql, tuple(params))
        while True:
            rows = cur.fetchmany(200)
            if not rows:
                break
            yield from rows

    # -- 业务方法 -------------------------------------------------------
    def upsert_photo(self, rec: dict[str, Any]) -> int:
        """写入/更新一条照片记录，返回 photo_id。"""
        cols = [
            "path", "rel_path", "source_root", "size_bytes", "mtime", "sha256",
            "phash", "width", "height", "format", "taken_at", "camera", "iso",
            "aperture", "shutter", "focal_length", "orientation", "thumb_path",
            "decode_error", "meta_version", "scanned_at",
        ]
        data = {c: rec.get(c) for c in cols}
        # scanned_at 为入库时间戳，调用方不必关心
        if data.get("scanned_at") is None:
            data["scanned_at"] = time.time()
        if data.get("meta_version") is None:
            data["meta_version"] = 0
        placeholders = ", ".join(f":{c}" for c in cols)
        updates = ", ".join(f"{c}=excluded.{c}" for c in cols if c not in ("path",))
        def _action() -> int:
            with self._write_lock:
                cur = self.conn.execute(
                    f"INSERT INTO photos ({', '.join(cols)}) VALUES ({placeholders}) "
                    f"ON CONFLICT(path) DO UPDATE SET {updates}",
                    data,
                )
                self.conn.commit()
                if cur.lastrowid:
                    row = self.conn.execute(
                        "SELECT id FROM photos WHERE path=?", (rec["path"],)
                    ).fetchone()
                    return int(row["id"])
                return int(cur.lastrowid or 0)
        return self._with_retry(_action)

    def set_favorite(self, photo_id: int, value: bool) -> None:
        """设置/取消收藏（布尔值直接落库，幂等）。"""
        self.execute(
            "UPDATE photos SET favorite=? WHERE id=?",
            (1 if value else 0, photo_id),
        )

    def toggle_favorite(self, photo_id: int) -> bool:
        """翻转收藏状态，返回翻转后的值（True=已收藏）。"""
        self.execute(
            "UPDATE photos SET favorite=CASE WHEN favorite=1 THEN 0 ELSE 1 END WHERE id=?",
            (photo_id,),
        )
        row = self.query_one("SELECT favorite FROM photos WHERE id=?", (photo_id,))
        return bool(row["favorite"]) if row else False

    def set_score(
        self, photo_id: int, metric: str, raw: float | None,
        score_min: float | None = None, score_max: float | None = None,
        lower_better: bool = False, version: str = "v1",
    ) -> None:
        self.execute(
            "INSERT INTO scores(photo_id, metric, raw_value, score_min, score_max, lower_better, version, created_at) "
            "VALUES(?,?,?,?,?,?,?,strftime('%s','now')) "
            "ON CONFLICT(photo_id, metric, version) DO UPDATE SET "
            "raw_value=excluded.raw_value, score_min=excluded.score_min, "
            "score_max=excluded.score_max, lower_better=excluded.lower_better, "
            "created_at=excluded.created_at",
            (photo_id, metric, raw, score_min, score_max, int(lower_better), version),
        )

    def get_scores(self, photo_id: int, version: str | None = None) -> dict[str, sqlite3.Row]:
        if version:
            rows = self.query("SELECT * FROM scores WHERE photo_id=? AND version=?", (photo_id, version))
        else:
            rows = self.query("SELECT * FROM scores WHERE photo_id=?", (photo_id,))
        return {r["metric"]: r for r in rows}

    def set_classification(
        self, photo_id: int, categories: list[tuple[str, float]], version: str = "v1"
    ) -> None:
        def _action() -> None:
            with self._write_lock:
                self.conn.execute(
                    "DELETE FROM classifications WHERE photo_id=? AND version=?", (photo_id, version)
                )
                self.conn.executemany(
                    "INSERT INTO classifications(photo_id, category, confidence, rank, version, created_at) "
                    "VALUES(?,?,?,?,?,strftime('%s','now'))",
                    [(photo_id, c, conf, i, version) for i, (c, conf) in enumerate(categories)],
                )
                self.conn.commit()
        self._with_retry(_action)

    def get_classification(self, photo_id: int, version: str | None = None) -> list[sqlite3.Row]:
        if version:
            return self.query(
                "SELECT * FROM classifications WHERE photo_id=? AND version=? ORDER BY rank",
                (photo_id, version),
            )
        return self.query(
            "SELECT * FROM classifications WHERE photo_id=? ORDER BY rank, version DESC", (photo_id,)
        )

    def set_override(self, photo_id: int, decision: str = "unset", category: str | None = None,
                     total_score: float | None = None, note: str | None = None) -> None:
        self.execute(
            "INSERT INTO overrides(photo_id, decision, category, total_score, note, updated_at) "
            "VALUES(?,?,?,?,?,strftime('%s','now')) "
            "ON CONFLICT(photo_id) DO UPDATE SET decision=excluded.decision, "
            "category=excluded.category, total_score=excluded.total_score, "
            "note=excluded.note, updated_at=excluded.updated_at",
            (photo_id, decision, category, total_score, note),
        )

    def get_override(self, photo_id: int) -> sqlite3.Row | None:
        return self.query_one("SELECT * FROM overrides WHERE photo_id=?", (photo_id,))

    def set_assessment(self, photo_id: int, total: float, dims: dict[str, float],
                       category: str | None, group_id: str | None, is_group_best: bool | None,
                       reasons: list[str], template_version: str) -> None:
        """写入融合结果。

        ``is_group_best`` 语义：
        - ``None``  → 该照片**不属于任何相似组**（不是「组内非最优」）；
        - ``True``  → 组内最优；
        - ``False`` → 组内非最优。

        这三态必须区分：把「未分组」写成 False 会让导出与点评逻辑
        把未分组照片误当作组内次优而过滤掉。
        """
        self.execute(
            "INSERT INTO assessments(photo_id, total, dims, category, group_id, is_group_best, "
            "reasons, template_version, updated_at) VALUES(?,?,?,?,?,?,?,?,strftime('%s','now')) "
            "ON CONFLICT(photo_id) DO UPDATE SET total=excluded.total, dims=excluded.dims, "
            "category=excluded.category, group_id=excluded.group_id, "
            "is_group_best=excluded.is_group_best, reasons=excluded.reasons, "
            "template_version=excluded.template_version, updated_at=excluded.updated_at",
            (photo_id, total, json.dumps(dims, ensure_ascii=False), category, group_id,
             None if is_group_best is None else int(is_group_best),
             json.dumps(reasons, ensure_ascii=False), template_version),
        )

    def get_assessments(self) -> dict[int, sqlite3.Row]:
        return {r["photo_id"]: r for r in self.query("SELECT * FROM assessments")}

    def get_llm_review(self, photo_id: int, model: str, prompt_version: str) -> sqlite3.Row | None:
        return self.query_one(
            "SELECT * FROM llm_reviews WHERE photo_id=? AND model=? AND prompt_version=?",
            (photo_id, model, prompt_version),
        )

    def set_llm_review(self, photo_id: int, model: str, prompt_version: str, payload: dict[str, Any],
                       raw_response: str | None, prompt_tokens: int, completion_tokens: int) -> None:
        self.execute(
            "INSERT INTO llm_reviews(photo_id, model, prompt_version, payload, raw_response, "
            "prompt_tokens, completion_tokens, created_at) "
            "VALUES(?,?,?,?,?,?,?,strftime('%s','now')) "
            "ON CONFLICT(photo_id, model, prompt_version) DO UPDATE SET payload=excluded.payload, "
            "raw_response=excluded.raw_response, prompt_tokens=excluded.prompt_tokens, "
            "completion_tokens=excluded.completion_tokens, created_at=excluded.created_at",
            (photo_id, model, prompt_version, json.dumps(payload, ensure_ascii=False),
             raw_response, prompt_tokens, completion_tokens),
        )

    def llm_token_totals(self) -> tuple[int, int]:
        row = self.query_one(
            "SELECT COALESCE(SUM(prompt_tokens),0), COALESCE(SUM(completion_tokens),0) FROM llm_reviews"
        )
        return (int(row[0]), int(row[1])) if row else (0, 0)

    def stats(self) -> dict[str, int]:
        return {
            "photos": int(self.scalar("SELECT COUNT(*) FROM photos") or 0),
            "scored": int(self.scalar("SELECT COUNT(DISTINCT photo_id) FROM scores") or 0),
            "classified": int(self.scalar("SELECT COUNT(DISTINCT photo_id) FROM classifications") or 0),
            "llm_reviews": int(self.scalar("SELECT COUNT(*) FROM llm_reviews") or 0),
            "groups": int(self.scalar("SELECT COUNT(*) FROM groups") or 0),
        }
