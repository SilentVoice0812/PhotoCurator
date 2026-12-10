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
from contextlib import contextmanager
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 6

#: 哨兵：区分「调用方没传这个溯源列」与「显式传 None 要写 NULL」
_UNSET = object()

#: 评分状态筛选的可选值（列表 / 批量点评 / 导出 / 删除共用）
SCORE_STATUS_VALUES = ("unscored", "local", "ai")


def score_status_sql(status: str | None, alias: str = "a") -> tuple[str, list[Any]]:
    """把评分状态筛选值转换成 SQL 条件片段与参数。

    语义：
    - ``unscored``：尚无融合评分（assessments.total IS NULL），含扫描后未评分的照片；
    - ``local``   ：只有本地算法评分（score_source 为 local 或历史空值）；
    - ``ai``      ：经过大模型融合评分（score_source = llm_blend）。

    历史数据的 score_source 可能为空（列是后加的），因此 local 分支用 COALESCE 兜底，
    避免老库里「已本地评分」的照片在筛选中消失。
    """
    if status not in SCORE_STATUS_VALUES:
        return "", []
    if status == "unscored":
        return f"{alias}.total IS NULL", []
    if status == "ai":
        return f"{alias}.total IS NOT NULL AND {alias}.score_source = ?", ["llm_blend"]
    # 已本地评分：必须有分数，且来源不是 llm_blend。
    # 注意不能只写 COALESCE(source,'local')='local'——未评分照片 LEFT JOIN 后
    # source 为 NULL，会被 COALESCE 兜成 local 而误命中，所以必须先排除 total IS NULL。
    return (
        f"{alias}.total IS NOT NULL AND "
        f"COALESCE({alias}.score_source, 'local') = 'local'",
        [],
    )

def _file_exists(path: str | None) -> int:
    """SQL 自定义函数：原图是否仍存在于磁盘上。

    注册为 ``file_exists(path)``，让「原图是否缺失」能直接进 SQL 的
    WHERE / COUNT / 子查询，列表总数、分组数量与筛选条件用同一口径，
    不会出现「角标写 2 张、点开只有 1 张」的不一致。
    """
    if not path:
        return 0
    try:
        return 1 if Path(path).exists() else 0
    except OSError:
        return 0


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

-- 「重新评分」的备份表：重算前把旧结果存这里，重算成功才丢弃；
-- 中途失败则回滚，保证用户的评分不会凭空消失。
CREATE TABLE IF NOT EXISTS scores_archive (
    source_root TEXT NOT NULL,
    photo_id   INTEGER NOT NULL,
    metric     TEXT NOT NULL,
    raw_value  REAL,
    score_min  REAL,
    score_max  REAL,
    lower_better INTEGER DEFAULT 0,
    version    TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_scores_archive ON scores_archive(source_root, photo_id);

CREATE TABLE IF NOT EXISTS classifications_archive (
    source_root TEXT NOT NULL,
    photo_id   INTEGER NOT NULL,
    category   TEXT NOT NULL,
    confidence REAL NOT NULL,
    rank       INTEGER NOT NULL,
    version    TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_classifications_archive ON classifications_archive(source_root, photo_id);

CREATE TABLE IF NOT EXISTS assessments_archive (
    source_root TEXT NOT NULL,
    photo_id   INTEGER NOT NULL,
    total      REAL NOT NULL,
    dims       TEXT NOT NULL,
    category   TEXT,
    group_id   TEXT,
    is_group_best INTEGER,
    reasons    TEXT,
    template_version TEXT NOT NULL,
    local_dims TEXT,
    local_total REAL,
    llm_dims   TEXT,
    llm_total  REAL,
    score_source TEXT,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_assessments_archive ON assessments_archive(source_root, photo_id);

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
-- 「最近一次点评」按 created_at 取最新，单列索引让 ORDER BY ... LIMIT 1 走索引
CREATE INDEX IF NOT EXISTS idx_llm_reviews_latest ON llm_reviews(photo_id, created_at DESC);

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
    -- v6：本地/大模型各自分数与融合来源，便于调整权重时重复融合而不丢失原始分
    local_dims   TEXT,                 -- JSON：本地算法四维（0~1）
    local_total  REAL,                 -- 本地算法总分（0~100）
    llm_dims     TEXT,                 -- JSON：大模型四维（0~100）
    llm_total    REAL,                 -- 大模型按类别权重算出的总分（0~100）
    score_source TEXT DEFAULT 'local', -- local | llm_blend
    updated_at REAL NOT NULL
);
-- 列表默认按 total 排序、筛选按 total 区间，没有索引时是全表扫描 + 临时排序
CREATE INDEX IF NOT EXISTS idx_assessments_total ON assessments(total);
-- 「组内最优」刷新与按组查询都按 group_id 过滤
CREATE INDEX IF NOT EXISTS idx_assessments_group ON assessments(group_id);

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
            # 自定义函数：判断原图是否仍在磁盘上。
            # 注册成 SQL 函数而不是在 Python 里过滤，是为了让「原图是否缺失」
            # 这个条件能直接进 WHERE / COUNT，让分组数量、总数统计与列表口径一致。
            c.create_function("file_exists", 1, _file_exists, deterministic=True)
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
            # v6：评分溯源列。旧库先把当前分数当作「本地分」，后续调权重时
            # 才有稳定的融合基准，不会把已混合的结果再次当本地分叠加。
            acols = {r["name"] for r in self.conn.execute("PRAGMA table_info(assessments)")}
            for sql in (
                "ALTER TABLE assessments ADD COLUMN local_dims TEXT",
                "ALTER TABLE assessments ADD COLUMN local_total REAL",
                "ALTER TABLE assessments ADD COLUMN llm_dims TEXT",
                "ALTER TABLE assessments ADD COLUMN llm_total REAL",
                "ALTER TABLE assessments ADD COLUMN score_source TEXT DEFAULT 'local'",
            ):
                col = sql.split("ADD COLUMN ")[1].split()[0]
                if col not in acols:
                    self.conn.execute(sql)
            self.conn.execute(
                "UPDATE assessments SET local_dims=dims, local_total=total, "
                "score_source='local' WHERE local_dims IS NULL OR local_total IS NULL"
            )
            # v6：旧库里的相机字段是「厂商全称 + 型号」，就地收敛为简洁型号。
            from ..pipeline.scanner import clean_camera_model
            for row in self.conn.execute(
                "SELECT id, camera FROM photos WHERE camera IS NOT NULL AND camera != ''"
            ).fetchall():
                cleaned = clean_camera_model(row["camera"])
                if cleaned and cleaned != row["camera"]:
                    self.conn.execute(
                        "UPDATE photos SET camera=? WHERE id=?", (cleaned, row["id"])
                    )
            self._drop_photo_sha_unique()
            self._repair_stale_photo_fk()
            # 迁移重建表会丢掉旧索引，统一补齐（favorite 列此时必定存在）
            for sql in (
                "CREATE INDEX IF NOT EXISTS idx_photos_sha ON photos(sha256)",
                "CREATE INDEX IF NOT EXISTS idx_photos_root ON photos(source_root)",
                "CREATE INDEX IF NOT EXISTS idx_photos_dedup ON photos(sha256, size_bytes, mtime)",
                "CREATE INDEX IF NOT EXISTS idx_photos_favorite ON photos(favorite)",
                # 拍摄日期筛选用的是 REPLACE(SUBSTR(taken_at,1,10),':','-')，
                # 普通 taken_at 索引对它无效；建同表达式的索引后筛选才能走索引。
                "CREATE INDEX IF NOT EXISTS idx_photos_taken_date "
                "ON photos(REPLACE(SUBSTR(taken_at,1,10), ':', '-'))",
                # 评分排序 / 分组 / 最近点评（assessments、llm_reviews 不参与重建，
                # 但旧库可能没有这几条索引，统一补齐）
                "CREATE INDEX IF NOT EXISTS idx_assessments_total ON assessments(total)",
                "CREATE INDEX IF NOT EXISTS idx_assessments_group ON assessments(group_id)",
                "CREATE INDEX IF NOT EXISTS idx_llm_reviews_latest "
                "ON llm_reviews(photo_id, created_at DESC)",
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
    @property
    def _in_tx(self) -> bool:
        return int(getattr(self._local, "tx_depth", 0)) > 0

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """把一串写入合并成一次提交。

        SQLite 每条语句单独 commit 都要付一次 WAL 落盘代价，评分流程里一张照片
        十几条写入、逐条提交比合并提交慢一个数量级。调用方用这个上下文把
        「一张照片」或「一批照片」的写入包起来即可。

        - 可嵌套：只有最外层退出时才 commit / rollback；
        - 事务期间持有写锁（RLock，同线程可重入），其它线程的写入会等待；
          读走 WAL 快照，不受影响；
        - 异常时回滚并把异常继续抛出，调用方语义不变。
        """
        depth = int(getattr(self._local, "tx_depth", 0))
        if depth == 0:
            self._write_lock.acquire()
        self._local.tx_depth = depth + 1
        try:
            yield
        except BaseException:
            self._local.tx_depth = depth
            if depth == 0:
                try:
                    self.conn.rollback()
                finally:
                    self._write_lock.release()
            raise
        else:
            self._local.tx_depth = depth
            if depth == 0:
                try:
                    self.conn.commit()
                finally:
                    self._write_lock.release()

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
                # 事务内不单独提交，由最外层 transaction() 统一落盘
                if not self._in_tx:
                    self.conn.commit()
                return cur
        return self._with_retry(_action)

    def executemany(self, sql: str, seq: Iterable[Iterable[Any]]) -> None:
        def _action() -> None:
            with self._write_lock:
                self.conn.executemany(sql, [tuple(r) for r in seq])
                if not self._in_tx:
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

    # -- 批量读写（评分/融合阶段用，避免逐张 N+1 查询与逐条提交）-------------
    @staticmethod
    def _chunks(items: list[int], size: int = 500) -> Iterator[list[int]]:
        """按 SQLite 变量上限分批（IN 子句参数过多会直接报错）。"""
        for i in range(0, len(items), size):
            yield items[i:i + size]

    def set_scores_bulk(self, rows: Iterable[tuple[Any, ...]]) -> None:
        """批量写入 L1/L2 指标。

        每行：``(photo_id, metric, raw, score_min, score_max, lower_better, version)``，
        语义与 ``set_score`` 完全一致（同一主键覆盖），只是合并成一次 executemany。
        """
        payload = [tuple(r) for r in rows]
        if not payload:
            return
        self.executemany(
            "INSERT INTO scores(photo_id, metric, raw_value, score_min, score_max, lower_better, version, created_at) "
            "VALUES(?,?,?,?,?,?,?,strftime('%s','now')) "
            "ON CONFLICT(photo_id, metric, version) DO UPDATE SET "
            "raw_value=excluded.raw_value, score_min=excluded.score_min, "
            "score_max=excluded.score_max, lower_better=excluded.lower_better, "
            "created_at=excluded.created_at",
            payload,
        )

    def get_scores_bulk(
        self, photo_ids: Iterable[int], metrics: Iterable[str] | None = None,
        version: str | None = None, latest: bool = True,
    ) -> dict[int, dict[str, sqlite3.Row]]:
        """一次取多张照片的指标，避免 ``photo × metric`` 的 N+1 查询。

        ``latest=True`` 时同一 ``(photo_id, metric)`` 只保留 version 最大的一条
        （等价于旧实现里的 ``ORDER BY version DESC LIMIT 1``）；
        ``version`` 给定则只取该版本。
        """
        ids = [int(i) for i in photo_ids]
        if not ids:
            return {}
        metric_list = [str(m) for m in metrics] if metrics else []
        out: dict[int, dict[str, sqlite3.Row]] = {}
        for chunk in self._chunks(ids):
            ph = ",".join("?" for _ in chunk)
            params: list[Any] = list(chunk)
            # 只取用得到的列：SELECT * 会把 created_at 等一起读进内存，
            # 大库（几万张）时光是这些多余字段就很可观。
            sql = (
                "SELECT photo_id, metric, raw_value, score_min, score_max, lower_better, version "
                f"FROM scores WHERE photo_id IN ({ph})"
            )
            if metric_list:
                sql += f" AND metric IN ({','.join('?' for _ in metric_list)})"
                params.extend(metric_list)
            if version:
                sql += " AND version = ?"
                params.append(version)
            if latest:
                sql += " ORDER BY photo_id, metric, version DESC"
            for row in self.query(sql, params):
                bucket = out.setdefault(int(row["photo_id"]), {})
                # latest 模式下已按 version DESC 排序，先到先得不覆盖即为最新版
                if latest and row["metric"] in bucket:
                    continue
                bucket[row["metric"]] = row
        return out

    def get_classifications_bulk(
        self, photo_ids: Iterable[int], version: str | None = None,
    ) -> dict[int, list[sqlite3.Row]]:
        """一次取多张照片的分类结果（按 rank 升序，语义同 ``get_classification``）。"""
        ids = [int(i) for i in photo_ids]
        if not ids:
            return {}
        out: dict[int, list[sqlite3.Row]] = {}
        for chunk in self._chunks(ids):
            ph = ",".join("?" for _ in chunk)
            params: list[Any] = list(chunk)
            sql = f"SELECT * FROM classifications WHERE photo_id IN ({ph})"
            if version:
                sql += " AND version = ?"
                params.append(version)
            sql += " ORDER BY photo_id, rank"
            for row in self.query(sql, params):
                out.setdefault(int(row["photo_id"]), []).append(row)
        return out

    def get_overrides_bulk(self, photo_ids: Iterable[int]) -> dict[int, sqlite3.Row]:
        """一次取多张照片的人工覆写。"""
        ids = [int(i) for i in photo_ids]
        if not ids:
            return {}
        out: dict[int, sqlite3.Row] = {}
        for chunk in self._chunks(ids):
            ph = ",".join("?" for _ in chunk)
            for row in self.query(f"SELECT * FROM overrides WHERE photo_id IN ({ph})", chunk):
                out[int(row["photo_id"])] = row
        return out

    def latest_llm_reviews_bulk(self, photo_ids: Iterable[int]) -> dict[int, sqlite3.Row]:
        """一次取多张照片「最近一次」大模型点评（不限模型/Prompt 版本）。"""
        ids = [int(i) for i in photo_ids]
        if not ids:
            return {}
        out: dict[int, sqlite3.Row] = {}
        for chunk in self._chunks(ids):
            ph = ",".join("?" for _ in chunk)
            rows = self.query(
                f"""
                SELECT r.* FROM llm_reviews r
                JOIN (
                    SELECT photo_id, MAX(created_at) AS newest
                    FROM llm_reviews WHERE photo_id IN ({ph}) GROUP BY photo_id
                ) t ON t.photo_id = r.photo_id AND t.newest = r.created_at
                ORDER BY r.photo_id, r.rowid DESC
                """,
                chunk,
            )
            for row in rows:
                # created_at 只到秒，同一秒写了两条时按 rowid 倒序取后写入的那条，
                # 与 latest_llm_review() 的 ORDER BY 保持一致。
                out.setdefault(int(row["photo_id"]), row)
        return out

    def set_assessment_group_flags(self, items: Iterable[tuple[str | None, int | None, int]]) -> None:
        """只更新分组字段，不重写 dims/reasons 等大 JSON。

        每行：``(group_id, is_group_best, photo_id)``。融合写回之后再标记分组时用，
        比整行 upsert 便宜得多，也不会因为重序列化 JSON 而丢精度。
        """
        payload = [(g, None if b is None else int(b), int(pid)) for g, b, pid in items]
        if not payload:
            return
        self.executemany(
            "UPDATE assessments SET group_id=?, is_group_best=? WHERE photo_id=?",
            payload,
        )

    def set_group_best(self, group_id: str, photo_id: int) -> bool:
        """把相似组内某张设为代表（置顶）。

        先清掉同组其它成员的标志，再把目标置 1，两步放在同一事务里，
        避免中途失败时出现「两张都顶」或「一张都没顶」。
        返回 False 表示这张照片不在该组（或没有评分记录），调用方按 404 处理。
        """
        member = self.query_one(
            "SELECT 1 FROM group_members WHERE group_id=? AND photo_id=?",
            (group_id, photo_id),
        )
        if member is None:
            return False
        with self.transaction():
            self.execute(
                "UPDATE assessments SET is_group_best=0 WHERE group_id=? AND is_group_best<>0",
                (group_id,),
            )
            cur = self.execute(
                "UPDATE assessments SET is_group_best=1 WHERE photo_id=?",
                (photo_id,),
            )
        return bool(cur.rowcount > 0)

    def set_classification(
        self, photo_id: int, categories: list[tuple[str, float]], version: str = "v1"
    ) -> None:
        """写入某张照片的分类结果（多标签）。

        主键是 ``(photo_id, version, category)``，但**同一张照片可能出现
        重复类别**（例如 CLIP 给出 ['cos', 'cos']，或旧版本残留了同名类别），
        直接 executemany 会撞 UNIQUE 约束。
        这里做三件事：
        1. 先按 ``(photo_id, category)`` 清掉同名旧记录（跨版本）；
        2. 输入里重复的同名类别只保留置信度最高的一个；
        3. 用 INSERT OR REPLACE 兜底，保证不会因历史脏数据而失败。
        """
        # 同名类别只保留置信度最高的那个
        best: dict[str, float] = {}
        for cat, conf in categories:
            cat = str(cat)
            conf = float(conf)
            if cat not in best or conf > best[cat]:
                best[cat] = conf
        rows = [(photo_id, c, conf, i, version) for i, (c, conf) in enumerate(best.items())]

        def _action() -> None:
            with self._write_lock:
                # 跨版本清掉同名类别（旧版本残留会撞主键）
                for cat in best:
                    self.conn.execute(
                        "DELETE FROM classifications WHERE photo_id=? AND category=?", (photo_id, cat)
                    )
                self.conn.executemany(
                    "INSERT OR REPLACE INTO classifications "
                    "(photo_id, category, confidence, rank, version, created_at) "
                    "VALUES(?,?,?,?,?,strftime('%s','now'))",
                    rows,
                )
                # 事务内不单独提交，否则会把外层 transaction() 提前落盘、破坏原子性
                if not self._in_tx:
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

    def clear_scores_for_source(self, source_root: str) -> dict[str, int]:
        """清空某个源目录下所有照片的评分结果（用于「重新评分」）。

        删除范围：
        - ``scores``：L1 确定性算法原始分（重新评分的核心对象）
        - ``classifications``：L2 分类结果
        - ``assessments``：L3 融合后的总分/四维

        **保留** ``llm_reviews``（大模型点评缓存）：重新评分只重跑本地算法，
        已经花过钱的大模型点评不该被丢弃，融合时会自动复用。
        **保留** ``photos``：照片本身和缩略图缓存不用重扫。

        返回各表删除的行数。
        """
        def _action() -> dict[str, int]:
            with self._write_lock:
                conn = self.conn
                rows = conn.execute(
                    "SELECT id FROM photos WHERE source_root=?", (source_root,)
                ).fetchall()
                ids = [int(r[0]) for r in rows]
                counts = {"photos": len(ids), "scores": 0, "classifications": 0, "assessments": 0}
                for i in range(0, len(ids), 500):
                    chunk = ids[i:i + 500]
                    ph = ",".join("?" for _ in chunk)
                    cur = conn.execute(f"DELETE FROM scores WHERE photo_id IN ({ph})", chunk)
                    counts["scores"] += cur.rowcount or 0
                    cur = conn.execute(f"DELETE FROM classifications WHERE photo_id IN ({ph})", chunk)
                    counts["classifications"] += cur.rowcount or 0
                    cur = conn.execute(f"DELETE FROM assessments WHERE photo_id IN ({ph})", chunk)
                    counts["assessments"] += cur.rowcount or 0
                # 分组信息依赖融合结果，清掉避免残留旧组
                conn.execute("DELETE FROM group_members")
                conn.execute("DELETE FROM groups")
                conn.commit()
                return counts

        return self._with_retry(_action)

    # -- 重新评分的备份 / 回滚 -------------------------------------------
    def archive_scores_for_source(self, source_root: str) -> dict[str, int]:
        """把某源目录的评分结果备份到 archive 表（重算前调用）。

        备份表会先清空该目录的旧备份，保证「归档 → 清空 → 重算」的顺序
        不会叠加出多份备份。
        """
        def _action() -> dict[str, int]:
            with self._write_lock:
                conn = self.conn
                ids = [int(r[0]) for r in conn.execute(
                    "SELECT id FROM photos WHERE source_root=?", (source_root,)
                ).fetchall()]
                counts = {"photos": len(ids), "scores": 0, "classifications": 0, "assessments": 0}
                for table in ("scores_archive", "classifications_archive", "assessments_archive"):
                    conn.execute(f"DELETE FROM {table} WHERE source_root=?", (source_root,))
                if not ids:
                    conn.commit()
                    return counts
                for i in range(0, len(ids), 500):
                    chunk = ids[i:i + 500]
                    ph = ",".join("?" for _ in chunk)
                    cur = conn.execute(
                        f"INSERT INTO scores_archive "
                        f"(source_root, photo_id, metric, raw_value, score_min, score_max, "
                        f" lower_better, version, created_at) "
                        f"SELECT ?, photo_id, metric, raw_value, score_min, score_max, "
                        f" lower_better, version, created_at FROM scores WHERE photo_id IN ({ph})",
                        [source_root, *chunk],
                    )
                    counts["scores"] += cur.rowcount or 0
                    cur = conn.execute(
                        f"INSERT INTO classifications_archive "
                        f"(source_root, photo_id, category, confidence, rank, version, created_at) "
                        f"SELECT ?, photo_id, category, confidence, rank, version, created_at "
                        f"FROM classifications WHERE photo_id IN ({ph})",
                        [source_root, *chunk],
                    )
                    counts["classifications"] += cur.rowcount or 0
                    cur = conn.execute(
                        f"INSERT INTO assessments_archive "
                        f"(source_root, photo_id, total, dims, category, group_id, is_group_best, "
                        f" reasons, template_version, local_dims, local_total, llm_dims, llm_total, "
                        f" score_source, updated_at) "
                        f"SELECT ?, photo_id, total, dims, category, group_id, is_group_best, "
                        f" reasons, template_version, local_dims, local_total, llm_dims, llm_total, "
                        f" score_source, updated_at FROM assessments WHERE photo_id IN ({ph})",
                        [source_root, *chunk],
                    )
                    counts["assessments"] += cur.rowcount or 0
                conn.commit()
                return counts

        return self._with_retry(_action)

    def restore_scores_from_archive(self, source_root: str) -> dict[str, int]:
        """从备份表恢复评分（重算失败时回滚）。"""
        def _action() -> dict[str, int]:
            with self._write_lock:
                conn = self.conn
                counts = {"scores": 0, "classifications": 0, "assessments": 0}
                rows = conn.execute(
                    "SELECT id FROM photos WHERE source_root=?", (source_root,)
                ).fetchall()
                ids = [int(r[0]) for r in rows]
                if ids:
                    for i in range(0, len(ids), 500):
                        chunk = ids[i:i + 500]
                        ph = ",".join("?" for _ in chunk)
                        conn.execute(f"DELETE FROM scores WHERE photo_id IN ({ph})", chunk)
                        conn.execute(f"DELETE FROM classifications WHERE photo_id IN ({ph})", chunk)
                        conn.execute(f"DELETE FROM assessments WHERE photo_id IN ({ph})", chunk)
                cur = conn.execute(
                    "INSERT OR REPLACE INTO scores "
                    "(photo_id, metric, raw_value, score_min, score_max, lower_better, version, created_at) "
                    "SELECT photo_id, metric, raw_value, score_min, score_max, lower_better, version, "
                    "created_at FROM scores_archive WHERE source_root=?", (source_root,),
                )
                counts["scores"] = cur.rowcount or 0
                cur = conn.execute(
                    "INSERT OR REPLACE INTO classifications "
                    "(photo_id, category, confidence, rank, version, created_at) "
                    "SELECT photo_id, category, confidence, rank, version, created_at "
                    "FROM classifications_archive WHERE source_root=?", (source_root,),
                )
                counts["classifications"] = cur.rowcount or 0
                cur = conn.execute(
                    "INSERT OR REPLACE INTO assessments "
                    "(photo_id, total, dims, category, group_id, is_group_best, reasons, "
                    " template_version, local_dims, local_total, llm_dims, llm_total, score_source, updated_at) "
                    "SELECT photo_id, total, dims, category, group_id, is_group_best, reasons, "
                    "template_version, local_dims, local_total, llm_dims, llm_total, score_source, updated_at "
                    "FROM assessments_archive WHERE source_root=?", (source_root,),
                )
                counts["assessments"] = cur.rowcount or 0
                conn.commit()
                return counts

        return self._with_retry(_action)

    def drop_scores_archive(self, source_root: str) -> None:
        """重算成功后丢弃备份。"""
        def _action() -> None:
            with self._write_lock:
                conn = self.conn
                for table in ("scores_archive", "classifications_archive", "assessments_archive"):
                    conn.execute(f"DELETE FROM {table} WHERE source_root=?", (source_root,))
                conn.commit()

        self._with_retry(_action)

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
                       reasons: list[str], template_version: str, *,
                       local_dims: Any = _UNSET,
                       local_total: Any = _UNSET,
                       llm_dims: Any = _UNSET,
                       llm_total: Any = _UNSET,
                       score_source: Any = _UNSET) -> None:
        """写入融合结果。

        ``is_group_best`` 语义：
        - ``None``  → 该照片**不属于任何相似组**（不是「组内非最优」）；
        - ``True``  → 组内最优；
        - ``False`` → 组内非最优。

        这三态必须区分：把「未分组」写成 False 会让导出与点评逻辑
        把未分组照片误当作组内次优而过滤掉。

        关键字参数（``local_*`` / ``llm_*`` / ``score_source``）用于**一次语句**
        同时写融合分与溯源列，省掉随后再发一条 ``set_score_provenance``。
        用哨兵 ``_UNSET`` 区分「不传 = 保持原值」与「传 None = 显式写 NULL」。
        """
        cols = ["photo_id", "total", "dims", "category", "group_id", "is_group_best",
                "reasons", "template_version", "updated_at"]
        values: list[Any] = [
            photo_id, total, json.dumps(dims, ensure_ascii=False), category, group_id,
            None if is_group_best is None else int(is_group_best),
            json.dumps(reasons, ensure_ascii=False), template_version, time.time(),
        ]
        updates = ["total=excluded.total", "dims=excluded.dims", "category=excluded.category",
                   "group_id=excluded.group_id", "is_group_best=excluded.is_group_best",
                   "reasons=excluded.reasons", "template_version=excluded.template_version",
                   "updated_at=excluded.updated_at"]
        extras: list[tuple[str, Any]] = []
        if local_dims is not _UNSET:
            extras.append((
                "local_dims",
                json.dumps(local_dims, ensure_ascii=False) if local_dims else None,
            ))
        if local_total is not _UNSET:
            extras.append(("local_total", None if local_total is None else float(local_total)))
        if llm_dims is not _UNSET:
            extras.append((
                "llm_dims",
                json.dumps(llm_dims, ensure_ascii=False) if llm_dims else None,
            ))
        if llm_total is not _UNSET:
            extras.append(("llm_total", None if llm_total is None else float(llm_total)))
        if score_source is not _UNSET:
            extras.append(("score_source", score_source))
        for name, value in extras:
            cols.append(name)
            values.append(value)
            updates.append(f"{name}=excluded.{name}")
        placeholders = ", ".join("?" for _ in cols)
        self.execute(
            f"INSERT INTO assessments({', '.join(cols)}) VALUES({placeholders}) "
            f"ON CONFLICT(photo_id) DO UPDATE SET {', '.join(updates)}",
            tuple(values),
        )

    def get_assessments(self) -> dict[int, sqlite3.Row]:
        return {r["photo_id"]: r for r in self.query("SELECT * FROM assessments")}

    def delete_assessments(self, photo_ids: list[int]) -> int:
        """删除这些照片的融合评分记录。

        用于「中止后重跑」：一张都没评上（L1 无 scores）的照片不该保留
        上一轮写入的 assessment，否则界面会一直显示默认的 50 分。
        返回实际删除的行数。
        """
        ids = [int(i) for i in photo_ids]
        if not ids:
            return 0
        # 分批执行，避免 SQLite 变量数量上限（999）被超过
        removed = 0
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            ph = ",".join("?" for _ in chunk)
            cur = self.execute(
                f"DELETE FROM assessments WHERE photo_id IN ({ph})", tuple(chunk)
            )
            removed += cur.rowcount or 0
        return removed

    def set_score_provenance(self, photo_id: int, local_dims: dict[str, float],
                             local_total: float, llm_dims: dict[str, object] | None = None,
                             llm_total: float | None = None) -> None:
        """记录本地分与大模型分，供后续调整权重时重复融合。"""
        self.execute(
            "UPDATE assessments SET local_dims=?, local_total=?, llm_dims=?, llm_total=? "
            "WHERE photo_id=?",
            (
                json.dumps(local_dims, ensure_ascii=False), float(local_total),
                json.dumps(llm_dims, ensure_ascii=False) if llm_dims else None,
                float(llm_total) if llm_total is not None else None,
                photo_id,
            ),
        )

    def apply_llm_score(self, photo_id: int, total: float, dims: dict[str, float],
                        llm_dims: dict[str, object] | None = None,
                        llm_total: float | None = None,
                        source: str = "llm_blend") -> None:
        """把加权融合后的分数写回 assessments（不改本地分基准）。"""
        self.execute(
            "UPDATE assessments SET total=?, dims=?, llm_dims=?, llm_total=?, "
            "score_source=?, updated_at=strftime('%s','now') WHERE photo_id=?",
            (
                float(total), json.dumps(dims, ensure_ascii=False),
                json.dumps(llm_dims, ensure_ascii=False) if llm_dims else None,
                float(llm_total) if llm_total is not None else None,
                source, photo_id,
            ),
        )

    def apply_review_category(self, photo_id: int, category: str) -> None:
        """覆写 ``assessments.category``（AI 点评或人工改判的最终类别）。"""
        self.execute(
            "UPDATE assessments SET category=?, updated_at=strftime('%s','now') WHERE photo_id=?",
            (category, photo_id),
        )

    def latest_llm_review(self, photo_id: int) -> sqlite3.Row | None:
        """取该照片最近一次大模型点评（不限模型/Prompt 版本）。

        created_at 只精确到秒，同一秒内写了两条时用 rowid 兜底取后写入的那条，
        保证与 ``latest_llm_reviews_bulk`` 结果一致。
        """
        return self.query_one(
            "SELECT * FROM llm_reviews WHERE photo_id=? ORDER BY created_at DESC, rowid DESC LIMIT 1",
            (photo_id,),
        )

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
