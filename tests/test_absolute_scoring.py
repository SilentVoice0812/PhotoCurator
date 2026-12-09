"""绝对分体系回归测试。

用户诉求：分数不应随「这一批还有哪些照片」而变化。这些测试直接跑
``Pipeline.fuse_and_group``，覆盖批次成员增减对已评分照片的影响。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from photocurator.config import AppConfig
from photocurator.pipeline.orchestrator import Pipeline
from photocurator.scoring.deterministic import ALGO_VERSION
from photocurator.storage.db import Database

#: L1 指标原始分（本身已是 0~1 量纲）
BASE_VALUES: dict[str, float] = {
    "sharpness": 0.65,
    "exposure": 0.70,
    "noise": 0.80,
    "white_balance": 0.75,
    "level": 0.90,
    "perceptual": 0.60,
    "composition": 0.55,
    "aesthetic": 0.50,
}


def _setup(tmp_path: Path, mode: str) -> tuple[AppConfig, Database, Pipeline]:
    cfg = AppConfig(home=tmp_path / "home", source_dir=tmp_path)
    cfg.ensure_dirs()
    cfg.score_mode = mode
    db = Database(cfg.db_path)
    return cfg, db, Pipeline(cfg, db)


def _add_photo(
    tmp_path: Path, db: Database, name: str, digest: str,
    values: dict[str, float] | None = None,
) -> int:
    src = tmp_path / name
    src.write_bytes(b"x")
    pid = db.upsert_photo({
        "path": str(src), "rel_path": name, "source_root": str(tmp_path),
        "size_bytes": 1, "mtime": 0, "sha256": digest, "phash": None,
        "width": 10, "height": 10, "format": "jpg", "taken_at": None,
        "thumb_path": None, "decode_error": None, "meta_version": 3,
    })
    for metric, value in (values or BASE_VALUES).items():
        db.set_score(pid, metric, value, 0.0, 1.0, False, ALGO_VERSION)
    return pid


def _total(db: Database, pid: int) -> float:
    row = db.get_assessments()[pid]
    return float(row["total"])


def test_absolute_score_stable_when_batch_changes(tmp_path: Path) -> None:
    """加入一张极端照片后，原有照片的绝对分必须完全不变。"""
    _cfg, db, pipe = _setup(tmp_path, "absolute")
    pid_a = _add_photo(tmp_path, db, "a.jpg", "a")
    _add_photo(tmp_path, db, "b.jpg", "b")

    pipe.fuse_and_group(tmp_path)
    before = _total(db, pid_a)

    # 新来一张各指标都极高的照片：旧批内分位模式下一定会把 A 挤下去
    extreme = {m: 0.99 for m in BASE_VALUES}
    _add_photo(tmp_path, db, "c.jpg", "c", extreme)
    pipe.fuse_and_group(tmp_path)
    after = _total(db, pid_a)

    assert after == pytest.approx(before), f"绝对分随批次漂移：{before} -> {after}"
    # 绝对分应反映自身质量，而不是被拉平到 50
    assert 30 < before < 95, before


def test_percentile_mode_still_shifts_with_batch(tmp_path: Path) -> None:
    """对照：旧批内分位模式下批次变化会使分数重排（保留可回退性）。"""
    _cfg, db, pipe = _setup(tmp_path, "percentile")
    pid_a = _add_photo(tmp_path, db, "a.jpg", "a")
    _add_photo(tmp_path, db, "b.jpg", "b")
    pipe.fuse_and_group(tmp_path)
    before = _total(db, pid_a)

    extreme = {m: 0.99 for m in BASE_VALUES}
    _add_photo(tmp_path, db, "c.jpg", "c", extreme)
    pipe.fuse_and_group(tmp_path)
    after = _total(db, pid_a)

    assert after != pytest.approx(before), "批内分位模式应随批次重排"


def test_provisional_equals_final_in_absolute_mode(tmp_path: Path) -> None:
    """绝对分下即时临时分与整批最终分一致，不再出现「评完跳变」。"""
    _cfg, db, pipe = _setup(tmp_path, "absolute")
    pid = _add_photo(tmp_path, db, "a.jpg", "a")

    pipe._write_provisional_score(pid)
    provisional = _total(db, pid)
    pipe.fuse_and_group(tmp_path)
    final = _total(db, pid)

    assert final == pytest.approx(provisional), f"临时分 {provisional} != 最终分 {final}"


def test_each_photo_gets_own_absolute_score(tmp_path: Path) -> None:
    """不同质量的照片应得到不同绝对分，而不是趋同。"""
    _cfg, db, pipe = _setup(tmp_path, "absolute")
    good = {m: 0.90 for m in BASE_VALUES}
    bad = {m: 0.20 for m in BASE_VALUES}
    pid_good = _add_photo(tmp_path, db, "good.jpg", "g", good)
    pid_bad = _add_photo(tmp_path, db, "bad.jpg", "b", bad)

    pipe.fuse_and_group(tmp_path)
    assert _total(db, pid_good) > _total(db, pid_bad) + 30
