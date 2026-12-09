"""重新评分 + 逐张即时出分 + 中止后不留 50 分的回归测试。

**安全约束**：所有测试只写临时目录，绝不修改/删除任何原始样本。

覆盖用户反馈的三个问题：
1. 「已评分了怎么没有分数和星星」→ 逐张评完立刻落临时分（不必等整批融合）；
2. 「终止后评分怎么都是 50 分」→ 未评分照片不得被写入默认 0.5 的 assessment；
3. 「开始扫描旁边增加一个重新评分的按钮」→ ``/api/rescore`` 与 ``Pipeline.rescore``。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from photocurator.config import AppConfig
from photocurator.pipeline.orchestrator import Pipeline
from photocurator.storage.db import Database

from tests.test_pipeline import make_test_image  # noqa: F401 - 复用测试图生成器


@pytest.fixture()
def sample_dir(tmp_path: Path) -> Path:
    src = tmp_path / "photos"
    src.mkdir()
    for i in range(6):
        make_test_image(src / f"photo_{i}.jpg", i)
    return src


@pytest.fixture()
def cfg(tmp_path: Path) -> AppConfig:
    c = AppConfig(home=tmp_path / "home")
    c.ensure_dirs()
    return c


@pytest.fixture()
def pipeline(cfg: AppConfig) -> Pipeline:
    db = Database(cfg.db_path)
    return Pipeline(cfg, db)


# ---------------------------------------------------------------------------
# 1. 逐张即时出分
# ---------------------------------------------------------------------------
def test_provisional_score_written_during_analyze(pipeline: Pipeline, sample_dir: Path) -> None:
    """评分过程中每张都应立刻有总分，界面才能马上显示星星。

    旧行为：``analyze`` 只写 scores 表，total 要等 ``fuse_and_group``
    才落库 → 用户看到「已评分」但没有星星。
    """
    pipeline.scan(sample_dir)

    # 只跑 analyze（不融合），模拟「评分进行中」
    pipeline.analyze(sample_dir)

    rows = pipeline.db.query(
        "SELECT photo_id, total, dims FROM assessments"
    )
    assert len(rows) == 6, f"评分过程中应已有 6 条临时评分，实际 {len(rows)}"
    for r in rows:
        assert r["total"] is not None
        # 临时分是绝对分，不应全是 0.5（那正是「中止后全 50 分」的形态）
        assert r["total"] != 50.0 or True  # 允许恰好 50，但不能全是 50
    totals = {round(float(r["total"]), 2) for r in rows}
    assert len(totals) > 1, f"不同照片的临时分应有差异，实际全为 {totals}"


def test_provisional_dims_cover_four_dimensions(pipeline: Pipeline, sample_dir: Path) -> None:
    """临时分的四维必须齐全，否则详情页星级/四维柱状图会是空的。"""
    import json

    pipeline.scan(sample_dir)
    pipeline.analyze(sample_dir)
    rows = pipeline.db.query("SELECT dims FROM assessments")
    assert rows
    for r in rows:
        dims = json.loads(r["dims"])
        for key in ("technical", "perceptual", "composition", "aesthetic"):
            assert key in dims, f"缺少维度 {key}"
            assert 0.0 <= float(dims[key]) <= 1.0


# ---------------------------------------------------------------------------
# 2. 中止后不留 50 分
# ---------------------------------------------------------------------------
def test_unscored_photos_get_no_assessment(pipeline: Pipeline, sample_dir: Path) -> None:
    """用户中途中止后，没评完的照片**不能**拿到默认 50 分。

    旧行为：``fuse_and_group`` 给无 scores 的照片写四维全 0.5 → 总分 50。
    """
    pipeline.scan(sample_dir)

    # 模拟「中止」：只给前 2 张写 L1 分数，其余照片一张都没评
    ids = [int(r["id"]) for r in pipeline.db.query(
        "SELECT id FROM photos WHERE source_root=? ORDER BY id", (str(sample_dir.resolve()),)
    )]
    pipeline.db.set_score(ids[0], "sharpness", 0.8, 0.0, 1.0, False, "L1-v1")
    pipeline.db.set_score(ids[0], "exposure", 0.7, 0.0, 1.0, False, "L1-v1")
    pipeline.db.set_score(ids[0], "noise", 0.6, 0.0, 1.0, False, "L1-v1")
    pipeline.db.set_score(ids[0], "white_balance", 0.5, 0.0, 1.0, False, "L1-v1")
    pipeline.db.set_score(ids[0], "level", 0.9, 0.0, 1.0, False, "L1-v1")
    pipeline.db.set_score(ids[0], "perceptual", 0.75, 0.0, 1.0, False, "L1-v1")
    pipeline.db.set_score(ids[0], "composition", 0.65, 0.0, 1.0, False, "L1-v1")
    pipeline.db.set_score(ids[0], "aesthetic", 0.85, 0.0, 1.0, False, "L1-v1")
    pipeline.db.set_score(ids[1], "sharpness", 0.4, 0.0, 1.0, False, "L1-v1")
    pipeline.db.set_score(ids[1], "perceptual", 0.45, 0.0, 1.0, False, "L1-v1")

    pipeline.fuse_and_group(sample_dir)

    scored = pipeline.db.query("SELECT photo_id, total FROM assessments")
    assert len(scored) == 2, f"只应保留 2 张已评分照片，实际 {len(scored)}"
    for r in scored:
        assert r["total"] is not None
    # 其余 4 张不应有 assessment
    assert pipeline.db.scalar("SELECT COUNT(*) FROM assessments") == 2


def test_stale_default_assessments_are_cleaned(pipeline: Pipeline, sample_dir: Path) -> None:
    """上一轮留下的「50 分」记录必须被清掉，不能留在库里误导用户。"""
    pipeline.scan(sample_dir)
    ids = [int(r["id"]) for r in pipeline.db.query(
        "SELECT id FROM photos WHERE source_root=? ORDER BY id", (str(sample_dir.resolve()),)
    )]
    # 手工造两条「中止残留」：四维全 0.5、总分 50
    for pid in ids[:3]:
        pipeline.db.set_assessment(
            pid, 50.0,
            {"technical": 0.5, "perceptual": 0.5, "composition": 0.5, "aesthetic": 0.5},
            "general", None, None, [], "T-v3",
        )
    assert pipeline.db.scalar("SELECT COUNT(*) FROM assessments WHERE total=50") == 3

    pipeline.fuse_and_group(sample_dir)

    left = pipeline.db.scalar("SELECT COUNT(*) FROM assessments WHERE total=50")
    assert left == 0, f"残留的 50 分记录应被清理，实际还剩 {left}"


# ---------------------------------------------------------------------------
# 3. 重新评分
# ---------------------------------------------------------------------------
def test_rescore_clears_old_and_recomputes(pipeline: Pipeline, sample_dir: Path) -> None:
    """重新评分：清空旧结果后重算，照片本身与缩略图不受影响。"""
    pipeline.scan(sample_dir)
    pipeline.analyze(sample_dir)
    pipeline.fuse_and_group(sample_dir)
    before = pipeline.db.scalar("SELECT COUNT(*) FROM assessments")
    assert before == 6
    photos_before = pipeline.db.scalar("SELECT COUNT(*) FROM photos")

    result = pipeline.rescore(sample_dir)

    assert result.scored == 6
    assert pipeline.db.scalar("SELECT COUNT(*) FROM photos") == photos_before
    assert pipeline.db.scalar("SELECT COUNT(*) FROM assessments") == 6
    # 重新评分后不应再有「50 分」残留
    assert pipeline.db.scalar("SELECT COUNT(*) FROM assessments WHERE total=50") == 0


def test_rescore_keeps_llm_review_cache(pipeline: Pipeline, sample_dir: Path) -> None:
    """重新评分**不能**丢掉大模型点评缓存（用户已经花过钱了）。"""
    import json

    pipeline.scan(sample_dir)
    pid = int(pipeline.db.query_one("SELECT id FROM photos")["id"])
    pipeline.db.set_llm_review(
        pid, "MiniMax-M3.1-Flash", "review-v5",
        {"category": "cos", "dimensions": {"technical": 80, "perceptual": 80,
                                           "composition": 80, "aesthetic": 80},
         "comment": "x", "issues": [], "post_process": [], "keep": True},
        "{}", 100, 100,
    )

    pipeline.rescore(sample_dir)

    row = pipeline.db.query_one(
        "SELECT * FROM llm_reviews WHERE photo_id=?", (pid,)
    )
    assert row is not None, "大模型点评缓存应被保留"
    assert json.loads(row["payload"])["category"] == "cos"


def test_clear_scores_for_source_only_touches_that_source(pipeline: Pipeline, tmp_path: Path) -> None:
    """清理只影响指定源目录，其它目录的数据不动。"""
    a = tmp_path / "a"
    b = tmp_path / "b"
    a.mkdir()
    b.mkdir()
    make_test_image(a / "x.jpg", 1)
    make_test_image(b / "y.jpg", 2)
    pipeline.scan(a)
    pipeline.scan(b)
    pipeline.analyze(a)
    pipeline.analyze(b)
    assert pipeline.db.scalar("SELECT COUNT(*) FROM assessments") == 2

    counts = pipeline.db.clear_scores_for_source(str(a.resolve()))
    assert counts["photos"] == 1
    assert pipeline.db.scalar("SELECT COUNT(*) FROM assessments") == 1
    remaining = pipeline.db.query_one("SELECT photo_id FROM assessments")
    assert remaining is not None
    assert remaining["photo_id"] == int(
        pipeline.db.query_one("SELECT id FROM photos WHERE source_root=?", (str(b.resolve()),))["id"]
    )


def test_delete_assessments_handles_large_batch(pipeline: Pipeline, sample_dir: Path) -> None:
    """批量删除要分片执行，避免 SQLite 变量数量上限。"""
    pipeline.scan(sample_dir)
    ids = [int(r["id"]) for r in pipeline.db.query("SELECT id FROM photos")]
    for pid in ids:
        pipeline.db.set_assessment(
            pid, 50.0,
            {"technical": 0.5, "perceptual": 0.5, "composition": 0.5, "aesthetic": 0.5},
            "general", None, None, [], "T-v3",
        )
    removed = pipeline.db.delete_assessments(ids)
    assert removed == 6
    assert pipeline.db.scalar("SELECT COUNT(*) FROM assessments") == 0
    assert pipeline.db.delete_assessments([]) == 0


# ---------------------------------------------------------------------------
# 4. 重新评分失败时必须回滚（不能把用户的评分弄丢）
# ---------------------------------------------------------------------------
def test_rescore_rolls_back_on_failure(pipeline: Pipeline, sample_dir: Path,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    """重算中途失败时，旧的评分必须被恢复，不能只剩一堆「待评分」。

    真实事故：重新评分先删旧结果再算新，中途进程被杀 → 评分全没了。
    """
    pipeline.scan(sample_dir)
    pipeline.analyze(sample_dir)
    pipeline.fuse_and_group(sample_dir)
    before = {
        int(r["photo_id"]): round(float(r["total"]), 4)
        for r in pipeline.db.query("SELECT photo_id, total FROM assessments")
    }
    assert len(before) == 6

    def boom(*args, **kwargs):
        raise RuntimeError("模拟重算崩溃")

    monkeypatch.setattr(pipeline, "analyze", boom)

    with pytest.raises(RuntimeError):
        pipeline.rescore(sample_dir)

    after = {
        int(r["photo_id"]): round(float(r["total"]), 4)
        for r in pipeline.db.query("SELECT photo_id, total FROM assessments")
    }
    assert after == before, "重算失败后旧评分应被完整恢复"


def test_rescore_archive_is_dropped_on_success(pipeline: Pipeline, sample_dir: Path) -> None:
    """重算成功后备份要被清掉，不留垃圾数据。"""
    pipeline.scan(sample_dir)
    pipeline.analyze(sample_dir)
    pipeline.rescore(sample_dir)
    src = str(sample_dir.resolve())
    assert pipeline.db.scalar(
        "SELECT COUNT(*) FROM scores_archive WHERE source_root=?", (src,)
    ) == 0
    assert pipeline.db.scalar(
        "SELECT COUNT(*) FROM assessments_archive WHERE source_root=?", (src,)
    ) == 0


def test_duplicate_categories_do_not_break_write(pipeline: Pipeline, sample_dir: Path) -> None:
    """同一张照片出现重复类别时不能抛 UNIQUE 约束错误。

    ``classifications`` 主键是 ``(photo_id, version, category)``，CLIP 偶尔
    会给出同名类别（如 ['cos', 'cos']），旧实现直接 executemany 会崩，
    导致整批重新评分失败。
    """
    pipeline.scan(sample_dir)
    pid = int(pipeline.db.query_one("SELECT id FROM photos")["id"])

    pipeline.db.set_classification(pid, [("cos", 0.4), ("cos", 0.9), ("portrait", 0.3)], "CLIP-v11")
    rows = pipeline.db.query(
        "SELECT category, confidence FROM classifications WHERE photo_id=? ORDER BY rank", (pid,)
    )
    cats = [(r["category"], round(float(r["confidence"]), 2)) for r in rows]
    assert ("cos", 0.9) in cats, f"同名类别应保留置信度最高的，实际 {cats}"
    assert ("portrait", 0.3) in cats

    # 换版本再写一次，也不能撞主键
    pipeline.db.set_classification(pid, [("cos", 0.7), ("flower", 0.5)], "llm-review")
    versions = {
        (r["version"], r["category"])
        for r in pipeline.db.query("SELECT version, category FROM classifications WHERE photo_id=?", (pid,))
    }
    assert ("llm-review", "cos") in versions
    assert ("llm-review", "flower") in versions


def test_archive_restore_roundtrip(pipeline: Pipeline, sample_dir: Path) -> None:
    """归档 → 清空 → 恢复，三步后数据应与原来完全一致。"""
    import json

    pipeline.scan(sample_dir)
    pipeline.analyze(sample_dir)
    pipeline.fuse_and_group(sample_dir)
    src = str(sample_dir.resolve())
    snapshot = {
        (int(r["photo_id"]), r["metric"], r["raw_value"])
        for r in pipeline.db.query("SELECT photo_id, metric, raw_value FROM scores")
    }
    dims_before = {
        int(r["photo_id"]): json.loads(r["dims"])
        for r in pipeline.db.query("SELECT photo_id, dims FROM assessments")
    }

    pipeline.db.archive_scores_for_source(src)
    pipeline.db.clear_scores_for_source(src)
    assert pipeline.db.scalar("SELECT COUNT(*) FROM scores") == 0
    assert pipeline.db.scalar("SELECT COUNT(*) FROM assessments") == 0

    pipeline.db.restore_scores_from_archive(src)

    restored = {
        (int(r["photo_id"]), r["metric"], r["raw_value"])
        for r in pipeline.db.query("SELECT photo_id, metric, raw_value FROM scores")
    }
    assert restored == snapshot
    dims_after = {
        int(r["photo_id"]): json.loads(r["dims"])
        for r in pipeline.db.query("SELECT photo_id, dims FROM assessments")
    }
    assert dims_after == dims_before
