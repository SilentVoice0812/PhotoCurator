"""管线端到端测试：扫描 → 评分 → 融合 → 去重 → 导出。

**安全约束**：所有测试只写临时目录，绝不修改/删除任何原始样本。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from photocurator.config import AppConfig
from photocurator.pipeline.dedup import PhotoRef, group_similar
from photocurator.pipeline.exporter import build_plan, execute_export
from photocurator.pipeline.orchestrator import Pipeline
from photocurator.storage.db import Database


def make_test_image(path: Path, seed: int = 0, blur: bool = False, bright: bool = False) -> None:
    """生成一张确定性的测试图（seed 决定图案，保证不同 seed 图像不同）。"""
    rng = np.random.default_rng(seed)
    img = Image.new("RGB", (320, 240), (100, 110, 120))
    d = ImageDraw.Draw(img)
    # 棋盘：起点偏移随 seed 变化
    offset = int(rng.integers(0, 16))
    for i in range(offset, 320, 16):
        shade = int(rng.integers(20, 220))
        d.rectangle([i, 0, i + 15, 240], fill=(shade, 60, 90))
    # 高对比圆形：位置与颜色随 seed 变化
    cx = int(rng.integers(90, 200))
    cy = int(rng.integers(70, 150))
    d.ellipse([cx, cy, cx + 130, cy + 110],
              fill=(int(rng.integers(180, 255)), int(rng.integers(30, 100)),
                    int(rng.integers(20, 80))))
    # 细线：间距随 seed 变化
    step = int(rng.integers(5, 11))
    for k in range(0, 320, step):
        d.line([(k, 0), (k, 240)], fill=(250, 250, 250), width=1)
    if bright:
        img = img.point(lambda v: min(255, int(v * 1.5 + 80)))
    if blur:
        from PIL import ImageFilter

        img = img.filter(ImageFilter.GaussianBlur(radius=3.5))
    img.save(path, "JPEG", quality=90)


@pytest.fixture()
def sample_dir(tmp_path: Path) -> Path:
    """构造一个含 9 张图的小图库（含模糊、过曝、连拍重复）。"""
    src = tmp_path / "photos"
    src.mkdir()
    for i in range(5):
        make_test_image(src / f"normal_{i}.jpg", i)
    make_test_image(src / "blur.jpg", 1, blur=True)
    make_test_image(src / "over.jpg", 2, bright=True)
    # 连拍重复：与 normal_0 几乎相同
    make_test_image(src / "burst_a.jpg", 0)
    make_test_image(src / "burst_b.jpg", 0)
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
# 扫描
# ---------------------------------------------------------------------------
def test_scan_finds_all_files(pipeline: Pipeline, sample_dir: Path) -> None:
    """扫描应找出全部 8 张图。"""
    stats = pipeline.scan(sample_dir)
    assert stats.total == 9


def test_second_scan_reuses_cache(pipeline: Pipeline, sample_dir: Path) -> None:
    """二次扫描重复计算数必须为 0（P1 验收标准）。"""
    pipeline.scan(sample_dir)
    db = pipeline.db
    # 记录第一次的 sha256 与缩略图
    before = {r["path"]: (r["sha256"], r["thumb_path"]) for r in db.query("SELECT * FROM photos")}

    db.execute("UPDATE photos SET sha256 = sha256")  # 保持数据
    pipeline.scanner.invalidate_cache()
    stats = pipeline.scan(sample_dir)

    assert stats.reused == 9, f"二次扫描应复用 9 张缓存，实际 {stats.reused}"
    after = {r["path"]: (r["sha256"], r["thumb_path"]) for r in db.query("SELECT * FROM photos")}
    assert before == after, "二次扫描不应改变 sha256 或缩略图"


def test_scan_generates_thumbnails(pipeline: Pipeline, sample_dir: Path) -> None:
    """扫描应生成缩略图文件。"""
    pipeline.scan(sample_dir)
    rows = pipeline.db.query("SELECT thumb_path FROM photos WHERE thumb_path IS NOT NULL")
    assert len(rows) == 9
    for r in rows:
        assert Path(r["thumb_path"]).exists()


def test_scan_preserves_relative_structure(pipeline: Pipeline, sample_dir: Path) -> None:
    """相对目录结构应被保留。"""
    sub = sample_dir / "sub" / "deep"
    sub.mkdir(parents=True)
    make_test_image(sub / "nested.jpg", 3)
    pipeline.scan(sample_dir)
    row = pipeline.db.query_one("SELECT rel_path FROM photos WHERE rel_path LIKE '%nested.jpg'")
    assert row is not None
    assert "sub" in row["rel_path"] and "deep" in row["rel_path"]


# ---------------------------------------------------------------------------
# 分析与融合
# ---------------------------------------------------------------------------
def test_analyze_scores_all(pipeline: Pipeline, sample_dir: Path) -> None:
    """所有照片都应拿到 5 个 L1 指标。"""
    pipeline.scan(sample_dir)
    scored, classified = pipeline.analyze(sample_dir)
    assert scored == 9
    assert classified == 9

    for row in pipeline.db.query("SELECT id FROM photos"):
        scores = pipeline.db.get_scores(int(row["id"]))
        for m in ("sharpness", "exposure", "noise", "white_balance", "level"):
            assert m in scores, f"缺少指标 {m}"
            assert scores[m]["raw_value"] is not None


def test_fusion_produces_assessments(pipeline: Pipeline, sample_dir: Path) -> None:
    """融合后每张照片都有总分与维度。"""
    pipeline.scan(sample_dir)
    pipeline.analyze(sample_dir)
    fused = pipeline.fuse_and_group(sample_dir)
    assert len(fused) == 9
    for f in fused:
        assert 0 <= f.total <= 100
        assert set(f.dims.keys()) == {"technical", "perceptual", "composition", "aesthetic"}


def test_blur_photo_scores_lower_than_sharp(pipeline: Pipeline, sample_dir: Path) -> None:
    """模糊图的技术分应低于清晰图（P2 核心验收）。"""
    pipeline.scan(sample_dir)
    pipeline.analyze(sample_dir)
    pipeline.fuse_and_group(sample_dir)

    def technical_of(name: str) -> float:
        row = pipeline.db.query_one(
            "SELECT a.dims FROM photos p JOIN assessments a ON a.photo_id=p.id "
            "WHERE p.rel_path=? AND a.dims IS NOT NULL", (name,))
        assert row is not None, f"未找到 {name}"
        return float(json.loads(row["dims"])["technical"])

    assert technical_of("blur.jpg") < technical_of("normal_0.jpg")


# ---------------------------------------------------------------------------
# 去重
# ---------------------------------------------------------------------------
def test_group_similar_detects_burst() -> None:
    """相同 pHash 的照片应归入同组。"""
    import imagehash

    img = Image.new("RGB", (64, 64), (10, 20, 30))
    h = str(imagehash.phash(img))
    refs = [
        PhotoRef(photo_id=1, path="a.jpg", phash=h, timestamp=1000.0, total_score=70),
        PhotoRef(photo_id=2, path="b.jpg", phash=h, timestamp=1010.0, total_score=85),
        PhotoRef(photo_id=3, path="c.jpg", phash=h, timestamp=5000.0, total_score=60),
    ]
    groups = group_similar(refs)
    assert len(groups) == 1
    assert set(groups[0].members) == {1, 2}, "时间窗口外的照片不应并组"
    assert groups[0].best_id == 2, "组内应选最高分的"


def test_group_similar_respects_time_window() -> None:
    """时间间隔超过窗口的不应并组。"""
    import imagehash

    img = Image.new("RGB", (64, 64), (200, 30, 90))
    h = str(imagehash.phash(img))
    refs = [
        PhotoRef(photo_id=1, path="a.jpg", phash=h, timestamp=0.0, total_score=50),
        PhotoRef(photo_id=2, path="b.jpg", phash=h, timestamp=10000.0, total_score=60),
    ]
    assert group_similar(refs) == []


def test_group_similar_empty_input() -> None:
    """空输入不报错。"""
    assert group_similar([]) == []


# ---------------------------------------------------------------------------
# 导出
# ---------------------------------------------------------------------------
def test_export_plan_dry_run_touches_nothing(pipeline: Pipeline, sample_dir: Path, tmp_path: Path) -> None:
    """dry-run 不创建任何文件。"""
    pipeline.scan(sample_dir)
    pipeline.analyze(sample_dir)
    pipeline.fuse_and_group(sample_dir)

    target = tmp_path / "out"
    plan = build_plan(pipeline.db, sample_dir, target, min_score=0)
    assert plan.count > 0
    assert not target.exists(), "dry-run 不应创建目标目录"


def test_export_copy_preserves_originals(pipeline: Pipeline, sample_dir: Path, tmp_path: Path) -> None:
    """复制模式：目标有文件，原文件仍在。"""
    pipeline.scan(sample_dir)
    pipeline.analyze(sample_dir)
    pipeline.fuse_and_group(sample_dir)

    target = tmp_path / "out"
    plan = build_plan(pipeline.db, sample_dir, target, min_score=0)
    originals = {p.name for p in sample_dir.glob("*.jpg")}
    result = execute_export(plan, write_sidecar=True, write_reports=True)

    assert result.copied == plan.count
    assert result.failed == 0
    assert {p.name for p in sample_dir.glob("*.jpg")} == originals, "原图必须完好"
    assert len(list(target.rglob("*.jpg"))) == plan.count
    assert (target / "report.csv").exists()
    assert (target / "report.json").exists()
    assert len(list(target.rglob("*.xmp"))) == plan.count


def test_export_never_overwrites(pipeline: Pipeline, sample_dir: Path, tmp_path: Path) -> None:
    """同名文件不得被覆盖，应加后缀。"""
    pipeline.scan(sample_dir)
    pipeline.analyze(sample_dir)
    pipeline.fuse_and_group(sample_dir)

    target = tmp_path / "out"
    target.mkdir(parents=True)
    (target / "normal_0.jpg").write_bytes(b"preexisting")

    plan = build_plan(pipeline.db, sample_dir, target, min_score=0,
                      keep_only_best_in_group=False)
    assert plan.conflicts, "应检测到冲突"
    execute_export(plan, write_sidecar=False, write_reports=False)
    assert (target / "normal_0.jpg").read_bytes() == b"preexisting", "原有文件不得被覆盖"
    assert (target / "normal_0_1.jpg").exists(), "冲突文件应加后缀另存"


def test_export_report_contents(pipeline: Pipeline, sample_dir: Path, tmp_path: Path) -> None:
    """报告内容应包含总分与点评字段。"""
    pipeline.scan(sample_dir)
    pipeline.analyze(sample_dir)
    pipeline.fuse_and_group(sample_dir)

    target = tmp_path / "out"
    plan = build_plan(pipeline.db, sample_dir, target, min_score=0)
    execute_export(plan)

    data = json.loads((target / "report.json").read_text(encoding="utf-8"))
    assert data["count"] == plan.count
    assert len(data["items"]) == plan.count
    assert "total" in data["items"][0]


def test_export_respects_min_score(pipeline: Pipeline, sample_dir: Path, tmp_path: Path) -> None:
    """最低分阈值应过滤照片。"""
    pipeline.scan(sample_dir)
    pipeline.analyze(sample_dir)
    pipeline.fuse_and_group(sample_dir)

    target = tmp_path / "out"
    loose = build_plan(pipeline.db, sample_dir, target, min_score=0)
    strict = build_plan(pipeline.db, sample_dir, target, min_score=99)
    assert strict.count < loose.count


def test_group_best_has_three_states(pipeline: Pipeline, sample_dir: Path) -> None:
    """``is_group_best`` 必须区分三态（回归测试）。

    ``NULL`` = 未分组、``1`` = 组内最优、``0`` = 组内次优。
    把「未分组」误写成 ``0`` 会让导出与点评逻辑把这些照片全部过滤掉
    （这是一个真实发生过的 bug：19 张照片只剩 1 张进了点评候选）。
    """
    pipeline.scan(sample_dir)
    pipeline.analyze(sample_dir)
    pipeline.fuse_and_group(sample_dir)

    states = {
        r["is_group_best"]: r["c"]
        for r in pipeline.db.query(
            "SELECT is_group_best, COUNT(*) AS c FROM assessments GROUP BY is_group_best"
        )
    }
    assert None in states, "未分组照片的 is_group_best 应为 NULL"
    # 9 张图分 3 组（2 + 3 + 2 = 7 张在组内）+ 2 张未分组
    assert states.get(None) == 2, f"未分组数量应为 2，实际 {states.get(None)}"
    assert states.get(1) == 3, f"组内最优应为 3（每组 1 张），实际 {states.get(1)}"
    assert states.get(0) == 4, f"组内次优应为 4，实际 {states.get(0)}"


def test_ungrouped_photos_are_exported(pipeline: Pipeline, sample_dir: Path, tmp_path: Path) -> None:
    """未分组照片必须全部进入导出清单（回归测试）。"""
    pipeline.scan(sample_dir)
    pipeline.analyze(sample_dir)
    pipeline.fuse_and_group(sample_dir)

    target = tmp_path / "out"
    plan = build_plan(pipeline.db, sample_dir, target, min_score=0)
    # 9 张图，3 个相似组（各出 1 张最优）+ 2 张未分组 → 5 张入选
    assert plan.count == 5, f"应导出 5 张，实际 {plan.count}"


def test_scanner_skips_default_like_output_dir(tmp_path: Path) -> None:
    """默认导出目录 source/like/ 不能被再次当作待筛选照片。"""
    from photocurator.pipeline.scanner import Scanner

    src = tmp_path / "photos"
    src.mkdir()
    make_test_image(src / "real.jpg", 1)
    like = src / "like"
    like.mkdir()
    make_test_image(like / "already_exported.jpg", 2)

    cfg = AppConfig(home=tmp_path / "home")
    db = Database(cfg.db_path)
    scanned = [r.path.name for r in Scanner(db, cfg.thumb_dir).scan(src)]
    assert scanned == ["real.jpg"]
