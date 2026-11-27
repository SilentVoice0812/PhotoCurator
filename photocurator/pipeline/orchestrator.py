"""管线编排器：把 L0~L4 串成一条可运行、可断点续跑的流水线。

流程::

    扫描 → L1 确定性算法 → L2 模型/分类 → L3 归一化融合 → 去重分组 → (可选) L4 点评

关键设计：
- **全阶段可独立跳过**：模型层没装 → 跳过；大模型没配 Key → 跳过。
- **全阶段可断点续跑**：每张照片每个阶段的产出都落库，重跑只补缺失的。
- **进度可观测**：每个阶段都有 callback，上层能显示进度条与当前文件名。
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..config import AppConfig
from ..llm.cache import CostTracker, ReviewOutcome, ReviewService
from ..llm.imageprep import encode_prepared
from ..llm.provider import OpenAICompatProvider
from ..scoring.classifier import CLASSIFIER_VERSION, classify_image
from ..scoring.deterministic import (
    ALGO_VERSION,
    DeterministicMetrics,
    analyze_image,
    template_suggestions,
    technical_subscores,
)
from ..scoring.dimensions import analyze_dimensions
from ..scoring.fusion import BatchNormalizer, DimensionInput, FusedScore, fuse, normalize_metric
from ..scoring.models import MODEL_VERSION, get_backend
from ..scoring.templates import DIMENSIONS, TEMPLATE_VERSION, get_template, primary_category
from ..storage.db import Database
from .dedup import PhotoRef, group_similar, parse_exif_datetime, persist_groups
from .scanner import ScanStats, Scanner, open_image

log = logging.getLogger(__name__)

ProgressCb = Callable[[str, int, int, str], None]
"""进度回调：(阶段名, 已完成, 总数, 当前项描述)。"""


@dataclass(slots=True)
class PipelineResult:
    """一次完整管线运行的结果。"""

    scanned: int = 0
    reused: int = 0
    scored: int = 0
    classified: int = 0
    llm_ok: int = 0
    llm_failed: int = 0
    llm_cached: int = 0
    groups: int = 0
    elapsed: float = 0.0
    model_layer: bool = False
    llm_used: bool = False
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        return {
            "scanned": self.scanned,
            "reused": self.reused,
            "scored": self.scored,
            "classified": self.classified,
            "llm_ok": self.llm_ok,
            "llm_failed": self.llm_failed,
            "llm_cached": self.llm_cached,
            "groups": self.groups,
            "elapsed": round(self.elapsed, 2),
            "model_layer": self.model_layer,
            "llm_used": self.llm_used,
            "notes": self.notes,
        }


class Pipeline:
    """照片筛选管线。"""

    def __init__(self, cfg: AppConfig, db: Database) -> None:
        self.cfg = cfg
        self.db = db
        self.scanner = Scanner(db, cfg.thumb_dir)
        self._stop = False

    def stop(self) -> None:
        """请求中止（可断点续跑）。"""
        self._stop = True

    def resume(self) -> None:
        self._stop = False

    # ------------------------------------------------------------------
    # 阶段 1：扫描
    # ------------------------------------------------------------------
    def scan(self, source: Path, progress: ProgressCb | None = None) -> ScanStats:
        """扫描源目录，写入数据库。

        注意：``Scanner.scan`` 是生成器，统计信息保存在 ``scanner.last_stats``，
        这里必须取该对象的快照，而不是重新用 SQL 统计（否则会丢失「复用缓存数」）。
        """
        for _ in self.scanner.scan(
            source,
            progress=lambda s: progress("scan", s.processed, s.total, "") if progress else None,
        ):
            pass
        stats = self.scanner.last_stats
        return ScanStats(
            total=stats.total,
            processed=stats.processed,
            reused=stats.reused,
            failed=stats.failed,
            skipped=stats.skipped,
            started_at=stats.started_at,
        )

    # ------------------------------------------------------------------
    # 阶段 2：L1 确定性算法 + L2 分类
    # ------------------------------------------------------------------
    def analyze(
        self,
        source: Path,
        use_models: bool = False,
        progress: ProgressCb | None = None,
    ) -> tuple[int, int]:
        """对所有照片跑 L1 算法（+ 可选 L2 分类），返回 (已评分数, 已分类数)。

        已有结果的照片会被跳过（断点续跑）。
        """
        source = Path(source).resolve()
        photos = self.db.query(
            "SELECT id, path, sha256 FROM photos WHERE source_root=? ORDER BY id",
            (str(source),),
        )
        total = len(photos)
        scored = 0
        classified = 0
        if progress:
            progress("analyze", 0, total, "")

        backend = get_backend(self.cfg.device if hasattr(self.cfg, "device") else "cpu")
        model_ok = use_models and backend.available
        if use_models and not backend.available:
            log.info("模型层不可用，跳过：%s", backend.error)

        for i, row in enumerate(photos, 1):
            if self._stop:
                break
            pid = int(row["id"])
            path = Path(row["path"])

            # --- L1 确定性算法 ---
            existing = self.db.get_scores(pid, ALGO_VERSION)
            has_l1 = all(
                m in existing for m in ("sharpness", "exposure", "noise", "white_balance", "level")
            )
            has_dims = all(
                m in existing for m in ("perceptual", "composition", "aesthetic")
            )
            if not (has_l1 and has_dims):
                try:
                    img = open_image(path)
                    try:
                        metrics = analyze_image(img)
                        dims = analyze_dimensions(img)
                    finally:
                        img.close()
                except Exception as exc:
                    log.warning("分析失败 %s：%s", path.name, exc)
                    if progress:
                        progress("analyze", i, total, f"跳过 {path.name}")
                    continue
                for name, value in technical_subscores(metrics).items():
                    self.db.set_score(pid, name, value, 0.0, 1.0, False, ALGO_VERSION)
                # 画质 / 构图 / 美学：独立信号，保证四维度真正不同
                self.db.set_score(pid, "perceptual", dims.perceptual, 0.0, 1.0, False, ALGO_VERSION)
                self.db.set_score(pid, "composition", dims.composition, 0.0, 1.0, False, ALGO_VERSION)
                self.db.set_score(pid, "aesthetic", dims.aesthetic, 0.0, 1.0, False, ALGO_VERSION)
                self.db.set_score(pid, "exposure_bias_ev", metrics.exposure_bias_ev,
                                 None, None, False, ALGO_VERSION)
                self.db.set_score(pid, "tilt_degrees", metrics.tilt_degrees,
                                 None, None, False, ALGO_VERSION)
                self.db.set_score(pid, "focus_score", metrics.focus_score,
                                 None, None, False, ALGO_VERSION)
                # 建议生成所需的原始量（高光/欠曝比例、色偏、平均亮度）
                self.db.set_score(pid, "highlight_ratio", metrics.highlight_ratio,
                                 None, None, False, ALGO_VERSION)
                self.db.set_score(pid, "shadow_ratio", metrics.shadow_ratio,
                                 None, None, False, ALGO_VERSION)
                self.db.set_score(pid, "color_cast", metrics.color_cast,
                                 None, None, False, ALGO_VERSION)
                self.db.set_score(pid, "mean_luma", metrics.mean_luma,
                                 None, None, False, ALGO_VERSION)
                scored += 1
            else:
                scored += 1

            # --- L2 分类 ---
            if not self.db.get_classification(pid, CLASSIFIER_VERSION):
                try:
                    img = open_image(path)
                    try:
                        result = classify_image(img)
                    finally:
                        img.close()
                except Exception as exc:
                    log.warning("分类失败 %s：%s", path.name, exc)
                    result = None
                if result and result.categories:
                    self.db.set_classification(pid, result.categories, CLASSIFIER_VERSION)
                    classified += 1
            else:
                # 已分类（断点续跑），计入总数便于上层展示整体覆盖率
                classified += 1

            # 每张都上报：前端据此逐张标记「评分中」，而不是每 10 张才跳一次
            if progress:
                progress("analyze", i, total, path.name)

        return scored, classified

    # ------------------------------------------------------------------
    # 阶段 3：L3 融合 + 去重分组
    # ------------------------------------------------------------------
    def fuse_and_group(self, source: Path, progress: ProgressCb | None = None) -> list[FusedScore]:
        """归一化 → 批内分位数 → 分类权重融合 → 去重分组，写入数据库。"""
        source = Path(source).resolve()
        photos = self.db.query(
            "SELECT id, path, phash, taken_at FROM photos WHERE source_root=? ORDER BY id",
            (str(source),),
        )
        if not photos:
            return []
        if progress:
            progress("fuse", 0, len(photos), "")

        ids = [int(r["id"]) for r in photos]
        assessments = self.db.get_assessments()

        # ---- 收集各指标原始分 ----
        raw_by_metric: dict[str, dict[int, float]] = {}
        for metric in ("sharpness", "exposure", "noise", "white_balance", "level",
                       "perceptual", "composition", "aesthetic",
                       "topiq_nr", "clipiqa+", "nima", "musiq", "maniqa", "hyperiqa",
                       "brisque", "niqe"):
            col: dict[int, float] = {}
            for pid in ids:
                row = self.db.query_one(
                    "SELECT * FROM scores WHERE photo_id=? AND metric=? ORDER BY version DESC LIMIT 1",
                    (pid, metric),
                )
                if row is None or row["raw_value"] is None:
                    continue
                norm = normalize_metric(
                    row["raw_value"], row["score_min"], row["score_max"], bool(row["lower_better"])
                )
                if norm is not None:
                    col[pid] = norm
            if col:
                raw_by_metric[metric] = col

        # ---- 批内分位数 ----
        norm = BatchNormalizer()
        norm.fit({m: list(col.values()) for m, col in raw_by_metric.items()})

        # ---- 聚合每个维度的分位数 ----
        dim_inputs: list[DimensionInput] = []
        categories: list[list[tuple[str, float]]] = []
        valid_ids: list[int] = []

        tech_metrics = ("sharpness", "exposure", "noise", "white_balance", "level")
        #: 模型层指标（若 pyiqa 可用则叠加，否则只用本地维度）
        perc_model_metrics = ("topiq_nr", "musiq", "maniqa", "hyperiqa", "brisque", "niqe")
        aes_model_metrics = ("nima", "clipiqa+")

        for pid in ids:
            pcts: dict[str, float] = {}
            sub_pcts: dict[str, float] = {}

            for m in tech_metrics:
                if m in raw_by_metric and pid in raw_by_metric[m]:
                    sub_pcts[m] = norm.percentile_of(m, raw_by_metric[m][pid])

            technical = aggregate_technical(sub_pcts) if sub_pcts else 0.5

            # 画质：本地感知质量 + 可选模型分，两者取加权（模型占 40%）
            local_perc = norm.percentile_of("perceptual", raw_by_metric["perceptual"][pid]) \
                if "perceptual" in raw_by_metric and pid in raw_by_metric["perceptual"] else None
            model_perc = [
                norm.percentile_of(m, raw_by_metric[m][pid])
                for m in perc_model_metrics
                if m in raw_by_metric and pid in raw_by_metric[m]
            ]
            if local_perc is not None and model_perc:
                perceptual = 0.6 * local_perc + 0.4 * float(np.mean(model_perc))
            elif local_perc is not None:
                perceptual = local_perc
            elif model_perc:
                perceptual = float(np.mean(model_perc))
            else:
                perceptual = technical

            # 美学：本地美学 + 可选 nima / clipiqa+
            local_aes = norm.percentile_of("aesthetic", raw_by_metric["aesthetic"][pid]) \
                if "aesthetic" in raw_by_metric and pid in raw_by_metric["aesthetic"] else None
            model_aes = [
                norm.percentile_of(m, raw_by_metric[m][pid])
                for m in aes_model_metrics
                if m in raw_by_metric and pid in raw_by_metric[m]
            ]
            if local_aes is not None and model_aes:
                aesthetic = 0.5 * local_aes + 0.5 * float(np.mean(model_aes))
            elif local_aes is not None:
                aesthetic = local_aes
            elif model_aes:
                aesthetic = float(np.mean(model_aes))
            else:
                aesthetic = perceptual

            # 构图：本地构图信号（主体位置/三分法/留白/地平线）
            if "composition" in raw_by_metric and pid in raw_by_metric["composition"]:
                composition = norm.percentile_of("composition", raw_by_metric["composition"][pid])
            else:
                composition = technical

            dim_inputs.append(DimensionInput(
                technical=technical,
                perceptual=perceptual,
                composition=composition,
                aesthetic=aesthetic,
                sub_scores=sub_pcts,
            ))

            cls_rows = self.db.get_classification(pid, CLASSIFIER_VERSION)
            cats = [(r["category"], float(r["confidence"])) for r in cls_rows]
            if not cats:
                cats = [("general", 1.0)]
            categories.append(cats)
            valid_ids.append(pid)

        # ---- 融合 ----
        fused = fuse(dim_inputs, categories)

        # ---- 写回 ----
        fused_by_id: dict[int, FusedScore] = {}
        for pid, f in zip(valid_ids, fused, strict=False):
            override = self.db.get_override(pid)
            cat = override["category"] if override and override["category"] else f.category
            if override and override["total_score"] is not None:
                total = float(override["total_score"])
            else:
                total = f.total
            fused_by_id[pid] = f
            # group_id / is_group_best 保持 NULL —— 分组信息在下一步统一写入。
            # 这里若写 is_group_best=False，会让「未分组」的照片被误判为
            # 「组内非最优」而被导出与点评逻辑过滤掉。
            self.db.set_assessment(
                pid, total, f.dims, cat, None, None, f.reasons, TEMPLATE_VERSION
            )

        # ---- 去重分组（用本轮融合后的分数，组内选最优）----
        refs: list[PhotoRef] = []
        for pid, row in zip(ids, photos, strict=False):
            f = fused_by_id.get(pid)
            if f is not None:
                total = f.total
            else:
                a = self.db.get_assessments().get(pid)
                total = float(a["total"]) if a and a["total"] is not None else 0.0
            refs.append(PhotoRef(
                photo_id=pid,
                path=str(row["path"]),
                phash=row["phash"],
                taken_at=row["taken_at"],
                timestamp=parse_exif_datetime(row["taken_at"]),
                total_score=total,
            ))

        groups = group_similar(refs)
        persist_groups(self.db, groups)

        # 标记组内最优（重新读取本轮写入的 assessment，保证 dims/reasons 一致）
        for g in groups:
            for mid in g.members:
                row = self.db.query_one("SELECT * FROM assessments WHERE photo_id=?", (mid,))
                if row is None:
                    continue
                self.db.set_assessment(
                    mid, float(row["total"]), json_loads_dict(row["dims"]),
                    row["category"], g.group_id, mid == g.best_id,
                    json_loads_list(row["reasons"]), row["template_version"],
                )

        # 组外照片必须显式重置为 NULL（不是 False），
        # 否则「未分组」会被误判成「组内非最优」而从导出/点评中过滤掉。
        grouped_ids = {mid for g in groups for mid in g.members}
        for pid in ids:
            if pid in grouped_ids:
                continue
            row = self.db.query_one("SELECT * FROM assessments WHERE photo_id=?", (pid,))
            if row is None:
                continue
            self.db.set_assessment(
                pid, float(row["total"]), json_loads_dict(row["dims"]),
                row["category"], None, None,
                json_loads_list(row["reasons"]), row["template_version"],
            )

        if progress:
            progress("fuse", len(ids), len(ids), f"{len(groups)} 个相似组")
        return fused

    # ------------------------------------------------------------------
    # 阶段 4：L4 大模型点评（仅候选集）
    # ------------------------------------------------------------------
    def run_llm(
        self,
        source: Path,
        provider: OpenAICompatProvider,
        top_n: int = 30,
        threshold_band: float = 8.0,
        detail: str = "low",
        progress: ProgressCb | None = None,
        photo_ids: list[int] | None = None,
    ) -> list[ReviewOutcome]:
        """调用大模型点评：指定 ``photo_ids`` 时只点评这些照片，否则点评候选集。

        详情页的「AI 点评」按钮传单张 id；批量入口仍用 Top-N + 阈值边界。
        """
        source = Path(source).resolve() if source is not None else None
        if photo_ids:
            # 指定照片时**跨目录**查找：历史/收藏视图里可能点评的是其它源目录
            # 的照片，若按 source_root 过滤会静默返回空（点了没反应）。
            wanted = {int(i) for i in photo_ids}
            placeholders = ",".join("?" for _ in wanted)
            rows = self.db.query(
                f"""
                SELECT p.id, p.path, p.sha256, a.total
                FROM photos p JOIN assessments a ON a.photo_id = p.id
                WHERE p.id IN ({placeholders}) AND p.decode_error IS NULL
                ORDER BY a.total DESC
                """,
                tuple(wanted),
            )
            candidates = list(rows)
        else:
            rows = self.db.query(
                """
                SELECT p.id, p.path, p.sha256, a.total
                FROM photos p JOIN assessments a ON a.photo_id = p.id
                WHERE p.source_root=? AND p.decode_error IS NULL
                ORDER BY a.total DESC
                """,
                (str(source),),
            )
            candidates = list(rows)

        if not candidates:
            return []

        if not photo_ids:
            totals = [float(r["total"]) for r in rows]
            if not totals:
                return []

            # 候选集 = Top-N ∪ 阈值边界带
            # 排序后取前 top_n，再并入 [cutoff - band, cutoff + band] 区间内的照片。
            # 注意：cutoff 取第 top_n 名（0-based），确保恰好 top_n 张进入候选。
            order = sorted(range(len(rows)), key=lambda i: totals[i], reverse=True)
            cutoff = totals[order[min(top_n, len(totals)) - 1]]
            band_lo = cutoff - threshold_band
            band_hi = cutoff + threshold_band

            selected: set[int] = set(order[:top_n])
            for i, t in enumerate(totals):
                if band_lo <= t <= band_hi:
                    selected.add(i)

            candidates = [rows[i] for i in sorted(selected)]
            # 组内非最优的直接排除，不浪费大模型额度。
            # 注意三态：is_group_best = NULL 表示未分组 → 保留；
            #                     = 0 表示组内次优 → 排除；
            #                     = 1 表示组内最优 → 保留。
            group_flags = {
                int(r["photo_id"]): r["is_group_best"]
                for r in self.db.query("SELECT photo_id, is_group_best FROM assessments")
            }
            candidates = [
                r for r in candidates
                if group_flags.get(int(r["id"])) in (None, 1)
            ]

        service = ReviewService(provider, self.db)
        items: list[tuple[int, str, str]] = []
        for r in candidates:
            try:
                img = open_image(Path(r["path"]))
                try:
                    prepared = encode_prepared(img)
                finally:
                    img.close()
                items.append((int(r["id"]), str(r["sha256"]), prepared.b64))
            except Exception as exc:
                log.warning("图片预处理失败 %s：%s", r["path"], exc)

        def _progress(done: int, total: int, outcome: ReviewOutcome) -> None:
            if progress:
                progress("llm", done, total, f"photo_id={outcome.photo_id}")

        return service.review_many(items, detail=detail, progress=_progress)

    # ------------------------------------------------------------------
    # 一键全流程
    # ------------------------------------------------------------------
    def run_all(
        self,
        source: Path,
        use_models: bool = False,
        provider: OpenAICompatProvider | None = None,
        top_n: int = 30,
        detail: str = "low",
        progress: ProgressCb | None = None,
    ) -> PipelineResult:
        """扫描 → 分析 → 融合去重 → （可选）点评。"""
        t0 = time.time()
        result = PipelineResult()

        stats = self.scan(source, progress)
        result.scanned = stats.processed
        result.reused = stats.reused

        scored, classified = self.analyze(source, use_models=use_models, progress=progress)
        result.scored = scored
        result.classified = classified
        result.model_layer = use_models and get_backend().available

        self.fuse_and_group(source, progress)
        result.groups = int(self.db.scalar("SELECT COUNT(*) FROM groups") or 0)

        if provider is not None:
            outcomes = self.run_llm(source, provider, top_n=top_n, detail=detail, progress=progress)
            result.llm_used = True
            result.llm_ok = sum(1 for o in outcomes if o.ok and not o.cached)
            result.llm_cached = sum(1 for o in outcomes if o.cached)
            result.llm_failed = sum(1 for o in outcomes if not o.ok)
            if result.llm_failed:
                result.notes.append(f"{result.llm_failed} 张点评失败（已降级为仅本地评分）")

        result.elapsed = time.time() - t0
        return result


def aggregate_technical(sub_pcts: dict[str, float]) -> float:
    """聚合技术维度的子项分位值为单一分数。

    **不用算术平均**：算术平均会让单项崩坏被其他高分掩盖 —— 一张严重失焦但
    曝光正常的照片，技术分仍可能有 0.7，这违背「技术维度」的本意。

    这里用**加权调和平均**（几何平均的平滑版）：任何一个子项接近 0，
    总分都会被显著拉低，符合摄影直觉（失焦就是硬伤）。
    合焦权重最高（0.35），因为它是最不可挽回的缺陷。
    """
    if not sub_pcts:
        return 0.5
    weights = {
        "sharpness": 0.35,
        "exposure": 0.25,
        "noise": 0.18,
        "white_balance": 0.12,
        "level": 0.10,
    }
    num = 0.0
    den = 0.0
    for name, value in sub_pcts.items():
        w = weights.get(name, 0.05)
        # 平移到 [0.05, 1] 区间，避免 v=0 时除零
        v = max(0.05, float(value))
        num += w / v
        den += w
    if den <= 0:
        return 0.5
    harmonic = den / num
    # 调和平均偏低，用算术平均做 40% 混合，避免过度惩罚
    arithmetic = float(np.mean(list(sub_pcts.values())))
    return float(np.clip(0.6 * harmonic + 0.4 * arithmetic, 0.0, 1.0))


def json_loads_dict(value: str | None) -> dict:
    import json

    if not value:
        return {}
    try:
        d = json.loads(value)
        return d if isinstance(d, dict) else {}
    except (ValueError, TypeError):
        return {}


def json_loads_list(value: str | None) -> list:
    import json

    if not value:
        return []
    try:
        d = json.loads(value)
        return d if isinstance(d, list) else []
    except (ValueError, TypeError):
        return []
