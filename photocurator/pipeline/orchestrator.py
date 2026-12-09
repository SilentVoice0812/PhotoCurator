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
from ..scoring.iqa import assess_quality_multi
from ..scoring.subject import detect_subject
from ..scoring.fusion import (
    DimensionInput,
    FusedScore,
    blend_with_llm,
    fuse,
    make_normalizer,
    normalize_metric,
    weighted_metric_mean,
)
from ..scoring.models import MODEL_VERSION, get_backend
from ..scoring.templates import (
    DIMENSIONS,
    TEMPLATE_VERSION,
    TEMPLATES,
    get_template,
    mix_weights,
    primary_category,
)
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
        # 按 id 倒序 = 扫描入库的「 newest first 」，与缩略列表默认排序
        # （total 尚未写入时 ORDER BY a.total DESC, p.id DESC）一致，
        # 这样逐张评分动画从列表第一张开始往下走，而不是从最后一张倒着来。
        photos = self.db.query(
            "SELECT id, path, sha256, thumb_path FROM photos WHERE source_root=? ORDER BY id DESC",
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

        # 断点续跑判定所需的「已有结果」按块预取：
        # 旧实现每张照片各查一次 scores 与 classifications，上千张就是上千次往返；
        # 一次性全量预取又会在大库上吃掉大量内存，所以折中成 500 张一块。
        all_ids = [int(r["id"]) for r in photos]
        RESUME_METRICS = ("sharpness", "exposure", "noise", "white_balance", "level",
                          "perceptual", "composition", "aesthetic")
        PREFETCH = 500
        existing_scores: dict[int, dict] = {}
        existing_cls: dict[int, list] = {}

        for i, row in enumerate(photos, 1):
            if self._stop:
                break
            pid = int(row["id"])
            path = Path(row["path"])
            if (i - 1) % PREFETCH == 0:
                chunk = all_ids[i - 1:i - 1 + PREFETCH]
                existing_scores = self.db.get_scores_bulk(
                    chunk, metrics=RESUME_METRICS, version=ALGO_VERSION, latest=False
                )
                existing_cls = self.db.get_classifications_bulk(chunk, CLASSIFIER_VERSION)

            # --- L1 确定性算法 ---
            existing = existing_scores.get(pid, {})
            has_l1 = all(
                m in existing for m in ("sharpness", "exposure", "noise", "white_balance", "level")
            )
            has_dims = all(
                m in existing for m in ("perceptual", "composition", "aesthetic")
            )
            #: 本张照片待落库的指标行，统一走一次 executemany
            score_rows: list[tuple] = []
            if not (has_l1 and has_dims):
                try:
                    img = open_image(path)
                    try:
                        metrics = analyze_image(img)
                        # 主体信号：YuNet 人脸优先（人像构图 + 睁眼度），
                        # 无人脸时可选 U²-Net 抠图兜底（通用主体）；失败回退边缘重心。
                        subject = None
                        if self.cfg.use_subject_detection or self.cfg.use_rembg:
                            subject = detect_subject(
                                img,
                                use_yunet=self.cfg.use_subject_detection,
                                use_rembg=self.cfg.use_rembg,
                                models_dir=self.cfg.models_dir,
                            )
                        dims = analyze_dimensions(img, subject=subject)
                        # P2：pyiqa 学术 NR-IQA 与本地画质算子融合（各 50%）。
                        # 依赖/权重缺失时 assess_quality 返回 None，保留本地分。
                        if self.cfg.use_pyiqa:
                            # 外部运行时(worker)的 PIL 读不了 RAW/HEIC，优先传缩略图 JPEG
                            thumb = row["thumb_path"] if "thumb_path" in row.keys() else None
                            # 可同时启用多个指标（musiq + clipiqa+），取平均分；
                            # 单个模型失败不影响其余模型参与平均。
                            # 注意：这里不能叫 metrics —— 外层 L1 的
                            # DeterministicMetrics 也用这个名字，覆盖后
                            # technical_subscores() 会拿到 list 而崩溃。
                            iqa_metrics = list(getattr(self.cfg, "pyiqa_metrics", []) or [])
                            if not iqa_metrics:
                                iqa_metrics = [getattr(self.cfg, "pyiqa_metric", "musiq")]
                            q = assess_quality_multi(
                                img, iqa_metrics,
                                image_path=thumb or path, models_dir=self.cfg.models_dir,
                            )
                            if q is not None:
                                dims.perceptual = float(
                                    np.clip(0.5 * dims.perceptual + 0.5 * q, 0.0, 1.0)
                                )
                    finally:
                        img.close()
                except Exception as exc:
                    log.warning("分析失败 %s：%s", path.name, exc)
                    if progress:
                        progress("analyze", i, total, f"跳过 {path.name}")
                    continue
                for name, value in technical_subscores(metrics).items():
                    score_rows.append((pid, name, value, 0.0, 1.0, False, ALGO_VERSION))
                # 画质 / 构图 / 美学：独立信号，保证四维度真正不同
                score_rows.append((pid, "perceptual", dims.perceptual, 0.0, 1.0, False, ALGO_VERSION))
                score_rows.append((pid, "composition", dims.composition, 0.0, 1.0, False, ALGO_VERSION))
                score_rows.append((pid, "aesthetic", dims.aesthetic, 0.0, 1.0, False, ALGO_VERSION))
                # 主体信号辅助指标：睁眼度（闭眼硬伤）、构图主体来源
                score_rows.append((pid, "eye_openness", dims.eye_openness, 0.0, 1.0, False, ALGO_VERSION))
                score_rows.append((pid, "exposure_bias_ev", metrics.exposure_bias_ev,
                                   None, None, False, ALGO_VERSION))
                score_rows.append((pid, "tilt_degrees", metrics.tilt_degrees,
                                   None, None, False, ALGO_VERSION))
                score_rows.append((pid, "focus_score", metrics.focus_score,
                                   None, None, False, ALGO_VERSION))
                # 建议生成所需的原始量（高光/欠曝比例、色偏、平均亮度）
                score_rows.append((pid, "highlight_ratio", metrics.highlight_ratio,
                                   None, None, False, ALGO_VERSION))
                score_rows.append((pid, "shadow_ratio", metrics.shadow_ratio,
                                   None, None, False, ALGO_VERSION))
                score_rows.append((pid, "color_cast", metrics.color_cast,
                                   None, None, False, ALGO_VERSION))
                score_rows.append((pid, "mean_luma", metrics.mean_luma,
                                   None, None, False, ALGO_VERSION))
                scored += 1
            else:
                scored += 1

            # --- L2 分类 ---
            cls_categories: list[tuple[str, float]] | None = None
            if not existing_cls.get(pid):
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
                    cls_categories = list(result.categories)
                    classified += 1
            else:
                # 已分类（断点续跑），计入总数便于上层展示整体覆盖率
                classified += 1

            # 每张都上报：前端据此逐张标记「评分中」，而不是每 10 张才跳一次
            if progress:
                progress("analyze", i, total, path.name)

            # --- 逐张落盘：指标 + 分类 + 临时分合并成一次事务提交 ---
            # 旧实现这里有十几条独立语句、每条各自 commit，磁盘 IO 是主要瓶颈；
            # 合并后一张照片只落一次盘（中途失败仍能按张续跑）。
            with self.db.transaction():
                if score_rows:
                    self.db.set_scores_bulk(score_rows)
                if cls_categories:
                    self.db.set_classification(pid, cls_categories, CLASSIFIER_VERSION)
                # 逐张即时出分：融合分要等整批算完才有意义，但在那之前用户
                # 盯着缩略图只看到「已评分」却**没有星星也没有分数**。
                # 这里每评完一张就用**绝对分**先落一个临时分，让界面立刻有反馈；
                # 整批跑完后 fuse_and_group 会用最终分覆盖它。
                self._write_provisional_score(pid)

        return scored, classified

    def _write_provisional_score(self, photo_id: int) -> None:
        """给刚评完的照片写一个临时总分（绝对分，非批内分位）。

        目的：让用户**在评分过程中就能看到分数和星星**，而不是必须等
        整批评分 + 融合全部结束。

        绝对分模式下这里与 ``fuse_and_group`` 用同一套归一分（L1 指标本身
        已是 0~1），临时分就是最终分，不再出现「评完跳变」。若启用了 pyiqa
        画质模型，融合时还会叠加模型分，最终分可能略有差异。批内分位模式下
        这里只是过渡值，整批结束后会被重写。
        """
        scores = self.db.get_scores(photo_id, ALGO_VERSION)
        if not scores:
            return
        needed = ("sharpness", "exposure", "noise", "white_balance", "level",
                  "perceptual", "composition", "aesthetic")
        if not all(m in scores and scores[m]["raw_value"] is not None for m in needed):
            return

        tech = aggregate_technical({m: float(scores[m]["raw_value"]) for m in
                                    ("sharpness", "exposure", "noise", "white_balance", "level")})
        dims = {
            "technical": tech,
            "perceptual": float(scores["perceptual"]["raw_value"]),
            "composition": float(scores["composition"]["raw_value"]),
            "aesthetic": float(scores["aesthetic"]["raw_value"]),
        }
        # 分类用已落库的类别（可能还没分类完成 → general）
        cats = [(r["category"], float(r["confidence"]))
                for r in self.db.get_classification(photo_id, CLASSIFIER_VERSION)]
        if not cats:
            cats = [("general", 1.0)]
        weights = mix_weights(cats)
        total = float(np.clip(
            sum(dims[d] * weights.get(d, 0.0) for d in DIMENSIONS) * 100.0, 0.0, 100.0
        ))
        category = primary_category(cats)
        # 融合分 + 溯源列一条语句写完（不再追一条 set_score_provenance）
        self.db.set_assessment(
            photo_id, total, dims, category, None, None, [], TEMPLATE_VERSION,
            local_dims=dims, local_total=total, llm_dims=None, llm_total=None,
        )

    def _latest_llm_payload(self, photo_id: int) -> dict:
        """读取该照片最近一次大模型点评的完整 payload。"""
        row = self.db.latest_llm_review(photo_id)
        return json_loads_dict(row["payload"]) if row is not None else {}

    def _latest_llm_dims(self, photo_id: int) -> dict[str, object] | None:
        """读取该照片最近一次大模型四维评分（0~100）。"""
        dims = self._latest_llm_payload(photo_id).get("dimensions")
        return dims if isinstance(dims, dict) and dims else None

    def apply_llm_to_photo(self, photo_id: int, weight: float | None = None) -> bool:
        """把大模型点评结果落到照片上：分类覆写 + 四维分数融合 + 刷新组内最优。

        - 分类：LLM 的 ``category`` 与本地识别不一致时覆写 ``assessments.category``，
          并同步写一条 ``classifications``（版本 ``llm-review``）留痕；
          **人工覆写（overrides.category）优先级最高**，不会被 LLM 覆盖。
        - 分数：按用户权重把 LLM 四维分与本地分融合，权重模板改用**最终类别**。

        大模型点评成功（含缓存命中）后调用；没有本地基准分或没有大模型维度时
        返回 False，保持原分数不变（分类覆写仍会先执行）。
        """
        row = self.db.query_one("SELECT * FROM assessments WHERE photo_id=?", (photo_id,))
        if row is None:
            return False

        payload = self._latest_llm_payload(photo_id)
        override = self.db.get_override(photo_id)
        category = row["category"]
        llm_category = payload.get("category")
        manual_category = None if override is None else override["category"]
        if llm_category in TEMPLATES and not manual_category and llm_category != category:
            log.info(
                "AI 点评覆写分类 photo=%s: %s -> %s", photo_id, category, llm_category
            )
            self.db.apply_review_category(photo_id, llm_category)
            self.db.set_classification(photo_id, [(llm_category, 1.0)], "llm-review")
            category = llm_category
        elif manual_category and manual_category != category:
            # 人工改判是最高优先级；万一 overrides 与 assessments 不同步（旧数据），
            # 这里再次对齐，避免 AI 点评把人工分类冲掉。
            self.db.apply_review_category(photo_id, manual_category)
            category = manual_category

        llm_dims = payload.get("dimensions")
        if not isinstance(llm_dims, dict) or not llm_dims:
            return False

        local_dims = json_loads_dict(row["local_dims"])
        if not local_dims:
            local_dims = json_loads_dict(row["dims"])
        if not local_dims:
            return False
        local_total = row["local_total"]
        if local_total is None:
            local_total = float(row["total"])

        w = float(self.cfg.llm_score_weight) if weight is None else float(weight)
        dims, blended_total, llm_total = blend_with_llm(
            local_dims, llm_dims, category, w
        )
        total = blended_total if override is None or override["total_score"] is None \
            else float(override["total_score"])
        self.db.apply_llm_score(
            photo_id, total, dims, llm_dims, llm_total,
            source="llm_blend" if w > 0 else "local",
        )
        self.db.set_score_provenance(
            photo_id, local_dims, float(local_total), llm_dims, llm_total
        )
        self._refresh_group_best(row["group_id"])
        return True

    def _refresh_group_best(self, group_id: str | None) -> None:
        """分数变化后重算相似组的最优代表（NULL 表示未分组）。

        只更新 ``is_group_best`` 一个字段：旧实现把整行 dims/reasons 读出来再
        整行 upsert 回去，JSON 反复序列化不说，组越大越慢。
        """
        if not group_id:
            return
        members = self.db.query(
            "SELECT photo_id, total FROM assessments WHERE group_id=?", (group_id,)
        )
        if not members:
            return
        best_id = int(max(members, key=lambda r: float(r["total"] or 0.0))["photo_id"])
        with self.db.transaction():
            self.db.set_assessment_group_flags([
                (group_id, int(m["photo_id"]) == best_id, int(m["photo_id"]))
                for m in members
            ])

    # ------------------------------------------------------------------
    # 阶段 3：L3 融合 + 去重分组
    # ------------------------------------------------------------------
    def fuse_and_group(self, source: Path, progress: ProgressCb | None = None) -> list[FusedScore]:
        """归一化 → 绝对分/批内分位 → 分类权重融合 → 去重分组，写入数据库。"""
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

        # ---- 收集各指标原始分（批量读取，避免 photo × metric 的 N+1 查询）----
        metric_names = ("sharpness", "exposure", "noise", "white_balance", "level",
                        "perceptual", "composition", "aesthetic",
                        "topiq_nr", "clipiqa+", "nima", "musiq", "maniqa", "hyperiqa",
                        "brisque", "niqe")
        scores_by_id = self.db.get_scores_bulk(ids, metrics=metric_names, latest=True)
        raw_by_metric: dict[str, dict[int, float]] = {}
        for metric in metric_names:
            col: dict[int, float] = {}
            for pid in ids:
                row = scores_by_id.get(pid, {}).get(metric)
                if row is None or row["raw_value"] is None:
                    continue
                norm_value = normalize_metric(
                    row["raw_value"], row["score_min"], row["score_max"], bool(row["lower_better"])
                )
                if norm_value is not None:
                    col[pid] = norm_value
            if col:
                raw_by_metric[metric] = col

        # ---- 分数映射：默认绝对分（跨批稳定），可选旧批内分位 ----
        score_mode = getattr(self.cfg, "score_mode", "absolute")
        model_weights = getattr(self.cfg, "model_weights", None) or {}
        norm = make_normalizer(score_mode)
        norm.fit({m: list(col.values()) for m, col in raw_by_metric.items()})

        # ---- 聚合每个维度的归一分（绝对分或批内分位，取决于评分模式）----
        dim_inputs: list[DimensionInput] = []
        categories: list[list[tuple[str, float]]] = []
        valid_ids: list[int] = []
        cls_by_id = self.db.get_classifications_bulk(ids, CLASSIFIER_VERSION)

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

            # **没有 L1 评分数据的照片必须跳过**：用户中途「中止」后，
            # 剩下那些一张都没评过的照片若继续参与融合，四维全部退化成 0.5，
            # 融合出总分 50 —— 界面上就变成「终止后所有照片都是 50 分」。
            # 这里不把它们放进 valid_ids，后面的写回自然跳过。
            has_any = bool(sub_pcts) or any(
                pid in raw_by_metric.get(m, {}) for m in ("perceptual", "composition", "aesthetic")
            )
            if not has_any:
                log.debug("跳过未评分照片 photo_id=%s（中止后残留）", pid)
                continue

            technical = aggregate_technical(sub_pcts) if sub_pcts else 0.5

            # 模型层：用户设置了权重时，把所有启用模型统一加权成一个模型分，
            # 这样 MUSIQ（感知维度）与 CLIP-IQA+（美学维度）的权重都能生效。
            # 未设置权重（默认）时保持旧的「按维度分组取平均」行为，分数不变。
            all_model_items = [
                (m, norm.percentile_of(m, raw_by_metric[m][pid]))
                for m in (*perc_model_metrics, *aes_model_metrics)
                if m in raw_by_metric and pid in raw_by_metric[m]
            ]
            unified_model_score = (
                weighted_metric_mean(all_model_items, model_weights)
                if model_weights and all_model_items else None
            )

            # 画质：本地感知质量 + 可选模型分，两者取加权（模型占 40%）
            local_perc = norm.percentile_of("perceptual", raw_by_metric["perceptual"][pid]) \
                if "perceptual" in raw_by_metric and pid in raw_by_metric["perceptual"] else None
            model_perc = [
                (m, norm.percentile_of(m, raw_by_metric[m][pid]))
                for m in perc_model_metrics
                if m in raw_by_metric and pid in raw_by_metric[m]
            ]
            perc_model_score = unified_model_score if unified_model_score is not None else (
                weighted_metric_mean(model_perc, {}) if model_perc else None
            )
            if local_perc is not None and perc_model_score is not None:
                perceptual = 0.6 * local_perc + 0.4 * perc_model_score
            elif local_perc is not None:
                perceptual = local_perc
            elif perc_model_score is not None:
                perceptual = perc_model_score
            else:
                perceptual = technical

            # 美学：本地美学 + 可选模型分，两者取加权（模型占 50%）
            local_aes = norm.percentile_of("aesthetic", raw_by_metric["aesthetic"][pid]) \
                if "aesthetic" in raw_by_metric and pid in raw_by_metric["aesthetic"] else None
            model_aes = [
                (m, norm.percentile_of(m, raw_by_metric[m][pid]))
                for m in aes_model_metrics
                if m in raw_by_metric and pid in raw_by_metric[m]
            ]
            aes_model_score = unified_model_score if unified_model_score is not None else (
                weighted_metric_mean(model_aes, {}) if model_aes else None
            )
            if local_aes is not None and aes_model_score is not None:
                aesthetic = 0.5 * local_aes + 0.5 * aes_model_score
            elif local_aes is not None:
                aesthetic = local_aes
            elif aes_model_score is not None:
                aesthetic = aes_model_score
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

            cls_rows = cls_by_id.get(pid, [])
            cats = [(r["category"], float(r["confidence"])) for r in cls_rows]
            if not cats:
                cats = [("general", 1.0)]
            categories.append(cats)
            valid_ids.append(pid)

        # ---- 融合 ----
        fused = fuse(dim_inputs, categories, score_mode=score_mode)

        # ---- 写回 ----
        # 人工覆写与最近一次大模型点评都批量预取，避免逐张查询。
        overrides_by_id = self.db.get_overrides_bulk(valid_ids)
        reviews_by_id = self.db.latest_llm_reviews_bulk(valid_ids)
        llm_weight = float(getattr(self.cfg, "llm_score_weight", 0.0))
        fused_by_id: dict[int, FusedScore] = {}
        # 分批提交：单事务太大既会长时间占着写锁，失败时回滚代价也高。
        BATCH = 100
        for start in range(0, len(valid_ids), BATCH):
            chunk_ids = valid_ids[start:start + BATCH]
            chunk_fused = fused[start:start + BATCH]
            with self.db.transaction():
                for pid, f in zip(chunk_ids, chunk_fused, strict=False):
                    override = overrides_by_id.get(pid)
                    cat = override["category"] if override and override["category"] else f.category
                    if override and override["total_score"] is not None:
                        total = float(override["total_score"])
                    else:
                        total = f.total
                    fused_by_id[pid] = f
                    # 已有大模型点评时直接按当前权重融合，避免重扫后分数退回纯本地。
                    review = reviews_by_id.get(pid)
                    llm_dims = json_loads_dict(review["payload"]).get("dimensions") \
                        if review is not None else None
                    if not isinstance(llm_dims, dict) or not llm_dims:
                        llm_dims = None
                    final_dims = dict(f.dims)
                    llm_total: float | None = None
                    if llm_dims and llm_weight > 0:
                        final_dims, blended_total, llm_total = blend_with_llm(
                            f.dims, llm_dims, cat, llm_weight
                        )
                        if override is None or override["total_score"] is None:
                            total = blended_total
                    # group_id / is_group_best 保持 NULL —— 分组信息在下一步统一写入。
                    # 这里若写 is_group_best=False，会让「未分组」的照片被误判为
                    # 「组内非最优」而被导出与点评逻辑过滤掉。
                    # 溯源列（本地分 / 大模型分）与融合分同一条语句落盘。
                    self.db.set_assessment(
                        pid, total, final_dims, cat, None, None, f.reasons, TEMPLATE_VERSION,
                        local_dims=f.dims, local_total=f.total,
                        llm_dims=llm_dims, llm_total=llm_total,
                    )

        # ---- 清理「本轮未评分」照片的旧 assessment ----
        # 中止后重跑（或换了算法版本重评）时，那些一张都没评上的照片仍留着
        # 上一次写入的 assessment —— 典型表现就是总分 50、四维全 0.5。
        # 这里把它们的 assessment 删掉，界面回到「待评分」，不会被 50 分误导。
        stale_ids = [pid for pid in ids if pid not in valid_ids]
        if stale_ids:
            self.db.delete_assessments(stale_ids)
            log.info("清理 %d 张未评分照片的旧评分记录", len(stale_ids))

        # ---- 去重分组（用本轮融合后的分数，组内选最优）----
        # 未参与本轮融合的照片需要兜底分数：一次性取全表，不再逐张 get_assessments()。
        fallback_totals: dict[int, float] = {}
        if len(fused_by_id) < len(ids):
            fallback_totals = {
                int(k): float(v["total"])
                for k, v in self.db.get_assessments().items()
                if v["total"] is not None
            }
        refs: list[PhotoRef] = []
        for pid, row in zip(ids, photos, strict=False):
            f = fused_by_id.get(pid)
            total = f.total if f is not None else fallback_totals.get(pid, 0.0)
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

        # ---- 标记组内最优 / 组外复位 ----
        # 只更新分组两列：旧实现把每行 dims/reasons 读出来再整行 upsert 回去，
        # 上千张就是上千次 JSON 反序列化 + 重写，而且完全没必要。
        # 组外照片必须显式重置为 NULL（不是 False），
        # 否则「未分组」会被误判成「组内非最优」而从导出/点评中过滤掉。
        grouped_ids = {mid for g in groups for mid in g.members}
        flags: list[tuple[str | None, int | None, int]] = [
            (g.group_id, int(mid) == int(g.best_id), int(mid))
            for g in groups for mid in g.members
        ]
        flags.extend((None, None, int(pid)) for pid in ids if pid not in grouped_ids)
        with self.db.transaction():
            self.db.set_assessment_group_flags(flags)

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
            # 顺序严格沿用调用方（前端缩略列表）传入的顺序，不再按分数/id 重排。
            wanted = [int(i) for i in photo_ids]
            placeholders = ",".join("?" for _ in wanted)
            rows = self.db.query(
                f"""
                SELECT p.id, p.path, p.sha256, a.total
                FROM photos p JOIN assessments a ON a.photo_id = p.id
                WHERE p.id IN ({placeholders}) AND p.decode_error IS NULL
                """,
                tuple(wanted),
            )
            by_id = {int(r["id"]): r for r in rows}
            seen: set[int] = set()
            candidates = []
            for pid in wanted:
                if pid in by_id and pid not in seen:
                    seen.add(pid)
                    candidates.append(by_id[pid])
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

        # 题材类别用于按题材注入差异化评审侧重（人像看神态、风景看光影等）。
        # assessments.category 是本地分类或 AI 覆写后的最终类别。
        categories: dict[int, str] = {}
        if candidates:
            wanted_ids = [int(r["id"]) for r in candidates]
            ph = ",".join("?" for _ in wanted_ids)
            for row in self.db.query(
                f"SELECT photo_id, category FROM assessments WHERE photo_id IN ({ph})",
                tuple(wanted_ids),
            ):
                if row["category"]:
                    categories[int(row["photo_id"])] = str(row["category"])
        service = ReviewService(provider, self.db)
        service.categories = categories
        # 图片预处理改为「按张惰性执行」：旧实现会先把所有候选图解码+缩放+base64
        # 做完才发第一笔请求，几十张原图要卡十几秒且期间没有任何进度上报，
        # 用户看到的就是「点了没反应」。现在轮到某张时才准备它，并在准备前
        # 上报 photo_id=N，前端进度环立刻亮起。缓存命中时 loader 根本不执行
        # （见 ReviewService.review_photo），重复点评几乎瞬时返回。
        items: list[tuple[int, str, Callable[[], str]]] = []
        n_items = len(candidates)
        for seq, r in enumerate(candidates, 1):
            pid = int(r["id"])
            path = Path(r["path"])

            def _loader(pid: int = pid, path: Path = path, seq: int = seq) -> str:
                if progress:
                    progress("llm", seq - 1, n_items, f"photo_id={pid}")
                img = open_image(path)
                try:
                    return encode_prepared(img).b64
                finally:
                    img.close()

            items.append((pid, str(r["sha256"]), _loader))

        def _progress(done: int, total: int, outcome: ReviewOutcome) -> None:
            if progress:
                progress("llm", done, total, f"photo_id={outcome.photo_id}")

        # 传 should_stop：用户点「中止」后，批量点评必须真的停下来。
        # 之前 run_llm 没接这个回调，导致点了中止点评还在跑（用户体感「停不下来」）。
        return service.review_many(
            items, detail=detail, progress=_progress, should_stop=lambda: self._stop
        )

    # ------------------------------------------------------------------
    # 一键全流程
    # ------------------------------------------------------------------
    def rescore(
        self,
        source: Path,
        use_models: bool = False,
        progress: ProgressCb | None = None,
    ) -> PipelineResult:
        """重新评分：清空该目录的旧本地评分 → 重新分析 → 重新融合分组。

        与 ``run_all`` 的区别：
        - **不重新扫描文件**（照片已在库里，缩略图缓存也能复用）；
        - **先清空** scores/classifications/assessments，确保用的是新算法结果，
          而不是与旧结果混在一起；
        - **保留**大模型点评缓存（``llm_reviews``）——重新评分不该让用户
          重新花钱点评，融合时会自动复用已有点评。

        **中途失败不会丢数据**：清空是「先删旧、再算新」，若在重算过程中
        崩溃/被杀，旧评分已经没了、新的又没写全 —— 用户的照片就变成
        「一堆待评分」。因此这里先把旧结果**归档到备份表**，重算全部成功
        后才删除备份；中途异常时自动回滚恢复旧结果。
        """
        t0 = time.time()
        source = Path(source).resolve()
        result = PipelineResult()

        backup = self.db.archive_scores_for_source(str(source))
        result.notes.append(
            f"已备份旧评分（算法 {backup['scores']} 项 / 分类 {backup['classifications']} 项 / "
            f"融合 {backup['assessments']} 项）"
        )
        result.reused = backup["photos"]
        result.scanned = backup["photos"]

        try:
            cleared = self.db.clear_scores_for_source(str(source))
            result.notes.append(
                f"已清除旧评分（算法 {cleared['scores']} 项 / 分类 {cleared['classifications']} 项 / "
                f"融合 {cleared['assessments']} 项）"
            )

            scored, classified = self.analyze(source, use_models=use_models, progress=progress)
            result.scored = scored
            result.classified = classified
            result.model_layer = use_models and get_backend().available

            self.fuse_and_group(source, progress)
            result.groups = int(self.db.scalar("SELECT COUNT(*) FROM groups") or 0)
        except Exception:
            # 重算失败 → 回滚到旧评分，绝不让用户的评分凭空消失
            restored = self.db.restore_scores_from_archive(str(source))
            result.notes.append(f"重新评分失败，已回滚旧评分（恢复 {restored['assessments']} 项）")
            log.exception("重新评分失败，已回滚旧评分")
            raise

        # 全部成功 → 丢弃备份
        self.db.drop_scores_archive(str(source))
        result.elapsed = time.time() - t0
        return result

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
            # 勾选大模型时对本批全部照片评分（不再只取 Top-N），
            # 缓存命中不重复计费；评分按用户权重与本地分融合。
            ids = [int(r["id"]) for r in self.db.query(
                "SELECT id FROM photos WHERE source_root=? ORDER BY id DESC", (str(source),)
            )]
            outcomes = self.run_llm(
                source, provider, top_n=top_n, detail=detail,
                progress=progress, photo_ids=ids or None,
            )
            result.llm_used = True
            result.llm_ok = sum(1 for o in outcomes if o.ok and not o.cached)
            result.llm_cached = sum(1 for o in outcomes if o.cached)
            result.llm_failed = sum(1 for o in outcomes if not o.ok)
            for outcome in outcomes:
                if outcome.ok:
                    self.apply_llm_to_photo(outcome.photo_id)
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
